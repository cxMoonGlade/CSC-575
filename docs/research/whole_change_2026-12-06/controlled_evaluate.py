"""Evaluate frozen controlled clips using saved neural outputs and projection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import librosa
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from chordrec.complement_decode import constrained_path, path_intervals, projection_cells
from chordrec.evaluate import _match_boundaries, prediction_intervals
from chordrec.model import LABELS, decode
from chordrec.projection import extract_projected_features
from chordrec.run import read_intervals, save_csv, save_intervals, save_json
from chordrec.strum_metrics import _chord_reference, evaluate_intervals
from chordrec.strum_study import pooled_metrics
from episode_diagnostic import classify, observables

METHODS = ("joint_model", "projection_viterbi", "relative")
EPS = 1e-12
FACTOR_KEYS = ("pattern", "middle_seconds", "reattack")
IDENTITY_KEYS = ("id", "anchor_source", "pair_id", "cross_instrument_group",
                 "instrument", "fingering", "quality", *FACTOR_KEYS, "paired_label_contrast")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_path(path):
    return str(Path(path).resolve().relative_to(ROOT))


def predict_methods(features, times, scores, config, method_order):
    """Decode acoustic inputs only; construction labels and times are absent."""
    if len(method_order) != 3 or set(method_order) != set(METHODS):
        raise ValueError("Expected each frozen method exactly once")
    started = time.perf_counter()
    projection = projection_cells(features, times)
    costs = {"projection_cells_seconds": time.perf_counter() - started, "decoder_seconds": {}}
    predictions, paths = {}, {}
    for method in method_order:
        started = time.perf_counter()
        if method == "projection_viterbi":
            paths[method] = decode(features["chroma"], features["rms"], {**config, "switch_penalty": 8.0})
            predictions[method] = prediction_intervals(features["times"], paths[method],
                                                      float(features["duration"]), LABELS)
        else:
            mode = "unrestricted" if method == "joint_model" else "relative"
            paths[method] = constrained_path(scores, projection, mode)
            predictions[method] = path_intervals(times, paths[method], float(features["duration"]))
        costs["decoder_seconds"][method] = time.perf_counter() - started
    return predictions, paths, projection, costs


def compute_observables(saved, frames, duration):
    """Retain the inherited run definitions before reading any reference."""
    times, path = np.asarray(saved["times"]), np.asarray(saved["path_joint_model"])
    if not len(times):
        if path.size or np.asarray(saved["neural"]).shape != (0, 24):
            raise ValueError("Malformed empty event arrays")
        return []
    rows = observables(saved, frames, duration)
    indices = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    ends = np.r_[times[1:], duration]
    bounds = [(float(times[lo]), float(ends[hi - 1])) for lo, hi in zip(indices[:-1], indices[1:])]
    for row in rows:
        index = row["run_index"]
        for name, position in (("left", index - 1), ("centre", index), ("right", index + 1)):
            start, end = bounds[position] if position < len(bounds) else (None, None)
            row[f"{name}_start"] = start
            row[f"{name}_end"] = end
    return rows


def interval_overlap(start, end, intervals):
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b, *_ in intervals)


def annotate_observables(rows, metrics, reference, duration):
    """Attach evaluation categories and overlap without changing observations."""
    chord = _chord_reference(reference, duration)
    padding = [(a, b) for a, b, label in reference if label == "N"]
    result = []
    for observed in rows:
        row = dict(observed)
        row.update(classify(row, metrics, chord))
        for name in ("left", "centre", "right"):
            a, b = row[f"{name}_start"], row[f"{name}_end"]
            row[f"{name}_chord_overlap_seconds"] = interval_overlap(a, b, chord) if a is not None else None
            row[f"{name}_padding_overlap_seconds"] = interval_overlap(a, b, padding) if a is not None else None
        row["any_padding_overlap"] = any((row[f"{name}_padding_overlap_seconds"] or 0) > EPS
                                          for name in ("left", "centre", "right"))
        left, centre, right = (row[f"projection_{name}_margin"] for name in ("left", "centre", "right"))
        row.update(inner_below_left=centre < left - EPS,
                   inner_below_right=centre < right - EPS if row["is_aba"] else None,
                   inner_below_both=centre < min(left, right) - EPS if row["is_aba"] else None,
                   absolute_inner_negative=centre < -EPS,
                   whole_run_nonpositive=not row["projection_both_flanks_positive"] if row["is_aba"] else None,
                   reference_a_seconds=None, reference_b_seconds=None,
                   isolated_correct_seconds_delta=None, isolated_effect=None, matched_ends_removed=None)
        if row["is_aba"]:
            a, b = row["before"], row["after"]
            da = interval_overlap(row["start"], row["end"], [r for r in chord if r[2] == a])
            db = interval_overlap(row["start"], row["end"], [r for r in chord if r[2] == b])
            delta = da - db
            removed = sum(any(abs(p["prediction_time"] - timestamp) < 1e-8
                              and p["before"] == before and p["after"] == after
                              for p in metrics["change_pairs"])
                          for timestamp, before, after in ((row["start"], a, b), (row["end"], b, a)))
            row.update(reference_a_seconds=da, reference_b_seconds=db,
                       isolated_correct_seconds_delta=delta,
                       isolated_effect="improves" if delta > 1e-9 else "harms" if delta < -1e-9 else "neutral",
                       matched_ends_removed=removed)
        result.append(row)
    return result


def attack_diagnostics(times, prediction, clip, tolerance=0.1):
    """Match saved detected attacks to constructed attacks for evaluation only."""
    expected = np.asarray(clip["attack_samples"], dtype=float) / clip["sample_rate"]
    times = np.asarray(times, dtype=float)
    pairs = _match_boundaries(expected.tolist(), times.tolist(), tolerance)
    initial = next((predicted for target, predicted in pairs if target == expected[0]), None)
    first_entry = next((float(a) for a, _, label in prediction if label in LABELS[:24]), None)
    entries = [float(right[0]) for left, right in zip(prediction, prediction[1:])
               if left[2] == "N" and right[2] in LABELS[:24]]
    start, end = clip["chord_span_seconds"]
    return {"scheduled_attacks": len(expected), "detected_attacks": len(times), "matched_attacks": len(pairs),
            "missed_attacks": len(expected) - len(pairs), "unmatched_detected_attacks": len(times) - len(pairs),
            "attack_pairs": [{"reference_time": a, "prediction_time": b} for a, b in pairs],
            "initial_attack_detected": initial is not None,
            "initial_attack_latency_seconds": initial - expected[0] if initial is not None else None,
            "first_chord_time": first_entry,
            "first_chord_latency_seconds": first_entry - expected[0] if first_entry is not None else None,
            "first_n_to_chord_time": entries[0] if entries else None,
            "n_to_chord_entries_in_chord_span": sum(start < t < end for t in entries)}


def both_edges_retained(metrics, clip):
    if clip["pattern"] != "ABA":
        return None
    return all(any(p["reference_time"] == time and p["before"] == before and p["after"] == after
                   for p in metrics["change_pairs"]) for time, before, after in clip["true_changes"])


def grouped_rows(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def aggregate_results(rows, observed=None):
    """Keep source dependence explicit; all summaries are descriptive totals."""
    dimensions = {"overall": (), "factor": FACTOR_KEYS, "instrument": ("instrument",),
                  "fingering": ("fingering",), "instrument_fingering": ("instrument", "fingering"),
                  "factor_instrument_fingering": (*FACTOR_KEYS, "instrument", "fingering"),
                  "source_pair": ("pair_id",), "source_pair_factor": ("pair_id", *FACTOR_KEYS),
                  "anchor_factor": ("anchor_source", *FACTOR_KEYS)}
    output = []
    for scope, fields in dimensions.items():
        keys = ("method", *fields)
        for key, group in sorted(grouped_rows(rows, keys).items()):
            row = {"scope": scope, "method": key[0],
                   **{k: None for k in ("anchor_source", "pair_id", "instrument", "fingering", *FACTOR_KEYS)},
                   **dict(zip(keys, key)), **pooled_metrics(group)}
            row.update(directed_anchors=len({r["anchor_source"] for r in group}),
                       source_pairs=len({r["pair_id"] for r in group}),
                       unmatched_label_changes=sum(r["change_unmatched_predictions"] for r in group),
                       true_excursion_clips=sum(r["both_true_edges_retained"] is not None for r in group),
                       both_true_edges_retained=sum(r["both_true_edges_retained"] is True for r in group),
                       scheduled_attacks=sum(r["scheduled_attacks"] for r in group),
                       matched_attacks=sum(r["matched_attacks"] for r in group),
                       missed_attacks=sum(r["missed_attacks"] for r in group),
                       zero_neural_onset_clips=sum(r["detected_attacks"] == 0 for r in group),
                       initial_attack_misses=sum(not r["initial_attack_detected"] for r in group))
            output.append(row)
    return output


CONTRAST_KEYS = ("duration_accuracy", "correct_seconds", "change_matches", "change_reference_count",
                 "change_unmatched_predictions", "stable_switches", "stable_switches_per_minute")


def paired_contrasts(rows):
    """Return 352 label contrasts per method and paired decoder contrasts."""
    labels, methods = [], []
    for (_, method), group in sorted(grouped_rows(rows, ("paired_label_contrast", "method")).items()):
        by_pattern = {r["pattern"]: r for r in group}
        if len(group) != 2 or set(by_pattern) != {"AAA", "ABA"}:
            raise ValueError("Incomplete or repeated AAA/ABA pair")
        a, b = by_pattern["AAA"], by_pattern["ABA"]
        labels.append({**{key: a[key] for key in IDENTITY_KEYS if key not in ("id", "pattern")},
                       "method": method, "aaa_id": a["id"], "aba_id": b["id"],
                       "aba_both_edges_retained": b["both_true_edges_retained"],
                       **{f"delta_{key}": b[key] - a[key] for key in CONTRAST_KEYS}})
    for identifier, group in sorted(grouped_rows(rows, ("id",)).items()):
        by_method = {r["method"]: r for r in group}
        if len(group) != 3 or set(by_method) != set(METHODS):
            raise ValueError("Incomplete or repeated method comparison")
        a = by_method["joint_model"]
        for method in ("projection_viterbi", "relative"):
            b = by_method[method]
            methods.append({**{key: a[key] for key in IDENTITY_KEYS}, "candidate": method,
                            "baseline": "joint_model", "baseline_both_edges": a["both_true_edges_retained"],
                            "candidate_both_edges": b["both_true_edges_retained"],
                            **{f"delta_{key}": b[key] - a[key] for key in CONTRAST_KEYS}})
    return {"label_pairs": labels, "method_pairs": methods}


def observable_summaries(rows):
    output = []
    dimensions = {"overall": (), "factor": FACTOR_KEYS, "source_pair": ("pair_id",),
                  "instrument_fingering": ("instrument", "fingering")}
    for scope, fields in dimensions.items():
        keys = (*fields, "transition_category", "excursion_category", "any_padding_overlap")
        for key, group in sorted(grouped_rows(rows, keys).items()):
            row = {"scope": scope, **{k: None for k in (*FACTOR_KEYS, "pair_id", "instrument", "fingering")},
                   **dict(zip(keys, key)), "rows": len(group), "clips": len({r["id"] for r in group}),
                   "source_pairs": len({r["pair_id"] for r in group})}
            for name in ("local_projection_positive", "projection_both_flanks_positive", "whole_run_nonpositive",
                         "inner_below_left", "inner_below_right", "inner_below_both", "absolute_inner_negative"):
                eligible = [r[name] for r in group if r[name] is not None]
                row[name + "_eligible"] = len(eligible)
                row[name + "_count"] = sum(eligible)
            for condition in ("inner_below_left", "inner_below_right", "inner_below_both", "absolute_inner_negative"):
                selected = [r for r in group if r["is_aba"] and r[condition]]
                row[condition + "_isolated_episodes"] = len(selected)
                for effect in ("improves", "harms", "neutral"):
                    part = [r for r in selected if r["isolated_effect"] == effect]
                    row[f"{condition}_{effect}_episodes"] = len(part)
                    row[f"{condition}_{effect}_seconds"] = sum(abs(r["isolated_correct_seconds_delta"]) for r in part)
                row[condition + "_matched_ends_removed"] = sum(r["matched_ends_removed"] for r in selected)
            output.append(row)
    return output


def contrast_summaries(contrasts):
    """Average paired differences within source pairs, with no independence test."""
    output = []
    for family, rows in contrasts.items():
        method_key = "method" if family == "label_pairs" else "candidate"
        for scope, fields in (("overall", ()), ("source_pair", ("pair_id",)),
                              ("instrument_fingering", ("instrument", "fingering"))):
            keys = (method_key, *fields)
            for key, group in sorted(grouped_rows(rows, keys).items()):
                row = {"family": family, "scope": scope, "method": key[0], "pair_id": None,
                       "instrument": None, "fingering": None, **dict(zip(fields, key[1:])),
                       "paired_comparisons": len(group), "source_pairs": len({r["pair_id"] for r in group})}
                for metric in CONTRAST_KEYS:
                    values = [r[f"delta_{metric}"] for r in group]
                    row[f"mean_delta_{metric}"] = float(np.mean(values))
                output.append(row)
    return output


def failure_reports(metric_rows, observed):
    """Include zero denominators for fixed counterexample checks and categories."""
    base = [r for r in metric_rows if r["method"] == "joint_model"]
    by_clip = defaultdict(list)
    for row in observed:
        by_clip[row["id"]].append(row)
    output = []
    for scope, fields in (("overall", ()), ("factor", FACTOR_KEYS), ("source_pair", ("pair_id",)),
                          ("instrument_fingering", ("instrument", "fingering"))):
        for key, clips in sorted(grouped_rows(base, fields).items()):
            available = [r for clip in clips for r in by_clip[clip["id"]]]
            for padding in ("all", "without_padding", "with_padding"):
                selected = [r for r in available if padding == "all"
                            or r["any_padding_overlap"] == (padding == "with_padding")]
                true = [r for r in selected if r["transition_category"] == "true_matched"]
                true_aba = [r for r in selected if r["excursion_category"] == "true_excursion"]
                row = {"scope": scope, **{k: None for k in (*FACTOR_KEYS, "pair_id", "instrument", "fingering")},
                       **dict(zip(fields, key)), "padding_stratum": padding, "clips_in_scope": len(clips),
                       "clips_with_observations": len({r["id"] for r in selected}), "transition_rows": len(selected),
                       "correct_transition_denominator": len(true),
                       "correct_transitions_nonpositive_local": sum(not r["local_projection_positive"] for r in true),
                       "true_excursion_denominator": len(true_aba),
                       "true_excursions_nonpositive_whole_run": sum(r["whole_run_nonpositive"] for r in true_aba),
                       "true_excursions_negative_absolute_centre": sum(r["absolute_inner_negative"] for r in true_aba)}
                for category in ("true_matched", "stable_false", "unmatched_nonstable", "outside_reference"):
                    row["transitions_" + category] = sum(r["transition_category"] == category for r in selected)
                for category in ("true_excursion", "false_excursion", "other_excursion", "not_aba"):
                    row[category] = sum(r["excursion_category"] == category for r in selected)
                output.append(row)
    return output


def cached_projection(audio, cache, config):
    """Cache the unchanged projection extractor; time its I/O calls separately."""
    sources = {relative_path(ROOT / "chordrec" / f"{name}.py"):
               digest(ROOT / "chordrec" / f"{name}.py") for name in ("projection", "harmonic", "audio", "model")}
    specification = {"audio_sha256": digest(audio), "config": config, "sources": sources,
                     "cache_writer_sha256": digest(__file__)}
    key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    folder = Path(cache) / key
    archive, metadata_path = folder / "features.npz", folder / "metadata.json"
    reused = metadata_path.exists()
    current = {"cache_reused": reused, "projection_audio_read_seconds": 0.0,
               "projection_resampling_seconds": 0.0, "projection_feature_compute_seconds": 0.0,
               "projection_extract_total_seconds": 0.0, "cache_write_seconds": 0.0}
    if reused:
        metadata = json.loads(metadata_path.read_text())
        if metadata["specification"] != specification or digest(archive) != metadata["archive_sha256"]:
            raise ValueError("Projection cache differs from its recorded inputs")
    else:
        original_read, original_resample = sf.read, librosa.resample

        def timed_read(*args, **kwargs):
            started = time.perf_counter()
            result = original_read(*args, **kwargs)
            current["projection_audio_read_seconds"] += time.perf_counter() - started
            return result

        def timed_resample(*args, **kwargs):
            started = time.perf_counter()
            result = original_resample(*args, **kwargs)
            current["projection_resampling_seconds"] += time.perf_counter() - started
            return result

        started = time.perf_counter()
        with patch.object(sf, "read", timed_read), patch.object(librosa, "resample", timed_resample):
            extracted = extract_projected_features(audio, config)
        current["projection_extract_total_seconds"] = time.perf_counter() - started
        current["projection_feature_compute_seconds"] = (current["projection_extract_total_seconds"]
                                                         - current["projection_audio_read_seconds"]
                                                         - current["projection_resampling_seconds"])
        folder.mkdir(parents=True, exist_ok=False)
        started = time.perf_counter()
        np.savez_compressed(archive, chroma=extracted["harmonic"], times=extracted["times"],
                            rms=extracted["rms"], duration=extracted["duration"], tuning=extracted["tuning"])
        current["cache_write_seconds"] = time.perf_counter() - started
        metadata = {"specification": specification, "archive_sha256": digest(archive), "initial_costs": dict(current),
                    "instrumentation": "Timers wrap unchanged soundfile.read and librosa.resample calls; output and configuration are unchanged."}
        save_json(metadata_path, metadata)
    started = time.perf_counter()
    with np.load(archive, allow_pickle=False) as arrays:
        features = {name: arrays[name].copy() for name in arrays.files}
    current["cache_read_seconds"] = time.perf_counter() - started
    return features, current, {relative_path(p): digest(p) for p in (archive, metadata_path)}


def validate_external(source, clip, audio_hash, expected):
    """Validate saved outputs and inference provenance without running a model."""
    metadata = json.loads((source / "metadata.json").read_text())
    for key in ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels",
                "sample_rate", "fps", "segment_seconds"):
        if metadata[key] != expected[key]:
            raise ValueError(f"External inference differs: {key}")
    if (metadata["audio_sha256"] != audio_hash or metadata["onset_threshold"] != 0.3
            or metadata["duration"] != clip["duration_seconds"]
            or metadata["original_sample_rate"] != clip["sample_rate"]):
        raise ValueError("External audio or inference settings differ")
    arrays = []
    for filename in ("events.npz", "frames.npz"):
        with np.load(source / filename, allow_pickle=False) as data:
            arrays.append({key: data[key].copy() for key in data.files})
    events, frames = arrays
    for data in arrays:
        if list(data["chord_labels"]) != list(LABELS[:24]):
            raise ValueError("Saved label order differs")
        scores, times = data["chord_scores"], data["times"]
        if (times.ndim != 1 or scores.shape != (len(times), 24)
                or not np.isfinite(times).all() or not np.isfinite(scores).all()
                or np.any(np.diff(times) <= 0) or np.any(times < 0)
                or np.any(times >= clip["duration_seconds"])):
            raise ValueError("Malformed saved times or scores")
    if (metadata["events"] != len(events["times"]) or metadata["retained_frames"] != len(frames["times"])
            or float(frames["fps"]) != 100 or float(frames["duration"]) != clip["duration_seconds"]
            or not len(frames["times"])
            or not np.array_equal(frames["times"], np.arange(len(frames["times"])) / 100)):
        raise ValueError("Saved frame geometry differs")
    indices = np.rint(events["times"] * 100).astype(int)
    retained = indices < len(frames["times"])
    # A sub-frame event before the audio end may round to the first cropped
    # frame. The released adapter sampled that event before cropping frames.
    if (not np.array_equal(indices, events["indices"]) or np.any(indices >= metadata["raw_frames"])
            or not np.array_equal(events["chord_scores"][retained], frames["chord_scores"][indices[retained]])
            or list(events["labels"]) != list(np.asarray(LABELS[:24])[events["chord_scores"].argmax(axis=1)])):
        raise ValueError("Saved events and frame scores disagree")
    if not np.all(retained):
        with np.load(source / "raw_outputs.npz", allow_pickle=False) as raw:
            if (raw["chords_output"].shape != (metadata["raw_frames"], 24)
                    or float(raw["fps"]) != 100
                    or not np.array_equal(events["chord_scores"][~retained], raw["chords_output"][indices[~retained]])):
                raise ValueError("Cropped-edge events differ from saved raw outputs")
    return events, frames, metadata, read_intervals(source / "prediction.csv")


def verify_hashes(document):
    for path, expected in document["input_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    frozen = document["inherited_method_freeze"]
    for path, expected in frozen["sources"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen method changed: {path}")
    for path, expected in frozen["external_sources"].items():
        if digest(Path(frozen["external_root"]) / path) != expected:
            raise ValueError(f"External source changed: {path}")
    if digest(frozen["checkpoint"]) != frozen["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")


def run(protocol_path, render_path, external, cache, output):
    """Evaluate all manifest rows once, retaining empty and failed predictions."""
    if output.exists():
        raise FileExistsError(f"Use a fresh evaluation directory: {output}")
    started = time.perf_counter()
    protocol = json.loads(protocol_path.read_text())
    verify_hashes(protocol)
    rendered = json.loads(render_path.read_text())
    if rendered["protocol_sha256"] != digest(protocol_path):
        raise ValueError("Rendered audio uses a different protocol")
    by_id = {r["id"]: r for r in rendered["clips"]}
    if len(by_id) != len(rendered["clips"]) or set(by_id) != {r["id"] for r in protocol["clips"]}:
        raise ValueError("Rendered clip coverage differs")
    baseline = ROOT / "results/strumming_comparison/baseline_selection.json"
    expected_path = ROOT / "results/strumming_comparison/external/development/run.json"
    expected = json.loads(expected_path.read_text())
    config = json.loads(baseline.read_text())["config"]
    inputs = {relative_path(p): digest(p) for p in (protocol_path, render_path, baseline, expected_path)}
    neural_run = json.loads((external / "run.json").read_text())
    for key in ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels",
                "sample_rate", "fps", "segment_seconds"):
        if neural_run[key] != expected[key]:
            raise ValueError(f"External run provenance differs: {key}")
    execution_freeze = ROOT / "results/whole_change/controlled/execution_freeze.json"
    if (neural_run["protocol_sha256"] != digest(protocol_path)
            or neural_run["execution_freeze_sha256"] != digest(execution_freeze)
            or neural_run["render_manifest_sha256"] != digest(render_path)
            or neural_run["validated_audio_count"] != len(protocol["clips"])):
        raise ValueError("External run uses a different execution freeze")
    inputs[relative_path(external / "run.json")] = digest(external / "run.json")
    inputs[relative_path(execution_freeze)] = digest(execution_freeze)
    sources = {r["source_id"]: r for r in protocol["source_records"]}
    rows, observed, costs, checks = [], [], [], []
    output.mkdir(parents=True)
    for clip in sorted(protocol["clips"], key=lambda row: row["processing_index"]):
        clip_started = time.perf_counter()
        render = by_id[clip["id"]]
        audio = ROOT / render["audio"]
        if (render["audio"] != clip["planned_audio"] or render["samples"] != clip["samples"]
                or render["sample_rate"] != clip["sample_rate"]
                or render["construction_sha256"] != clip["construction_sha256"]
                or render["audio_sha256"] != digest(audio)):
            raise ValueError(f"Rendered clip mismatch: {clip['id']}")
        info = sf.info(audio)
        if (info.frames, info.samplerate, info.channels, info.subtype) != (clip["samples"], 44100, 1, "FLOAT"):
            raise ValueError("Rendered audio header differs")
        inputs[relative_path(audio)] = render["audio_sha256"]
        source = external / clip["id"]
        load_started = time.perf_counter()
        events, frames, metadata, adapter_prediction = validate_external(source, clip, render["audio_sha256"], expected)
        external_read_seconds = time.perf_counter() - load_started
        for name in ("events.npz", "frames.npz", "metadata.json", "prediction.csv"):
            inputs[relative_path(source / name)] = digest(source / name)
        if np.any(events["indices"] >= len(frames["times"])):
            inputs[relative_path(source / "raw_outputs.npz")] = digest(source / "raw_outputs.npz")
        features, feature_costs, feature_hashes = cached_projection(audio, cache, config)
        inputs.update(feature_hashes)
        if float(features["duration"]) != clip["duration_seconds"]:
            raise ValueError("Projection duration differs")
        predictions, paths, projection, decoder_costs = predict_methods(
            features, events["times"], events["chord_scores"], config, clip["method_order"])
        if predictions["joint_model"] != adapter_prediction:
            raise AssertionError("Joint output differs from the released adapter")
        saved = {"times": events["times"], "neural": events["chord_scores"], "projection": projection,
                 "path_joint_model": paths["joint_model"]}
        observation_started = time.perf_counter()
        unlabelled_rows = compute_observables(saved, frames, clip["duration_seconds"])
        observation_seconds = time.perf_counter() - observation_started
        # Reference access starts here, after all predictions and observables exist.
        scoring_started = time.perf_counter()
        reference = clip["reference_intervals"]
        anchor = sources[clip["anchor_source"]]
        identity = {key: clip[key] for key in IDENTITY_KEYS if key in clip}
        identity.update(instrument=anchor["instrument"], fingering=anchor["fingering"], quality=anchor["quality"])
        clip_metrics = {}
        for method, prediction in predictions.items():
            metrics = evaluate_intervals(reference, prediction, clip["duration_seconds"],
                                         tolerance=0.1, stable_margin=0.1)
            diagnostic = attack_diagnostics(events["times"], prediction, clip)
            clip_metrics[method] = metrics
            rows.append({**identity, "method": method, **metrics, **diagnostic,
                         "both_true_edges_retained": both_edges_retained(metrics, clip)})
        annotated = annotate_observables(unlabelled_rows, clip_metrics["joint_model"], reference, clip["duration_seconds"])
        observed.extend({**identity, **row} for row in annotated)
        scoring_seconds = time.perf_counter() - scoring_started
        write_started = time.perf_counter()
        folder = output / "predictions" / clip["id"]
        save_intervals(folder / "reference.csv", reference)
        for method, prediction in predictions.items():
            save_intervals(folder / f"{method}.csv", prediction)
        np.savez_compressed(folder / "evidence.npz", **saved, path_relative=paths["relative"],
                            path_projection_viterbi=paths["projection_viterbi"])
        save_json(folder / "observables_before_reference.json", unlabelled_rows)
        write_seconds = time.perf_counter() - write_started
        costs.append({"id": clip["id"], "processing_index": clip["processing_index"],
                      "method_order": clip["method_order"], "render_compute_seconds": render["render_compute_seconds"],
                      "render_write_seconds": render["write_seconds"],
                      "external_output_read_validation_seconds": external_read_seconds,
                      "neural_stages": {k: metadata[k] for k in (
                          "audio_loading_resampling_seconds", "enframe_seconds", "network_including_spectrogram_seconds",
                          "postprocessing_seconds", "audio_to_intervals_seconds")},
                      **feature_costs, **decoder_costs, "observable_seconds": observation_seconds,
                      "scoring_seconds": scoring_seconds, "output_write_seconds": write_seconds,
                      "evaluation_wall_seconds": time.perf_counter() - clip_started})
        checks.append({"id": clip["id"], "unrestricted_equals_adapter": True,
                       "neural_events": len(events["times"]), "observable_rows": len(unlabelled_rows),
                       "scoreable_seconds": clip_metrics["joint_model"]["scoreable_seconds"]})
        print(f"[{len(checks)}/{len(protocol['clips'])}] {clip['id']}", flush=True)
    contrasts = paired_contrasts(rows)
    documents = {"per_clip": rows, "observables": observed, "summary": aggregate_results(rows),
                 "observable_summary": observable_summaries(observed), "costs": costs, "checks": checks,
                 "failure_reports": failure_reports(rows, observed),
                 **contrasts, "contrast_summary": contrast_summaries(contrasts)}
    for name, data in documents.items():
        save_json(output / f"{name}.json", data)
        if name not in ("per_clip", "costs"):
            save_csv(output / f"{name}.csv", data)
    # Flat per-clip table keeps counts and rates; nested event matches stay in JSON.
    save_csv(output / "per_clip.csv", [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    save_json(output / "inputs.json", inputs)
    verify_hashes(protocol)
    for path, expected_hash in inputs.items():
        if digest(ROOT / path) != expected_hash:
            raise ValueError(f"Input changed during evaluation: {path}")
    local_sources = (Path(__file__), HERE / "episode_diagnostic.py", HERE / "controlled_design.py")
    save_json(output / "run.json", {
        "protocol_sha256": digest(protocol_path), "render_manifest_sha256": digest(render_path),
        "execution_freeze_sha256": digest(execution_freeze),
        "source_sha256": {relative_path(p): digest(p) for p in local_sources},
        "clips": len(checks), "method_rows": len(rows), "label_pairs_per_method": len(contrasts["label_pairs"]) // 3,
        "observable_rows": len(observed), "evaluation_wall_seconds": time.perf_counter() - started,
        "neural_model_loading_seconds": neural_run.get("model_loading_seconds"),
        "neural_warmup_seconds": neural_run.get("warmup_seconds"),
        "neural_wall_seconds_including_output_io": neural_run.get("wall_seconds_including_output_io"),
        "neural_pre_inference_validation_seconds": neural_run.get("pre_inference_validation_seconds"),
        "neural_validated_audio_count": neural_run["validated_audio_count"],
        "render_timing": rendered["timing"],
        "projection_warmup_performed": False,
        "cost_scope": "Each shared projection extraction includes file read, resampling and all features. Initial library/JIT costs remain in the first extraction. Cache reads/writes, saved neural stages, rendering and decoding are separate. Extraction totals contain their sub-stages; do not add both. Decoder costs are not end-to-end method runtimes.",
        "attack_scope": "Detected-attack counts come from the shared neural event detector for every decoder; entry diagnostics use each decoder's intervals.",
        "inference_scope": "Only frozen baseline decoders. Construction labels and attacks are accessed only during evaluation.",
        "independence": "All derived conditions and reciprocal directions remain grouped within 44 source pairs; descriptive summaries only.",
    })
    artifacts = {relative_path(p): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    save_json(output / "artifacts.json", artifacts)
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=HERE / "controlled_protocol.json")
    parser.add_argument("--render-manifest", type=Path, default=ROOT / "results/whole_change/controlled/render_manifest.json")
    parser.add_argument("--external", type=Path, default=ROOT / "results/whole_change/controlled/external")
    parser.add_argument("--cache", type=Path, default=ROOT / "results/whole_change/controlled/features")
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/controlled/evaluation")
    args = parser.parse_args()
    from controlled_execute import check
    check()
    if digest(args.protocol) != digest(HERE / "controlled_protocol.json"):
        raise ValueError("The CLI requires the frozen controlled protocol")
    with threadpool_limits(limits=1):
        run(args.protocol, args.render_manifest, args.external, args.cache, args.output)
    check()


if __name__ == "__main__":
    main()
