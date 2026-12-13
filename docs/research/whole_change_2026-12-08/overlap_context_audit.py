"""Independent post-completion audit; no model, FFT or diagnostic kernels.

Reconstructs published deframe slices, event observations, full mixed-cell
reference overlaps and every fixed summary. Only the established interval
matcher is reused. Equality of persisted outputs is not an independent rerun
of the network, frontend or audio loader.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.strum_metrics import evaluate_intervals

STUDY = ROOT / "results/whole_change/overlap_context"
OUT = ROOT / "results/whole_change/overlap_context_audit"
LABELS = [f"{r}:{q}" for q in ("maj", "min") for r in
          ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")]
CHOICES = ("keep_E", "support_P", "third", "shared_candidate", "third_from_agreement", "no_alternate")
EFFECTS = ("beneficial", "harmful", "equal_supported", "both_wrong", "unsupported")
COVERAGE = ("no_alternate", "local_edge", "real_frontend_padding", "context_padding", "core")
BINS = ("low_E__low_P", "low_E__high_P", "high_E__low_P", "high_E__high_P")
EDGES = ("initial", "no_switch", "labelled_match", "timing_only", "stable_interior", "other")
LEDGER, CHECKS = {}, Counter()


def require(condition, name):
    if not condition:
        raise AssertionError(name)
    CHECKS[name.split(":")[0]] += 1


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def track(path, expected=None):
    name, value = rel(path), sha(path)
    require(expected is None or value == expected, f"hash:{name}")
    require(name not in LEDGER or LEDGER[name] == value, f"stable_hash:{name}")
    LEDGER[name] = value
    return value


def read(path):
    track(path)
    return json.loads(Path(path).read_text())


def archive(path):
    track(path)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def equal(left, right, name, tolerance=0.):
    if isinstance(left, dict):
        require(isinstance(right, dict) and set(left) == set(right), f"dict_keys:{name}")
        for k in left:
            equal(left[k], right[k], name + "/" + k, tolerance)
    elif isinstance(left, (list, tuple)):
        require(isinstance(right, (list, tuple)) and len(left) == len(right), f"list_length:{name}")
        for i, (a, b) in enumerate(zip(left, right)):
            equal(a, b, name + "/" + str(i), tolerance)
    elif isinstance(left, (float, np.floating)):
        require(right is not None and np.isfinite(left) and np.isfinite(right)
                and abs(left - right) <= tolerance, f"number:{name}")
    else:
        require(left == right, f"value:{name}")


def arrays(left, right, name, tolerance=0., dtype=True):
    left, right = np.asarray(left), np.asarray(right)
    require(left.shape == right.shape, f"array_shape:{name}")
    require(not dtype or left.dtype == right.dtype, f"array_dtype:{name}")
    if left.dtype.kind in "fci":
        require(np.isfinite(left).all() and np.isfinite(right).all(), f"array_finite:{name}")
    require(np.array_equal(left, right) if tolerance == 0 else
            np.allclose(left, right, rtol=0, atol=tolerance), f"array_values:{name}")


def published_layout(length):
    """Construct the full selected stream by concatenating author slices."""
    blocks = (length + 159999) // 160000
    n = 2 * blocks - 1
    sections = [(0, 0, 1001)] if n == 1 else (
        [(0, 0, 750)] + [(i, 250, 750) for i in range(1, n - 1)] + [(n - 1, 250, 1000)])
    selected = np.asarray([(i, k) for i, start, stop in sections for k in range(start, stop)])
    arrays(500 * selected[:, 0] + selected[:, 1], np.arange(len(selected)), "published_stream")
    return blocks * 160000, selected, sections


def event_geometry(g, length, layout):
    i, k = map(int, layout[g])
    n = 2 * ((length + 159999) // 160000) - 1
    eligible = [(j, g - j * 500) for j in range(n)
                if 0 <= g - j * 500 <= (1000 if n == 1 else 999)]
    alt = [v for v in eligible if v != (i, k)]
    require(len(alt) <= 1, "at_most_one_alternate")
    j, l = alt[0] if alt else (None, None)
    local = 15 <= k <= 985
    altlocal = 15 <= l <= 985 if alt else None
    real = 2304 <= 160 * g <= length - 2304
    padding = max(0, min(160000, 80000 * i + 160000 - length))
    altpadding = max(0, min(160000, 80000 * j + 160000 - length)) if alt else None
    coverage = ("no_alternate" if not alt else "local_edge" if not (local and altlocal)
                else "real_frontend_padding" if not real else "context_padding"
                if padding or altpadding else "core")
    return dict(selected_segment=i, selected_local_frame=k,
        alternate_segment=j, alternate_local_frame=l, selected_local_complete=local,
        alternate_local_complete=altlocal, real_frontend_complete=real,
        selected_context_padding_samples=padding, alternate_context_padding_samples=altpadding,
        geometry_group=coverage, core=coverage == "core",
        dropped_endpoint_views=[v for v in range(n) if n > 1 and g == 500 * v + 1000],
        seam_distance_frames=min(abs(g - (750 + 500 * v)) for v in range(n - 1)) if n > 1 else None)


def reference_targets(times, reference, duration):
    result = np.zeros((len(times), 24))
    for j, (lo, hi) in enumerate(zip(times, [*times[1:], duration])):
        for start, stop, label in reference:
            result[j, LABELS.index(label)] += max(0., min(hi, stop) - max(lo, start))
    prefix = times[0] if len(times) else duration
    prefix_support = sum(max(0., min(prefix, stop) - start) for start, stop, _ in reference if start < prefix)
    full = sum(stop - start for start, stop, _ in reference)
    require(abs(result.sum() + prefix_support - full) <= 1e-9, "reference_partition")
    return result, float(prefix_support), float(full)


def original_intervals(times, path, duration):
    boundaries = {0.: "N"}
    for t, c in zip(times, path):
        boundaries[float(t)] = LABELS[int(c)]
    starts = []
    for t, label in sorted(boundaries.items()):
        if not starts or starts[-1][1] != label:
            starts.append((t, label))
    return [(t, starts[i + 1][0] if i + 1 < len(starts) else duration, c)
            for i, (t, c) in enumerate(starts)]


def old_links(times, identities):
    result = {}
    for entry in identities:
        t = entry["prediction_time"] if isinstance(entry, dict) else entry
        hits = [j for j, value in enumerate(times) if value == t]
        if not hits:
            hits = [j for j, value in enumerate(times) if abs(value - t) <= 1e-8]
        require(len(hits) == 1 and hits[0] not in result, "unique_legacy_edge_join")
        result[hits[0]] = entry
    return result


def summarize_members(rows):
    counts = Counter(r["effect"] for r in rows)
    nonzero = counts["beneficial"] + counts["harmful"]
    return dict(events=len(rows), records=len({r["id"] for r in rows}),
        source_groups=len({r["source_group"] for r in rows}),
        effect_counts={k: counts[k] for k in EFFECTS},
        target_support_seconds=sum(r["target_support_seconds"] for r in rows),
        positive_gain_seconds=sum(r["gain_seconds"] for r in rows if r["gain_seconds"] > 0),
        negative_gain_seconds=sum(r["gain_seconds"] for r in rows if r["gain_seconds"] < 0),
        beneficial_fraction_among_nonzero_effects=counts["beneficial"] / nonzero if nonzero else None,
        original_labelled_match_events=sum(r["labelled_match"] for r in rows),
        original_timing_match_events=sum(r["timing_match"] for r in rows),
        original_stable_switch_events=sum(r["stable_switch"] for r in rows),
        dE_quartiles=np.percentile([r["dE"] for r in rows], [25, 50, 75]).tolist() if rows else None,
        dP_quartiles=np.percentile([r["dP"] for r in rows], [25, 50, 75]).tolist() if rows else None)


def check_summaries(rows, cuts, saved):
    # Populate independent inverted indices instead of producer nested filters.
    expected, coverage, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    datasets = sorted({r["dataset"] for r in rows})
    for d in datasets:
        for c in COVERAGE:
            coverage[d, c] = []
        for support in ("all", "core"):
            for diff in (False, True):
                for choice in CHOICES:
                    expected["dataset", d, support, diff, choice, None] = []
                    if diff:
                        for b in BINS:
                            expected["margin_cell", d, support, diff, choice, b] = []
                        for edge in EDGES:
                            expected["original_edge", d, support, diff, choice, edge] = []
    for r in rows:
        d, diff, c = r["dataset"], r["source_disagreement"], r["choice_relation"]
        coverage[d, r["geometry_group"]].append(r)
        for support in (["all", "core"] if r["core"] else ["all"]):
            expected["dataset", d, support, diff, c, None].append(r)
            groups[d, r["source_group"], support, diff, c].append(r)
            if diff:
                cell = ("low_E" if r["dE"] <= cuts[d]["dE"] else "high_E") + "__" + (
                    "low_P" if r["dP"] <= cuts[d]["dP"] else "high_P")
                expected["margin_cell", d, support, diff, c, cell].append(r)
                expected["original_edge", d, support, diff, c, r["edge_group"]].append(r)
    require(len(saved["rows"]) == len(expected), "summary_rows_count")
    seen = set()
    for r in saved["rows"]:
        key = (r["level"], r["dataset"], r["support"], r["source_disagreement"],
               r["choice_relation"], r.get("margin_cell", r.get("edge_group")))
        require(key in expected and key not in seen, "summary_unique_key")
        seen.add(key)
        stats = summarize_members(expected[key])
        meta = {"level", "dataset", "support", "source_disagreement", "choice_relation", "margin_cell", "edge_group"}
        equal(stats, {k: v for k, v in r.items() if k not in meta}, "summary", 1e-9)
    for name, index, meta in (("coverage", coverage, ("dataset", "geometry_group")),
                             ("group_rows", groups, ("dataset", "source_group", "support", "source_disagreement", "choice_relation"))):
        require(len(saved[name]) == len(index), "summary_group_count")
        seen = set()
        for r in saved[name]:
            key = tuple(r[k] for k in meta)
            require(key in index and key not in seen, "summary_group_unique")
            seen.add(key)
            equal(summarize_members(index[key]), {k: v for k, v in r.items() if k not in meta}, name, 1e-9)
    return dict(summary_rows=len(expected), coverage_rows=len(coverage), source_group_rows=len(groups))


def timer(stage):
    path = (Path(__file__).parent / "overlap_context_prepare_time.txt" if stage == "prepare"
            else STUDY / f"{stage}_time.txt")
    track(path)
    content = path.read_text()
    result = {"path": rel(path)}
    for key, field in (("wall_seconds", "elapsed_seconds"), ("peak_rss_kib", "max_rss_kib"), ("exit_status", "exit_status")):
        values = re.findall(r"^" + re.escape(field) + r"=(\S+)\s*$", content, re.MULTILINE)
        require(len(values) == 1, "one_gnu_time_field")
        result[key] = float(values[0])
    result.update(user_seconds=None, system_seconds=None, unreported="GNU custom format did not record user/system CPU time.")
    require(result["exit_status"] == 0, "successful_stage_timer")
    return result


def record_audit(record, study, order_index):
    ident = record["id"]
    folder = study / "replay" / ident
    seg = archive(folder / "segment_outputs.npz")
    native = {k: archive(ROOT / record["native"][k]) for k in ("raw_outputs", "frames", "events")}
    raw, frames, events = (native[k] for k in ("raw_outputs", "frames", "events"))
    evidence = archive(ROOT / record["evidence"])
    length = int(seg["actual_resampled_samples"])
    padded, layout, slices = published_layout(length)
    n = len(slices)
    require(int(seg["padded_samples"]) == padded, "padded_length")
    arrays(seg["segment_starts_samples"], np.arange(n) * 80000, "segment_starts")
    arrays(seg["global_frame_indices"], np.add.outer(np.arange(n) * 500, np.arange(1001)), "global_grid")
    mask = np.zeros((n, 1001), bool)
    mask[layout[:, 0], layout[:, 1]] = True
    arrays(seg["retained_mask"], mask, "stored_mask")
    rebuilt = {}
    for key, classes in (("chords_output", 24), ("reg_strums_output", 3)):
        require(seg[key].shape == (n, 1001, classes) and seg[key].dtype == np.float32, "segment_shape_dtype")
        rebuilt[key] = np.concatenate([seg[key][i, lo:hi] for i, lo, hi in slices])[:length]
        arrays(rebuilt[key], raw[key], "all_deframed_outputs")
    for key, old in native.items():
        new = archive(folder / "adapter" / (key + ".npz"))
        require(set(new) == set(old), "replayed_archive_keys")
        for name in old:
            arrays(new[name], old[name], "replayed_original:" + name)
    for key, basename in (("events_csv", "events.csv"), ("prediction", "prediction.csv")):
        require((folder / "adapter" / basename).read_bytes() == (ROOT / record["native"][key]).read_bytes(), "replayed_csv_bytes")
    old_metadata = read(ROOT / record["native"]["metadata"])
    new_metadata = read(folder / "adapter/metadata.json")
    stable_metadata = ("source_commit", "source_path", "source_sha256", "checkpoint_path", "checkpoint_sha256",
        "adapter_sha256", "torch_version", "device", "cpu_threads", "sample_rate", "fps", "segment_seconds",
        "chord_labels", "audio_path", "audio_sha256", "original_sample_rate", "duration", "onset_threshold",
        "events", "excluded_padded_events", "raw_frames", "retained_frames")
    for key in stable_metadata:
        equal(new_metadata[key], old_metadata[key], "stable_native_metadata:" + key)
    equal(new_metadata["audio_sha256"], record["audio_sha256"], "manifest_audio_hash")
    equal(new_metadata["duration"], record["duration"], "manifest_duration")
    t, e, p = events["times"], evidence["neural"], evidence["projection"]
    idx = np.rint(t * 100).astype(int)
    arrays(events["indices"], idx, "event_indices")
    raw_order = sorted((i for i, timestamp in enumerate(raw["event_times"]) if 0 <= timestamp < record["duration"]),
                       key=lambda i: (raw["event_times"][i], i))
    for key in ("times", "labels", "actions"):
        value = [raw["event_" + key][i] for i in raw_order]
        rebuilt_events = np.asarray(value, dtype=float) if key == "times" else np.asarray(value)
        arrays(events[key], rebuilt_events, "raw_to_event_" + key)
    arrays(e, rebuilt["chords_output"][idx], "native_event_E")
    arrays(e, events["chord_scores"], "event_evidence_E")
    arrays(t, evidence["times"], "native_event_times")
    require(len(t) == record["event_count"] and p.shape == e.shape, "event_count")
    a, b = np.argmax(e, 1), np.argmax(p, 1)
    arrays(a, evidence["path_joint_model"], "native_path")
    arrays(events["chord_labels"], np.asarray(LABELS), "native_class_order")
    if len(a):
        arrays(events["labels"], np.asarray(LABELS)[a], "native_argmax_labels", dtype=False)
    frame_t = np.arange(len(raw["chords_output"])) / 100
    valid = frame_t < record["duration"]
    arrays(frames["times"], frame_t[valid], "cropped_frame_times")
    arrays(frames["chord_scores"], raw["chords_output"][valid], "cropped_chords")
    arrays(frames["strum_scores"], raw["reg_strums_output"][valid], "cropped_strums")
    rows, alt_e, alt_s, available = [], np.zeros_like(e), np.zeros((len(t), 3)), np.zeros(len(t), bool)
    selected_s = raw["reg_strums_output"][idx].astype(float)
    for j, (timestamp, g, aa, bb) in enumerate(zip(t, idx, a, b)):
        geom = event_geometry(int(g), length, layout)
        z = None
        if geom["alternate_segment"] is not None:
            h, k = geom["alternate_segment"], geom["alternate_local_frame"]
            alt_e[j], alt_s[j], available[j] = seg["chords_output"][h, k], seg["reg_strums_output"][h, k], True
            z = int(np.argmax(alt_e[j]))
        relation = ("no_alternate" if z is None else "shared_candidate" if aa == bb == z else
                    "third_from_agreement" if aa == bb else "keep_E" if z == aa else "support_P" if z == bb else "third")
        row = {key: record[key] for key in ("id", "dataset", "population", "source_group", "channel")}
        row.update(event_index=j, time=float(timestamp), global_frame=int(g), frame_outside_true_crop=g >= len(frames["times"]),
            a=int(aa), b=int(bb), z=z, source_disagreement=bool(aa != bb), choice_relation=relation,
            dE=float(e[j, aa] - e[j, bb]), dP=float(p[j, bb] - p[j, aa]),
            alternate_b_minus_a=float(alt_e[j, bb] - alt_e[j, aa]) if z is not None else None,
            selected_top_ties=int(np.sum(e[j] == max(e[j]))), projection_top_ties=int(np.sum(p[j] == max(p[j]))),
            alternate_top_ties=int(np.sum(alt_e[j] == max(alt_e[j]))) if z is not None else None,
            initial=j == 0, original_label_switch=bool(j > 0 and a[j] != a[j - 1]), **geom)
        rows.append(row)
    saved_arrays = archive(study / "observations" / (ident + ".npz"))
    expected_arrays = dict(times=t, indices=idx, a=a, b=b, E=e, P=p, selected_E=e, alternate_E=alt_e,
        alternate_available=available, selected_strum=selected_s, alternate_strum=alt_s,
        resampled_samples=np.asarray(length), segment_count=np.asarray(n))
    require(set(saved_arrays) == set(expected_arrays), "observation_archive_keys")
    for key, value in expected_arrays.items():
        arrays(saved_arrays[key], value, "observation_" + key)
    equal(rows, read(study / "observations" / (ident + ".json")), "observation_rows")
    reference = read(ROOT / record["reference"])
    require(reference["id"] == ident, "reference_record_id")
    target, prefix_support, full_support = reference_targets(t, reference["reference"], record["duration"])
    arrays(target, archive(ROOT / record["target"])["target_seconds"], "mixed_targets", 1e-12)
    path = original_intervals(t, a, record["duration"])
    for path_name in (record["joint_prediction"], record["native"]["prediction"]):
        with (ROOT / path_name).open() as stream:
            intervals = [(float(x["start"]), float(x["end"]), x["label"]) for x in csv.DictReader(stream)]
        equal(path, intervals, "original_complete_path")
    old = reference["old_joint_metrics"]
    current = evaluate_intervals(reference["reference"], path, record["duration"], tolerance=.1, stable_margin=.1)
    for key in ("change_pairs", "boundary_pairs", "stable_switch_times", "change_matches", "boundary_matches", "stable_switches", "correct_seconds", "scoreable_seconds"):
        equal(old[key], current[key], "central_old_metric:" + key, 1e-9)
    lab, timing, stable = old_links(t, old["change_pairs"]), old_links(t, old["boundary_pairs"]), old_links(t, old["stable_switch_times"])
    for j, r in enumerate(rows):
        support, ta, tb = float(sum(target[j])), float(target[j, r["a"]]), float(target[j, r["b"]])
        gain = tb - ta
        effect = "unsupported" if support == 0 else "both_wrong" if ta == tb == 0 else (
            "beneficial" if gain > 1e-9 else "harmful" if gain < -1e-9 else "equal_supported")
        r.update(target_support_seconds=support, t_a=ta, t_b=tb,
            t_z=float(target[j, r["z"]]) if r["z"] is not None else None, gain_seconds=gain,
            effect=effect, labelled_match=j in lab, timing_match=j in timing, stable_switch=j in stable,
            old_labelled_identity=lab.get(j), old_timing_identity=timing.get(j),
            edge_group="initial" if j == 0 else "no_switch" if not r["original_label_switch"] else (
                "labelled_match" if j in lab else "timing_only" if j in timing else "stable_interior" if j in stable else "other"))
    equal(rows, read(study / "annotations" / (ident + ".json")), "annotated_rows", 1e-12)
    reproduction = read(folder / "reproduction.json")
    for key, value in dict(id=ident, processing_index=order_index, segment_count=n, model_batch_calls=n,
            actual_resampled_samples=length, padded_samples=padded, forward_batch_size=1, additional_forward_calls=0,
            all_original_outputs_exact=True, original_joint_intervals_exact=True).items():
        equal(reproduction[key], value, "reproduction_" + key)
    costs = reproduction["costs"]
    require(all(np.isfinite(v) and v >= 0 for v in costs.values()), "nonnegative_record_costs")
    for key in ("audio_loading_resampling_seconds", "enframe_seconds", "network_including_spectrogram_seconds", "postprocessing_seconds"):
        equal(costs[key + "_nested"], new_metadata[key], "nested_adapter_phase")
    require(abs(costs["adapter_outer_seconds"] - costs["adapter_hash_native_io_wrapper_residual_seconds"]
                - new_metadata["audio_to_intervals_seconds"]) <= 1e-9, "outer_adapter_cost_decomposition")
    return rows, dict(id=ident, events=len(t), segments=n, full_support_seconds=full_support,
        prefix_support_seconds=prefix_support, event_support_seconds=float(target.sum()),
        zero_cells=int(np.sum(target.sum(1) == 0)), mixed_cells=int(np.sum((target > 0).sum(1) > 1)), costs=costs)


def run(study=STUDY):
    frozen, manifest = read(study / "freeze.json"), read(study / "manifest.json")
    require(frozen["schema"] == "overlap_context_freeze_v1", "freeze_schema")
    track(study / "manifest.json", frozen["manifest_sha256"])
    for category in ("sources", "inputs"):
        for name, expected in frozen[category].items():
            track(ROOT / name, expected)
    for name, expected in frozen["sources"].items():
        track(study / "source_snapshot" / name, expected)
    records = manifest["records"]
    ids = [r["id"] for r in records]
    require(len(ids) == len(set(ids)) == 418, "complete_natural_inventory")
    equal(dict(Counter(r["dataset"] for r in records)), {"klangio": 162, "idmt": 256}, "dataset_inventory")
    equal(dict(Counter(r["population"] for r in records)), manifest["counts"]["populations"], "population_inventory")
    equal(dict(Counter(r["population"] for r in records)), dict(original_development=16,
        original_confirmation_exposed=16, onset_confirmation_exposed=24, confirmation=24,
        idmt_128_exposed=128, klangio_primary=80, klangio_constant_control=2, idmt_ibanez=128), "fixed_population_inventory")
    require(sum(r["zero_reference_support_inherited"] for r in records) == 26, "all_zero_records_preserved")
    require(len({(r["dataset"], r["source_group"]) for r in records}) == 145, "source_group_inventory")
    order = sorted(ids)
    random.Random(20261208).shuffle(order)
    equal(order, manifest["processing_order"], "processing_order")
    replay, observations, annotations = (read(study / name) for name in (
        "replay_complete.json", "observations_complete.json", "annotation_complete.json"))
    require(replay["status"] == "complete" and replay["all_original_outputs_exact"] is True
            and replay["reference_evaluation_performed"] is False, "replay_complete")
    equal(replay["records"], order, "replay_order")
    require(observations["reference_or_target_contents_read"] is False and annotations["new_prediction_paths"] is False
            and annotations["learner_fitted"] is False, "stage_claims")
    for marker in (replay, observations):
        equal(marker["freeze_sha256"], sha(study / "freeze.json"), "stage_freeze_binding")
    equal(replay["manifest_sha256"], sha(study / "manifest.json"), "stage_manifest_binding")
    equal(observations["input_replay_complete_sha256"], sha(study / "replay_complete.json"), "observation_barrier")
    replay_ledger = read(study / "replay_artifacts.json")
    equal(replay["artifacts_sha256"], sha(study / "replay_artifacts.json"), "replay_ledger_binding")
    expected_replay = {rel(study / "replay/context.json")}
    for ident in ids:
        expected_replay.update(rel(study / "replay" / ident / name) for name in ("segment_outputs.npz", "reproduction.json"))
        expected_replay.update(rel(study / "replay" / ident / "adapter" / name) for name in
            ("raw_outputs.npz", "frames.npz", "events.npz", "events.csv", "prediction.csv", "metadata.json"))
    expected_observed = {rel(study / "observations" / (i + ext)) for i in ids for ext in (".npz", ".json")}
    expected_observed.add(rel(study / "observations/cutpoints.json"))
    expected_annotated = {rel(study / "annotations" / (i + ".json")) for i in ids}
    expected_annotated.add(rel(study / "annotations/summaries.json"))
    for directory, ledger, expected in (("replay", replay_ledger, expected_replay),
            ("observations", observations["artifacts"], expected_observed), ("annotations", annotations["artifacts"], expected_annotated)):
        require(set(ledger) == expected == {rel(p) for p in (study / directory).rglob("*") if p.is_file()}, "artifact_coverage")
        for name, value in ledger.items():
            track(ROOT / name, value)
    for name, value in annotations["inputs"].items():
        track(ROOT / name, value)
    require(annotations["inputs"][rel(study / "observations_complete.json")] == sha(study / "observations_complete.json"), "annotation_barrier")
    source_manifest_path = ROOT / "results/whole_change/grouped_identity/manifest.json"
    source_freeze_path = ROOT / "results/whole_change/grouped_identity/freeze.json"
    source_manifest, source_freeze = read(source_manifest_path), read(source_freeze_path)
    old_records = {r["id"]: r for r in source_manifest["records"] if r["role"] == "real_oof"}
    require(set(old_records) == set(ids), "n13_natural_inventory")
    expected_annotation_inputs = {rel(source_manifest_path), rel(source_freeze_path), rel(study / "observations_complete.json")}
    expected_annotation_inputs.update(r[key] for r in records for key in ("target", "reference"))
    require(set(annotations["inputs"]) == expected_annotation_inputs, "annotation_input_coverage")
    all_rows, reports = [], []
    order_map = {ident: i for i, ident in enumerate(order)}
    for record in records:
        previous = old_records[record["id"]]
        for key in ("dataset", "population", "source_group", "duration", "event_count", "evidence", "evidence_sha256", "target", "reference"):
            equal(record[key], previous[key], "original_n13_join:" + key)
        for key in ("target", "reference"):
            require(frozen["inputs"][record[key]] == record[key + "_sha256"] == annotations["inputs"][record[key]]
                    == source_freeze["inputs"][record[key]], "bound_annotation_input")
        rows, report = record_audit(record, study, order_map[record["id"]])
        all_rows.extend(rows)
        reports.append(report)
    # The producer accumulates records in manifest order for annotations.
    cuts = {}
    for dataset in sorted({r["dataset"] for r in all_rows}):
        members = [r for r in all_rows if r["dataset"] == dataset and r["a"] != r["b"]]
        cuts[dataset] = dict(events=len(members), dE=float(np.percentile([r["dE"] for r in members], 50)) if members else None,
                            dP=float(np.percentile([r["dP"] for r in members], 50)) if members else None)
    saved_cuts = read(study / "observations/cutpoints.json")
    equal(cuts, saved_cuts["datasets"], "pre_target_fixed_cutpoints")
    summary = read(study / "annotations/summaries.json")
    equal(saved_cuts, summary["cutpoints"], "summary_cutpoints")
    tables = check_summaries(all_rows, cuts, summary)
    for marker in (observations, annotations):
        require(marker["records"] == 418 and marker["events"] == len(all_rows), "stage_counts")
        require(len(marker["costs"]) == 418 and {r["id"] for r in marker["costs"]} == set(ids), "stage_cost_coverage")
        cost_key = "seconds_including_load_and_write" if marker is observations else "seconds_including_io"
        require(all(r[cost_key] >= 0 and np.isfinite(r[cost_key]) for r in marker["costs"]), "nonnegative_stage_costs")
        require(sum(r[cost_key] for r in marker["costs"]) + marker["pre_validation_seconds_nested"]
                <= marker["wall_seconds"] + 1e-6, "stage_additive_cost_bound")
    context = read(study / "replay/context.json")
    phases = {key: sum(r["costs"][key] for r in reports) for key in reports[0]["costs"]}
    additive = (context["pre_validation_seconds"] + context["load_model_outer_seconds"] + context["warmup_seconds"]
                + phases["adapter_outer_seconds"] + phases["comparison_seconds"] + phases["segment_export_seconds"]
                + replay["post_validation_seconds"] + replay["output_hash_seconds"])
    require(additive <= replay["internal_seconds_before_marker_write"] + 1e-6, "replay_additive_cost_bound")
    costs = dict(stages={s: timer(s) for s in ("prepare", "replay", "observe", "annotate")},
        replay_record_phase_totals=phases, replay_context=context,
        replay_accounted_additive_seconds=additive,
        replay_other_seconds=replay["internal_seconds_before_marker_write"] - additive,
        replay_internal_seconds=replay["internal_seconds_before_marker_write"],
        observe_internal_seconds=observations["wall_seconds"], annotate_internal_seconds=annotations["wall_seconds"],
        failed_attempts=0, cost_scope="Record phases ending nested are subdivisions of adapter_outer; do not sum them again. GNU process walls are complete stage costs. Independent audit time is separate.")
    costs["stage_wall_seconds_sum"] = sum(v["wall_seconds"] for v in costs["stages"].values())
    counts = dict(records=418, source_groups=145, events=len(all_rows), zero_records=sum(r["full_support_seconds"] == 0 for r in reports),
        segments=sum(r["segments"] for r in reports), zero_cells=sum(r["zero_cells"] for r in reports),
        mixed_cells=sum(r["mixed_cells"] for r in reports),
        geometry=dict(Counter(r["geometry_group"] for r in all_rows)), **tables)
    return dict(status="passed", counts=counts, costs=costs, record_checks=reports,
        checks=dict(CHECKS), hashed_paths=len(LEDGER), scope="All frozen files and saved outputs audited; full deframe, fixed event observations, mixed target overlaps, old reference IDs and fixed summaries reconstructed. Central interval matcher reused; no independent waveform loading, frontend extraction or model inference."), LEDGER


def self_test():
    for length in (1, 160000, 160001, 320000, 320001):
        padded, selected, _ = published_layout(length)
        require(len(selected) == (1001 if padded == 160000 else padded // 160), "synthetic_layout_length")
    _, selected, _ = published_layout(320000)
    require(event_geometry(514, 320000, selected)["geometry_group"] == "local_edge", "synthetic_edge")
    require(event_geometry(515, 320000, selected)["geometry_group"] == "core", "synthetic_core")
    require(event_geometry(1000, 320000, selected)["dropped_endpoint_views"] == [0], "synthetic_endpoint")
    target, prefix, full = reference_targets(np.array([.5, 1.5]), [(0., 1., "C:maj"), (1.25, 2., "F:maj")], 2.)
    arrays(target[:, [0, 5]], [[.5, .25], [0., .5]], "synthetic_mixed", dtype=False)
    require(prefix == .5 and full == 1.75, "synthetic_prefix")
    equal(original_intervals([.5, 1., 1.5], [0, 0, 5], 2.), [(0., .5, "N"), (.5, 1.5, "C:maj"), (1.5, 2., "F:maj")], "synthetic_intervals")
    print("Independent audit synthetic self-checks passed; no study data read.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    try:
        result, ledger = run(args.study)
        result["audit_source_sha256"] = sha(__file__)
    except Exception as error:
        result = dict(status="failed", exception=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        raise
    finally:
        result.update(audit_wall_seconds=time.perf_counter() - started,
            audit_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        for name, value in (("run.json", result), ("inputs.json", LEDGER)):
            with (args.output / name).open("x") as stream:
                json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "counts", "hashed_paths", "audit_wall_seconds")}))


if __name__ == "__main__":
    main()
