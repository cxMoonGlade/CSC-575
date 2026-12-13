"""Audit completed continued-source outputs without neural inference or FFTs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec.complement_decode import path_intervals
from chordrec.evaluate import _match_boundaries, prediction_intervals
from chordrec.model import LABELS, chord_templates
from chordrec.run import read_intervals
from chordrec.strum_metrics import evaluate_intervals

METHODS = ("joint_model", "raw_P", "projection_viterbi")
CONDITIONS = ("retain", "at_remove", "early_remove")
CONTRASTS = (("retain", "at_remove"), ("at_remove", "early_remove"))
SCORE_ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


class Inputs:
    def __init__(self):
        self.hashes = {}

    def track(self, path, expected=None):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
        key = relative(path)
        if key not in self.hashes:
            self.hashes[key] = digest(path)
        if expected is not None:
            require(self.hashes[key] == expected, f"Hash differs: {key}")
        return path

    def json(self, path, expected=None):
        return json.loads(self.track(path, expected).read_text())

    def ledger(self, values):
        for path, expected in values.items():
            self.track(path, expected)


def equal(a, b, path="root", atol=1e-10):
    """Compare saved measurements; discrete categories and identities remain exact."""
    if isinstance(a, dict) and isinstance(b, dict):
        require(set(a) == set(b), f"Keys differ at {path}")
        for key in a:
            equal(a[key], b[key], path + "." + str(key), atol)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        require(len(a) == len(b), f"Length differs at {path}")
        for index, (x, y) in enumerate(zip(a, b)):
            equal(x, y, f"{path}[{index}]", atol)
    elif isinstance(a, float) or isinstance(b, float):
        require(isinstance(a, (int, float)) and isinstance(b, (int, float)) and
                np.isfinite([a, b]).all() and abs(a - b) <= atol, f"Number differs at {path}: {a}, {b}")
    else:
        require(a == b, f"Value differs at {path}: {a}, {b}")


def index_rows(rows, fields, expected=None):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in result, f"Duplicate record {key}")
        result[key] = row
    if expected is not None:
        require(set(result) == set(expected), "Record inventory differs")
    return result


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def event_projection(frame_times, chroma, events, duration):
    """Integrate frame midpoint cells by explicit overlaps, without cumulative interpolation."""
    frame_times, chroma, events = map(np.asarray, (frame_times, chroma, events))
    require(frame_times.ndim == events.ndim == 1 and len(frame_times) > 0 and
            chroma.shape == (12, len(frame_times)), "Projection dimensions differ")
    require(all(np.isfinite(x).all() for x in (frame_times, chroma, events)) and
            np.all(np.diff(frame_times) > 0) and np.all(np.diff(events) > 0) and
            np.all(chroma >= 0) and np.all((events >= 0) & (events < duration)), "Invalid projection geometry")
    boundaries = np.r_[0., (frame_times[:-1] + frame_times[1:]) / 2, duration]
    require(np.all(np.diff(boundaries) > 0), "Nonpositive frame cells")
    result = []
    for start, end in zip(events, np.r_[events[1:], duration]):
        weights = np.maximum(0., np.minimum(boundaries[1:], end) - np.maximum(boundaries[:-1], start))
        require(abs(float(weights.sum()) - (end - start)) <= SCORE_ATOL, "Frame support does not cover event cell")
        result.append(chord_templates() @ ((chroma * weights).sum(axis=1) / (end - start)))
    return np.asarray(result, dtype=np.float64).reshape((-1, 24))


def oracle_projection(times, chroma, interval):
    half = 4096 / 22050
    indices = [i for i, center in enumerate(times)
               if center - half >= interval[0] - SCORE_ATOL and center + half <= interval[1] + SCORE_ATOL]
    if not indices:
        return indices, None
    # Preserve the fixed mean of normalized frame vectors, with no new normalization.
    return indices, chord_templates() @ np.mean(chroma[:, indices], axis=1)


def event_matches(times):
    result = []
    for target, detected in _match_boundaries([.5, 2.], list(times), .1):
        indices = np.flatnonzero(times == detected)
        require(len(indices) == 1, "Matched event time is not unique")
        result.append({"target": target, "detected": detected, "index": int(indices[0]), "error_seconds": detected - target})
    return result


def category(e, p, target):
    if e is None or p is None:
        return "missing_event"
    return (("both_wrong", "P_only_correct"), ("E_only_correct", "both_correct"))[e == target][p == target]


def attribution(label, old, new):
    if label is None:
        return "missing"
    if label == new:
        return "old_and_new" if new == old else "new"
    return "old" if label == old else "other"


def ties(values):
    if values is None:
        return None
    return int(np.count_nonzero(values == np.max(values)))


def stage_inventory(inputs, study, stage, run, ids, freeze_sha):
    names = (("raw_outputs.npz", "frames.npz", "events.npz", "events.csv", "prediction.csv", "metadata.json")
             if stage == "external" else ("evidence.npz", *(m + ".csv" for m in METHODS)))
    index_rows(run["rows"], ("id",), [(key,) for key in ids])
    expected = {relative(study / stage / key / name) for key in ids for name in names}
    require(set(run["outputs"]) == expected, f"Incomplete {stage} output ledger")
    actual = {relative(p) for p in (study / stage).rglob("*") if p.is_file() and p != study / stage / "run.json"}
    require(actual == expected, f"Unbound files in {stage}")
    require(run["freeze_sha256"] == freeze_sha, "Stage uses a different freeze")
    expected_inputs = {relative(study / "render_run.json")}
    if stage == "external":
        expected_inputs.update(relative(study / "audio" / (key + ".wav")) for key in ids)
    else:
        expected_inputs.add(relative(study / "external/run.json"))
    require(set(run["inputs"]) == expected_inputs, "Stage input inventory differs")
    inputs.ledger(run["inputs"])
    inputs.ledger(run["outputs"])


def external_arrays(folder, clip, audio_hash, context, frozen):
    meta = json.loads((folder / "metadata.json").read_text())
    for name in ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels", "sample_rate", "fps", "segment_seconds", "device", "cpu_threads"):
        equal(meta[name], context[name], "external." + name)
    require(meta["audio_sha256"] == audio_hash and meta["onset_threshold"] == .3 and
            meta["duration"] == 4.5 and meta["original_sample_rate"] == 44100, "External audio/config mismatch")
    require(meta["checkpoint_sha256"] == frozen["external_inputs"][meta["checkpoint_path"]], "Unbound checkpoint")
    require(meta["adapter_sha256"] == frozen["inputs"]["chordrec/strum_external.py"], "Unbound external adapter")
    require(list(meta["chord_labels"]) == list(LABELS[:24]) and meta["fps"] == 100, "External label or frame ordering changed")
    for path, sha in meta["source_sha256"].items():
        full = str(Path(meta["source_path"]) / path)
        if full in frozen["external_inputs"]:
            require(sha == frozen["external_inputs"][full], "Context differs from inherited source")
    events, frames, raw = (read_npz(folder / name) for name in ("events.npz", "frames.npz", "raw_outputs.npz"))
    for data in (events, frames):
        t, s = data["times"], data["chord_scores"]
        require(t.ndim == 1 and s.shape == (len(t), 24) and np.isfinite(t).all() and np.isfinite(s).all() and
                np.all(np.diff(t) > 0) and np.all((t >= 0) & (t < 4.5)), "Invalid external arrays")
        require(list(data["chord_labels"]) == list(LABELS[:24]), "Array label order differs")
    require(len(frames["times"]) == 450 and np.array_equal(frames["times"], np.arange(450) / 100), "Frame geometry differs")
    require(float(frames["duration"]) == 4.5 and float(frames["fps"]) == 100, "Frame metadata differs")
    require(np.isfinite(raw["chords_output"]).all() and raw["chords_output"].shape == (meta["raw_frames"], 24), "Invalid raw scores")
    require(np.array_equal(frames["chord_scores"], raw["chords_output"][:450]), "Frame scores do not come from raw outputs")
    require(frames["strum_scores"].shape == (450, 3) and np.isfinite(frames["strum_scores"]).all() and
            np.array_equal(frames["strum_scores"], raw["reg_strums_output"][:450]), "Strum frames differ from raw outputs")
    indices = np.rint(events["times"] * 100).astype(int)
    require(np.array_equal(indices, events["indices"]) and np.all(indices < len(raw["chords_output"])) and
            np.array_equal(events["chord_scores"], raw["chords_output"][indices]), "Event scores differ from raw frames")
    require(list(events["labels"]) == [LABELS[i] for i in events["chord_scores"].argmax(axis=1)], "Event labels differ from score argmax")
    require(meta["events"] == len(indices) and meta["retained_frames"] == 450, "External count mismatch")
    raw_times = raw["event_times"]
    require(raw_times.ndim == 1 and np.isfinite(raw_times).all() and
            len(raw["event_actions"]) == len(raw["event_labels"]) == len(raw_times), "Invalid raw detected events")
    selected = sorted((i for i, t in enumerate(raw_times) if 0 <= t < 4.5), key=lambda i: (raw_times[i], i))
    require(np.array_equal(events["times"], raw_times[selected]) and
            np.array_equal(events["actions"], raw["event_actions"][selected]) and
            np.array_equal(events["labels"], raw["event_labels"][selected]) and
            meta["excluded_padded_events"] == len(raw_times) - len(selected), "Native events differ from retained official detections")
    with (folder / "events.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(indices), "External CSV count differs")
    for i, row in enumerate(rows):
        require(float(row["time"]) == events["times"][i] and int(row["index"]) == indices[i] and
                row["action"] == str(events["actions"][i]) and row["label"] == str(events["labels"][i]), "External CSV differs from arrays")
    return events, frames, meta


def independently_summarize(rows, diagnostics):
    groups = defaultdict(list)
    for row in rows:
        for scope, fields in (("overall", ()), ("relation", ("relation",)), ("instrument", ("instrument",)),
                              ("fingering", ("fingering",)), ("relation_instrument", ("relation", "instrument")),
                              ("relation_fingering", ("relation", "fingering"))):
            groups[(scope, row["condition"], row["method"], tuple((k, row[k]) for k in fields))].append(row)
    summaries = []
    keys = ("scoreable_seconds", "correct_seconds", "stable_switches", "change_matches", "change_reference_count",
            "boundary_matches", "post_scoreable_seconds", "post_correct_seconds", "post_stable_switches")
    for (scope, condition, method, fields), group in sorted(groups.items()):
        sums = {key: sum(row[key] for row in group) for key in keys}
        summaries.append({"scope": scope, "condition": condition, "method": method, **dict(fields), "clips": len(group), **sums,
                          "duration_accuracy": sums["correct_seconds"] / sums["scoreable_seconds"],
                          "post_duration_accuracy": sums["post_correct_seconds"] / sums["post_scoreable_seconds"]})
    groups = defaultdict(list)
    for row in diagnostics:
        for relation in ("all", row["relation"]):
            groups[relation, row["condition"]].append(row)
    diagnostic_summaries = []
    for (relation, condition), group in sorted(groups.items()):
        diagnostic_summaries.append({"relation": relation, "condition": condition, "clips": len(group),
            "native_correctness": dict(Counter(r["native_correctness"] for r in group)),
            "oracle_correctness": dict(Counter(r["oracle_correctness"] for r in group)),
            "matched_attacks": sum(len(r["attack_matches"]) for r in group),
            "detected_events": sum(r["detected_events"] for r in group),
            "unmatched_detected_events": sum(r["detected_events"] - len(r["attack_matches"]) for r in group),
            "zero_common_projection_frames": sum(r["oracle_P"] is None for r in group)})
    return {"rows": summaries, "diagnostics": diagnostic_summaries,
            "aggregation": "Descriptive paired constructs and source families; no independent-clip inference."}


def independently_pair(rows, diagnostics):
    metric_index = index_rows(rows, ("pair_id", "method", "condition"))
    diagnostic_index = index_rows(diagnostics, ("pair_id", "condition"))
    paired_metrics, paired_diagnostics = [], []
    pairs = sorted({r["pair_id"] for r in diagnostics})
    for pair in pairs:
        for left, right in CONTRASTS:
            a, b = diagnostic_index[pair, left], diagnostic_index[pair, right]
            output = {k: a[k] for k in ("pair_id", "relation", "instrument", "fingering")}
            output.update(left=left, right=right,
                          native_transition=[a["native_correctness"], b["native_correctness"]],
                          oracle_transition=[a["oracle_correctness"], b["oracle_correctness"]])
            for key in ("native_E", "native_P", "oracle_E", "oracle_P", "new_event_time", "tuning"):
                output[key] = [a[key], b[key]]
            for name in ("E", "P"):
                aa, bb = a[f"oracle_{name}_scores"], b[f"oracle_{name}_scores"]
                output[f"oracle_{name}_max_abs_difference"] = None if aa is None or bb is None else float(np.max(np.abs(np.array(aa) - np.array(bb))))
            paired_diagnostics.append(output)
        for method in sorted(METHODS):
            for left, right in CONTRASTS:
                a, b = metric_index[pair, method, left], metric_index[pair, method, right]
                out = {k: a[k] for k in ("pair_id", "method", "relation", "instrument", "fingering")}
                out.update(left=left, right=right, delta_direction="right minus left")
                for key in ("correct_seconds", "duration_accuracy", "stable_switches", "change_matches", "boundary_matches", "post_correct_seconds", "post_duration_accuracy", "post_stable_switches"):
                    out["delta_" + key] = b[key] - a[key]
                for prefix in ("change", "boundary"):
                    aa, bb = [{(p["reference_time"], p["before"], p["after"]) for p in r[prefix + "_pairs"]} for r in (a, b)]
                    out[prefix + "_old_lost"] = [list(x) for x in sorted(aa - bb)]
                    out[prefix + "_new_gained"] = [list(x) for x in sorted(bb - aa)]
                paired_metrics.append(out)
    return paired_metrics, paired_diagnostics


def parse_time(text):
    patterns = {"user_seconds": r"User time \(seconds\):\s*(\S+)",
                "system_seconds": r"System time \(seconds\):\s*(\S+)",
                "maximum_rss_kb": r"Maximum resident set size \(kbytes\):\s*(\S+)",
                "exit_status": r"Exit status:\s*(\S+)",
                "wall_seconds": r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)"}
    result = {}
    for key, pattern in patterns.items():
        values = re.findall(r"^\s*" + pattern + r"\s*$", text, re.MULTILINE)
        require(len(values) == 1, "Expected one complete GNU time report")
        if key == "wall_seconds":
            parts = [float(value) for value in values[0].split(":")]
            require(len(parts) in (2, 3) and all(np.isfinite(parts)) and all(v >= 0 for v in parts) and all(v < 60 for v in parts[1:]), "Invalid elapsed time")
            result[key] = sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
        else:
            result[key] = float(values[0])
    require(all(np.isfinite(list(result.values()))) and all(v >= 0 for v in result.values()), "Invalid process cost")
    return result


def cost_report(inputs, study, render_run, external_run, prediction_run, evaluation_run, process_paths):
    defaults = {stage: study / f"{stage}_time.txt" for stage in ("prepare", "render", "infer", "observe", "evaluate")}
    defaults["prepare_failed"] = study / "prepare_wrong_environment_time.txt"
    defaults.update(process_paths)
    require(len({p.resolve() for p in defaults.values()}) == len(defaults), "One time file represents multiple stages")
    reports, missing = {}, []
    for stage, path in defaults.items():
        if not path.is_file():
            missing.append(stage)
            continue
        parsed = parse_time(inputs.track(path).read_text())
        require(parsed["exit_status"] == (1 if stage == "prepare_failed" else 0), "Unexpected stage exit status")
        reports[stage] = {"path": relative(path), "sha256": inputs.hashes[relative(path)], **parsed}
    extra_time_files = sorted(relative(p) for p in study.glob("*_time.txt") if p.resolve() not in {p.resolve() for p in defaults.values()})
    for path in extra_time_files:
        inputs.track(path)
    startup = inputs.json(study / "startup_attempt.json")
    if "prepare_failed" in reports:
        equal(startup["wall_seconds"], reports["prepare_failed"]["wall_seconds"])
        equal(startup["exit_status"], reports["prepare_failed"]["exit_status"])
    phase_sums = {
        "render_source_load_seconds": render_run["source_load_seconds"],
        "rendering_seconds": sum(r["rendering_seconds"] for r in render_run["rows"]),
        "wav_write_including_roundtrip_seconds": sum(r["write_seconds"] for r in render_run["rows"]),
        "per_clip_read_and_verification_seconds": sum(r["verification_seconds"] for r in render_run["rows"]),
        "model_loading_seconds": external_run["context"]["model_loading_seconds"],
        "warmup_seconds": external_run["context"]["warmup_seconds"],
        "projection_extraction_including_io_resampling_seconds": sum(r["feature_extraction_including_io_resampling_seconds"] for r in prediction_run["rows"]),
        "native_cell_aggregation_seconds": sum(r["cell_aggregation_seconds"] for r in prediction_run["rows"]),
        "decoder_seconds": {m: sum(r["decoder_seconds"][m] for r in prediction_run["rows"]) for m in METHODS}}
    for key in ("audio_loading_resampling_seconds", "enframe_seconds", "network_including_spectrogram_seconds", "postprocessing_seconds", "audio_to_intervals_seconds"):
        phase_sums[key] = sum(r[key] for r in external_run["rows"])
    return {"scope": "This continued-source construction workflow, including its recorded failed startup; not historical research cost",
            "process_reports": reports, "missing_process_stages": missing, "additional_unassigned_time_files": extra_time_files,
            "recorded_core_stage_process_coverage_complete": not missing and not extra_time_files,
            "reported_process_wall_sum_seconds": sum(r["wall_seconds"] for r in reports.values()),
            "internal_stage_wall_seconds": {"render": render_run["wall_seconds"], "infer": external_run["wall_seconds_including_output_io"],
                                            "observe": prediction_run["wall_seconds"], "evaluate": evaluation_run["wall_seconds"]},
            "nested_phase_sums": phase_sums,
            "accounting": "Internal phases are nested in process wall and must not be added to it. audio_to_intervals includes the four neural subphases. WAV write includes roundtrip I/O; other hashing, pair validation and imports remain in stage/process wall. Core stages mean prepare/render/infer/observe/evaluate plus the failed startup. Independent audit outer time is recorded separately after this command exits; unrecorded preparation/freezing effort is not claimed complete.",
            "historical_research_cost_complete": False}


def audit(study, process_paths=None):
    started = time.perf_counter()
    require((study / "evaluation/run.json").is_file(), "Full evaluation completion marker required")
    inputs = Inputs()
    inputs.track(__file__)
    for path in (HERE / "continued_source_render.py", HERE / "continued_source_study.py",
                 ROOT / "chordrec/complement_decode.py", ROOT / "chordrec/evaluate.py", ROOT / "chordrec/model.py",
                 ROOT / "chordrec/run.py", ROOT / "chordrec/strum_metrics.py"):
        inputs.track(path)
    frozen = inputs.json(study / "freeze.json")
    freeze_sha = inputs.hashes[relative(study / "freeze.json")]
    inputs.ledger(frozen["inputs"])
    inputs.ledger(frozen["external_inputs"])
    for path, sha in frozen["inputs"].items():
        if Path(path).suffix in (".py", ".md"):
            inputs.track(study / "source_snapshot" / path, sha)
    design = inputs.json(study / "design.json")
    inputs.ledger(design["input_sha256"])
    equal(design["counts"], {"sources": 88, "pairs": 256, "clips": 768, "conditions": 3})
    sources = {r["source_id"]: r for r in design["source_records"]}
    require(len(sources) == len(design["source_records"]) == 88, "Source inventory differs")
    clips = {c["id"]: c for c in design["clips"]}
    require(len(clips) == len(design["clips"]) == 768, "Clip inventory differs")
    ids = design["processing_order"]
    order = sorted(clips)
    random.Random(20261208).shuffle(order)
    require(ids == order and design["processing_seed"] == 20261208 and design["methods"] == list(METHODS), "Fixed processing order or methods changed")
    expected_pairs = []
    for a in sources.values():
        for b in sources.values():
            same = all(a[k] == b[k] for k in ("instrument", "fingering"))
            relation = ("repeat" if a["source_id"] == b["source_id"] else
                        "quality_change" if same and a["shift"] == b["shift"] and a["quality"] != b["quality"] else
                        "root_plus5" if same and a["quality"] == b["quality"] and (b["root_pitch_class"] - a["root_pitch_class"]) % 12 == 5 else None)
            if relation:
                expected_pairs.append((relation, a["source_id"], b["source_id"]))
    require(Counter(p[0] for p in expected_pairs) == {"repeat": 88, "quality_change": 88, "root_plus5": 80}, "Metadata pair counts differ")
    pair_index = index_rows(design["pairs"], ("relation", "old_source", "new_source"), expected_pairs)
    require(Counter(c["condition"] for c in clips.values()) == dict.fromkeys(CONDITIONS, 256), "Condition coverage differs")
    for c in clips.values():
        pair = pair_index[c["relation"], c["old_source"], c["new_source"]]
        require(c["pair_id"] == pair["id"], "Clip and pair identities differ")
    pair_clips = defaultdict(list)
    for c in clips.values():
        pair_clips[c["pair_id"]].append(c)
    render_run = inputs.json(study / "render_run.json")
    require(render_run["freeze_sha256"] == freeze_sha, "Rendering uses different freeze")
    rendered = index_rows(render_run["rows"], ("id",), [(key,) for key in ids])
    require({p.name for p in (study / "audio").iterdir()} == {key + ".wav" for key in ids}, "Audio inventory differs")
    for key in ids:
        row = rendered[key,]
        require(row["audio"] == relative(study / "audio" / (key + ".wav")) == clips[key]["planned_audio"], "Audio path differs from design")
        inputs.track(row["audio"], row["audio_sha256"])
    # Reusing this renderer is an exact construction recheck, not a second independent renderer.
    sys.path.insert(0, str(HERE))
    import continued_source_render as renderer
    arrays = renderer.load_sources(design)
    pair_checks = []
    for pair, group in sorted(pair_clips.items()):
        waves = {}
        for c in group:
            path = inputs.track(c["planned_audio"])
            values, sr = sf.read(path, dtype="float32")
            info = sf.info(path)
            require((sr, info.channels, info.frames, info.subtype) == (44100, 1, 198450, "FLOAT"), "Rendered WAV format differs")
            waves[c["id"]] = values
        checked = renderer.verify_condition_group(group, waves, arrays)
        pair_checks.append(checked)
        for row in checked["clips"]:
            equal(row, rendered[row["id"],]["verification"])
    original_pair_checks = index_rows(render_run["paired_checks"], ("pair_id",), [(p,) for p in pair_clips])
    for row in pair_checks:
        # Rendering order differs from lexical construction order; compare clip checks by ID.
        old = original_pair_checks[row["pair_id"],]
        for key in ("new_component_exact", "removal_conditions_post2_exact"):
            require(old[key] is True and row[key] is True, "Pair waveform invariant failed")
        equal(index_rows(old["clips"], ("id",)), index_rows(row["clips"], ("id",)))
    external_run = inputs.json(study / "external/run.json")
    for path, sha in external_run["context"]["source_sha256"].items():
        inputs.track(Path(external_run["context"]["source_path"]) / path, sha)
    prediction_run = inputs.json(study / "predictions/run.json")
    for stage, run in (("external", external_run), ("predictions", prediction_run)):
        stage_inventory(inputs, study, stage, run, ids, freeze_sha)
    require(prediction_run["reference_metrics_computed"] is False, "Observation stage declares prior scoring")
    evaluation_run = inputs.json(study / "evaluation/run.json")
    expected_evaluation = {relative(study / "evaluation" / name) for name in
                           ("per_clip.json", "diagnostics.json", "paired_diagnostics.json", "paired_metrics.json", "summaries.json")}
    require(set(evaluation_run["outputs"]) == expected_evaluation, "Evaluation artifact inventory differs")
    require({relative(p) for p in (study / "evaluation").iterdir() if p.is_file() and p.name != "run.json"} == expected_evaluation, "Unbound evaluation output")
    require(set(evaluation_run["inputs"]) == {relative(study / p) for p in ("predictions/run.json", "external/run.json", "freeze.json")}, "Evaluation input ledger differs")
    inputs.ledger(evaluation_run["inputs"])
    inputs.ledger(evaluation_run["outputs"])
    require(evaluation_run["clips"] == 768 and evaluation_run["metric_rows"] == 2304 and
            not evaluation_run["model_selected"] and not evaluation_run["candidate_fitted"] and evaluation_run["oracle_scores_are_diagnostics_only"], "Completion scope differs")
    rows, diagnostics, details = [], [], []
    for number, key in enumerate(ids):
        clip = clips[key]
        events, frames, meta = external_arrays(study / "external" / key, clip, rendered[key,]["audio_sha256"], external_run["context"], frozen)
        saved = read_npz(study / "predictions" / key / "evidence.npz")
        require(set(saved) == {"times", "neural", "projection", "projection_times", "chroma", "rms", "tuning", "duration", *("path_" + m for m in METHODS)}, "Evidence archive schema differs")
        require(all(np.isfinite(v).all() for v in saved.values()) and float(saved["duration"]) == 4.5, "Nonfinite or wrong-duration evidence")
        require(np.array_equal(saved["times"], events["times"]) and np.array_equal(saved["neural"], events["chord_scores"]), "Native evidence does not equal official events")
        calculated = event_projection(saved["projection_times"], saved["chroma"], saved["times"], 4.5)
        require(saved["projection"].shape == calculated.shape and np.allclose(calculated, saved["projection"], rtol=0, atol=SCORE_ATOL), "Native P differs from explicit frame overlaps")
        require(saved["rms"].shape == saved["projection_times"].shape and np.all(saved["rms"] >= 0), "Invalid saved RMS")
        for name, score in (("joint_model", saved["neural"]), ("raw_P", saved["projection"])):
            require(np.array_equal(saved["path_" + name], score.argmax(axis=1)), "Event argmax path differs")
        require(np.array_equal(saved["path_raw_P"], calculated.argmax(axis=1)), "Independent P argmax differs; no tolerance-based label repair")
        identity = {k: clip[k] for k in ("id", "pair_id", "condition", "relation", "old_source", "new_source")}
        old, new = sources[clip["old_source"]], sources[clip["new_source"]]
        identity.update(instrument=old["instrument"], fingering=old["fingering"])
        new_end = clip["components"]["new"]["natural_end_sample"] / 44100
        reference = [[0., .5, "N"], [.5, 2., old["label"]], [2., new_end, new["label"]], [new_end, 4.5, "N"]]
        equal(reference, design["source_intent_references"][key])
        for method in METHODS:
            path = saved["path_" + method]
            n = len(saved["projection_times"]) if method == "projection_viterbi" else len(saved["times"])
            require(path.shape == (n,) and path.dtype.kind in "iu" and np.all(path >= 0) and np.all(path < (25 if method == "projection_viterbi" else 24)), "Malformed saved path")
            expected = (prediction_intervals(saved["projection_times"], path, 4.5, LABELS) if method == "projection_viterbi"
                        else path_intervals(saved["times"], path, 4.5))
            prediction = read_intervals(study / "predictions" / key / (method + ".csv"))
            equal(prediction, expected, atol=1e-9)
            if method == "joint_model":
                equal(prediction, read_intervals(study / "external" / key / "prediction.csv"), atol=1e-9)
            metrics = evaluate_intervals(reference, prediction, 4.5, tolerance=.1, stable_margin=.1)
            post = evaluate_intervals([[2., new_end, new["label"]]], prediction, 4.5)
            rows.append({**identity, "method": method, **metrics, "post_scoreable_seconds": post["scoreable_seconds"],
                         "post_correct_seconds": post["correct_seconds"], "post_stable_switches": post["stable_switches"],
                         "post_duration_accuracy": post["duration_accuracy"]})
        matches = event_matches(saved["times"])
        hit = next((r for r in matches if r["target"] == 2.), None)
        native_e, native_p = ((LABELS[int(saved["path_" + method][hit["index"]])] if hit else None)
                              for method in ("joint_model", "raw_P"))
        selected, p = oracle_projection(saved["projection_times"], saved["chroma"], clip["oracle_common_interval_seconds"])
        require(frames["times"][200] == 2., "Fixed oracle frame absent")
        e = frames["chord_scores"][200]
        e_label, p_label = LABELS[int(e.argmax())], LABELS[int(p.argmax())] if p is not None else None
        row = {**identity, "old_label": old["label"], "new_label": new["label"], "detected_events": len(events["times"]),
               "attack_matches": matches, "new_event_time": hit["detected"] if hit else None, "native_E": native_e, "native_P": native_p,
               "native_correctness": category(native_e, native_p, new["label"]), "oracle_E": e_label, "oracle_P": p_label,
               "oracle_correctness": category(e_label, p_label, new["label"]) if p is not None else "missing_common_projection_support",
               "oracle_E_scores": e.tolist(), "oracle_P_scores": p.tolist() if p is not None else None,
               "oracle_P_frame_indices": selected, "oracle_support_seconds": clip["oracle_common_interval_seconds"], "tuning": float(saved["tuning"])}
        for name in ("native_E", "native_P", "oracle_E", "oracle_P"):
            row[name + "_attribution"] = attribution(row[name], old["label"], new["label"])
        diagnostics.append(row)
        details.append({"id": key, "events": len(events["times"]), "projection_frames": len(saved["projection_times"]),
                        "native_P_max_abs_delta": float(np.max(np.abs(calculated - saved["projection"]))) if len(calculated) else 0.,
                        "event_E_exact_top_ties": sum(ties(s) > 1 for s in saved["neural"]),
                        "event_P_exact_top_ties": sum(ties(s) > 1 for s in saved["projection"]),
                        "oracle_E_top_set_size": ties(e), "oracle_P_top_set_size": ties(p),
                        "zero_events": len(events["times"]) == 0, "missing_new_event": hit is None,
                        "common_projection_frames": len(selected), "prefix_is_unlabelled_but_not_silent": True})
        if (number + 1) % 128 == 0:
            print(json.dumps({"audited_clips": number + 1, "total": len(ids)}), flush=True)
    equal(rows, inputs.json(study / "evaluation/per_clip.json"))
    equal(diagnostics, inputs.json(study / "evaluation/diagnostics.json"), atol=SCORE_ATOL)
    summaries = independently_summarize(rows, diagnostics)
    equal(summaries, inputs.json(study / "evaluation/summaries.json"))
    paired_metrics, paired_diagnostics = independently_pair(rows, diagnostics)
    equal(paired_metrics, inputs.json(study / "evaluation/paired_metrics.json"))
    equal(paired_diagnostics, inputs.json(study / "evaluation/paired_diagnostics.json"), atol=SCORE_ATOL)
    for pair in pair_clips:
        indices = [r["oracle_P_frame_indices"] for r in diagnostics if r["pair_id"] == pair]
        require(indices[0] == indices[1] == indices[2], "Common-window frame support differs across conditions")
    costs = cost_report(inputs, study, render_run, external_run, prediction_run, evaluation_run, process_paths or {})
    return {"input_hashes": inputs.hashes, "summaries": summaries, "per_clip_checks": details,
            "paired_metrics": paired_metrics, "paired_diagnostics": paired_diagnostics, "costs": costs,
            "run": {"status": "passed", "clips": 768, "pairs": 256, "metric_rows": 2304,
                    "paired_metric_rows": len(paired_metrics), "paired_diagnostic_rows": len(paired_diagnostics),
                    "verified_hashes": len(inputs.hashes), "audit_wall_seconds_before_write": time.perf_counter() - started,
                    "zero_event_clips": sum(r["zero_events"] for r in details), "missing_new_event_clips": sum(r["missing_new_event"] for r in details),
                    "zero_common_support_clips": sum(r["common_projection_frames"] == 0 for r in details),
                    "score_reconstruction_atol": SCORE_ATOL, "score_reconstruction_rtol": 0,
                    "all_discrete_paths_and_argmax_checked_exact": True, "neural_or_fft_rerun": False,
                    "projection_viterbi_scope": "Saved integer path, score source, interval conversion and metrics checked; decoder optimization not rerun",
                    "construction_scope": "Frozen renderer's independent reconstruction rechecked; not a new independent rendering implementation",
                    "scope": "Descriptive fixed interventions on exposed sources, not a new recognizer or fresh confirmation",
                    "limitations": ["Oracle P does not define a source-only physical chord truth in an overlapping mixture.",
                                    "XML first-note timing does not mark onset of the non-silent source prefix.",
                                    "at_remove and early_remove have identical post-2s native samples but can retain preprocessing/context differences.",
                                    "This study does not train or evaluate the n14 disagreement-choice learner."]}}


def self_test():
    # Only synthetic arrays; no real manifest, waveform or prediction is opened.
    from chordrec.complement_decode import projection_cells
    times = np.array([.1, .7, 1.4, 2.1])
    chroma = np.arange(48, dtype=float).reshape(12, 4) / 48
    events = np.array([.2, 1., 1.9])
    expected = projection_cells({"times": times, "chroma": chroma, "duration": 2.5}, events)
    np.testing.assert_allclose(event_projection(times, chroma, events, 2.5), expected, rtol=0, atol=SCORE_ATOL)
    require(event_projection(times, chroma, np.array([]), 2.5).shape == (0, 24), "Empty event support lost")
    ids, value = oracle_projection(np.array([.5]), np.zeros((12, 1)), [0., 1.])
    require(ids == [0] and ties(value) == 24, "Finite zero evidence is not a missing observation")
    require(oracle_projection(np.array([.5]), np.zeros((12, 1)), [.4, .6]) == ([], None), "Crossing windows must be excluded")
    require(event_matches(np.array([])) == [], "Missing events were filled")
    require(category("C:maj", "C:maj", "F:maj") == "both_wrong" and category(None, "F:maj", "F:maj") == "missing_event", "Wrong classification")
    require(attribution("C:maj", "C:maj", "C:maj") == "old_and_new", "Repeat attribution lost")
    try:
        index_rows([{"id": "same"}, {"id": "same"}], ("id",))
    except AssertionError:
        pass
    else:
        raise AssertionError("Duplicate completion records accepted")
    report = "User time (seconds): 1.0\nSystem time (seconds): 0.2\nMaximum resident set size (kbytes): 1024\nExit status: 0\nElapsed (wall clock) time (h:mm:ss or m:ss): 0:02.50\n"
    require(parse_time(report)["wall_seconds"] == 2.5, "GNU time parsing failed")
    for broken in (report + report, report.replace("System time (seconds): 0.2\n", "")):
        try:
            parse_time(broken)
        except AssertionError:
            pass
        else:
            raise AssertionError("Incomplete or repeated process report accepted")
    # Cross-check only synthetic metrics against the frozen reporting routines.
    import importlib.util
    spec = importlib.util.spec_from_file_location("continued_source_audit_synthetic_study", HERE / "continued_source_study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    rows, diagnostics = [], []
    reference = [[.5, 2., "C:maj"], [2., 4.3, "F:maj"]]
    for i, condition in enumerate(CONDITIONS):
        identity = {"id": condition, "pair_id": "synthetic_pair", "relation": "root_plus5", "condition": condition,
                    "instrument": "synthetic", "fingering": "E1", "old_source": "old", "new_source": "new"}
        pred = [[0., .5, "N"], [.5, 2. + i * .03, "C:maj"], [2. + i * .03, 4.5, "F:maj"]]
        metrics = evaluate_intervals(reference, pred, 4.5)
        post = evaluate_intervals([[2., 4.3, "F:maj"]], pred, 4.5)
        for method in METHODS:
            rows.append({**identity, "method": method, **metrics,
                         "post_scoreable_seconds": post["scoreable_seconds"], "post_correct_seconds": post["correct_seconds"],
                         "post_stable_switches": post["stable_switches"], "post_duration_accuracy": post["duration_accuracy"]})
        diagnostics.append({**identity, "native_correctness": "both_correct", "oracle_correctness": "both_correct",
                            "detected_events": 2, "attack_matches": event_matches(np.array([.5, 2. + i * .03])),
                            "native_E": "F:maj", "native_P": "F:maj", "oracle_E": "F:maj", "oracle_P": "F:maj",
                            "new_event_time": 2. + i * .03, "tuning": .1 * i,
                            "oracle_E_scores": [float(i)] * 24, "oracle_P_scores": [float(2 * i)] * 24})
    equal(independently_summarize(rows, diagnostics), study.summarize(rows, diagnostics))
    pm, pd = independently_pair(rows, diagnostics)
    equal(pm, study.paired_metrics(rows))
    equal(pd, study.paired_diagnostics(diagnostics))
    equal(index_rows(rows, ("id", "method")), index_rows(rows, ("id", "method")))
    return {"synthetic_checks": "passed", "real_data_read": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/whole_change/continued_source")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--process-time", action="append", default=[], metavar="STAGE=PATH")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    if args.output is None or args.output.exists():
        parser.error("Require a new --output directory")
    paths = {}
    for value in args.process_time:
        stage, separator, path = value.partition("=")
        if not separator or stage in paths:
            parser.error("Pass each STAGE=PATH only once")
        paths[stage] = Path(path).resolve()
    result = audit(args.study.resolve(), paths)
    args.output.mkdir(parents=True)
    run = result.pop("run")
    for name, value in result.items():
        (args.output / (name + ".json")).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    run["artifacts"] = {relative(p): digest(p) for p in sorted(args.output.iterdir())}
    (args.output / "run.json").write_text(json.dumps(run, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(run))


if __name__ == "__main__":
    main()
