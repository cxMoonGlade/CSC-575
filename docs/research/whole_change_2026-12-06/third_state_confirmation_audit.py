"""Read-only audit of completed prospective predictions and full-audio timing."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from anchored_result_audit import Inputs, digest, equal, pooled, triples
from third_state_result_audit import check_actions, check_isolated, comparison
from chordrec.complement_decode import path_intervals, projection_cells
from chordrec.evaluate import prediction_intervals
from chordrec.model import LABELS
from chordrec.strum_metrics import _chord_reference, evaluate_intervals

METHODS = ("joint_model", "projection_viterbi8", "relative", "anchored_excursion", "full_state_relabel", "third_state_veto")
NEW = METHODS[-2:]
TIMED = ("joint_model", "full_state_relabel")
COUNTS = {"klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 128}
PRIMARY = ("klangio_primary", "idmt_ibanez")
IDENTITY = ("id", "recording", "channel", "cohort", "dataset", "piece_id", "tempo", "group_id", "genre")
EXTERNAL_FILES = ("raw_outputs.npz", "frames.npz", "events.npz", "events.csv", "prediction.csv", "metadata.json")
CONTEXT = ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels", "sample_rate", "fps", "segment_seconds", "device", "cpu_threads")
ERROR_FIELDS = ("other_root_seconds", "same_root_wrong_quality_seconds", "chord_to_n_seconds", "missing_or_unsupported_seconds")


def coverage(records):
    if len(records) != 210 or Counter(r["cohort"] for r in records) != Counter(COUNTS):
        raise AssertionError("The three fixed cohorts are incomplete")
    if len({r["id"] for r in records}) != 210 or len({r["audio"] for r in records}) != 210:
        raise AssertionError("Repeated recording identity or audio path")
    if [r["processing_index"] for r in records] != list(range(210)):
        raise AssertionError("Processing order changed")
    groups = defaultdict(list)
    for row in records:
        groups[row["cohort"], row["group_id"]].append(row)
    for cohort, expected in (("klangio_primary", 40), ("klangio_constant_control", 1), ("idmt_ibanez", 64)):
        pairs = [pair for (name, _), pair in groups.items() if name == cohort]
        if len(pairs) != expected or any(len(pair) != 2 for pair in pairs):
            raise AssertionError("Incomplete paired-source groups")
        for pair in pairs:
            if cohort == "idmt_ibanez":
                if sorted(r["tempo"] for r in pair) != ["fast", "slow"] or any(r["dataset"] != "idmt" or r["channel"] != "ibanez" or r["piece_id"] != r["group_id"] for r in pair):
                    raise AssertionError("IDMT source dependence changed")
            elif sorted(r["channel"] for r in pair) != ["line", "phone"] or any(r["dataset"] != "klangio" or r["recording"] != r["group_id"] for r in pair):
                raise AssertionError("Klangio source dependence changed")
    control = [r for r in records if r["cohort"] == "klangio_constant_control"]
    if {r["recording"] for r in control} != {"recording_4011"}:
        raise AssertionError("The fixed negative-control identity changed")
    if {r["recording"] for r in control} & {r["recording"] for r in records if r["cohort"] == "klangio_primary"}:
        raise AssertionError("The negative control entered the primary cohort")


def artifact_inventory(inputs, folder, expected_digest=None):
    manifest = folder / "artifacts.json"
    inputs.track(manifest, expected_digest)
    hashes = inputs.document(manifest)
    inputs.manifest(hashes)
    actual = {str(p.relative_to(ROOT)) for p in folder.rglob("*") if p.is_file() and p.name not in ("artifacts.json", "run.json")}
    if actual != set(hashes):
        raise AssertionError(f"Incomplete output artifact inventory: {folder}")
    return hashes


def source_bytes(path, specification):
    data = Path(path).read_bytes()
    if specification["kind"] == "git_blob":
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if len(data) != specification["bytes"] or blob != specification["git_blob"]:
            raise AssertionError("Audio differs from the pinned Git blob")
    elif specification["kind"] == "zip_member":
        if len(data) != specification["size"] or f"{zlib.crc32(data):08x}" != specification["crc32"]:
            raise AssertionError("Audio differs from the pinned ZIP member size/CRC")
    else:
        raise AssertionError("Unknown source-byte verification")


def reference_for(record):
    if record["dataset"] == "klangio":
        from chordrec.strum_data import read_strums, reference_intervals
        return reference_intervals(read_strums(ROOT / record["annotation"]), duration=record["duration_seconds"], max_gap=2.0)
    from chordrec.idmt import load_chords
    return load_chords(ROOT / record["annotation"])[0]


def pool(rows):
    result = pooled(rows)
    result.update({key: sum(row[key] for row in rows) for key in ERROR_FIELDS})
    return result


def summarize(rows, cohort, scope, group, method):
    values, old = pool(rows), pool([r["original"] for r in rows])
    labelled = sum(len(r["labelled_trace"]["lost"]) for r in rows)
    timing = sum(len(r["timing_trace"]["lost"]) for r in rows)
    supported = values["scoreable_seconds"] > 0
    lower = values["stable_switches"] < old["stable_switches"]
    duration = values["correct_seconds"] >= old["correct_seconds"] - 1e-9
    recall = values["change_matches"] >= old["change_matches"]
    return {"cohort": cohort, "scope": scope, "group": group, "method": method,
            "primary_cohort": cohort in PRIMARY, "source_groups": len({r["group_id"] for r in rows}),
            "zero_support_files": sum(r["scoreable_seconds"] == 0 for r in rows), **values, "original": old,
            "correct_seconds_delta": values["correct_seconds"] - old["correct_seconds"],
            "stable_switches_delta": values["stable_switches"] - old["stable_switches"],
            "labelled_matches_delta": values["change_matches"] - old["change_matches"],
            "timing_matches_delta": values["boundary_matches"] - old["boundary_matches"],
            "lost_labelled_identities": labelled, "lost_timing_identities": timing,
            "new_labelled_identities": sum(len(r["labelled_trace"]["new"]) for r in rows),
            "new_timing_identities": sum(len(r["timing_trace"]["new"]) for r in rows),
            "reassigned_labelled_identities": sum(len(r["labelled_trace"]["reassigned"]) for r in rows),
            "reassigned_timing_identities": sum(len(r["timing_trace"]["reassigned"]) for r in rows),
            "every_file_duration_preserved": all(r["duration_preserved"] for r in rows),
            "every_file_labelled_identities_preserved": labelled == 0,
            "every_file_timing_identities_preserved": timing == 0,
            "lower_stable_switch_count": lower if supported else None,
            "duration_accuracy_preserved": duration if supported else None,
            "labelled_change_recall_preserved": recall if supported else None,
            "passes_joint_criterion": lower and duration and recall if supported else None,
            "strong_joint_criterion": lower and duration and recall and not labelled and not timing if supported else None,
            "files_losing_duration": [r["id"] for r in rows if not r["duration_preserved"]],
            "files_losing_labelled_identities": [r["id"] for r in rows if r["labelled_trace"]["lost"]],
            "files_losing_timing_identities": [r["id"] for r in rows if r["timing_trace"]["lost"]]}


def grouped_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        keys = [("cohort", row["cohort"]), ("source_group", row["group_id"])]
        if row["cohort"] == "idmt_ibanez":
            keys += [("tempo", row["tempo"]), ("genre", row["genre"])]
        else:
            keys.append(("channel", row["channel"]))
        for scope, group in keys:
            groups[row["cohort"], scope, group, row["method"]].append(row)
    return [summarize(members, *key) for key, members in sorted(groups.items())]


def observed_branches(diagnostics, isolated):
    cohorts, branches = [], []
    for cohort, count in COUNTS.items():
        rows = [r for r in diagnostics if r["cohort"] == cohort]
        eligible = [r for r in rows if r["eligible"]]
        third = [r for r in eligible if r["c_is_third"]]
        cohorts.append({"cohort": cohort, "audio_files": count, "all_original_aba": len(rows),
            "eligible_centres": len(eligible), "a_class_centres": len(eligible) - len(third), "third_class_centres": len(third),
            "reference_defined_false_aba": sum(r["excursion_category"] == "false_excursion" for r in rows),
            "has_eligible_edit_on_scoreable_material": any(r["scoreable_overlap_seconds"] > 0 for r in eligible),
            "third_identity_action_tested_on_scoreable_material": any(r["scoreable_overlap_seconds"] > 0 for r in third)})
        for method in NEW:
            for category in (False, True):
                part = [r for r in isolated if r["cohort"] == cohort and r["method"] == method and r["c_is_third"] == category]
                branches.append({"cohort": cohort, "method": method, "c_is_third": category, "episodes": len(part),
                    "source_groups": len({r["group_id"] for r in part}), "scoreable_overlap_seconds": sum(r["scoreable_overlap_seconds"] for r in part),
                    "improves": sum(r["correct_seconds_delta"] > 1e-9 for r in part), "harms": sum(r["correct_seconds_delta"] < -1e-9 for r in part),
                    "neutral": sum(abs(r["correct_seconds_delta"]) <= 1e-9 for r in part),
                    "isolated_correct_seconds_delta_sum": sum(r["correct_seconds_delta"] for r in part),
                    **{f"isolated_{kind}_{label}_identities": sum(len(r[f"{prefix}_trace"][kind]) for r in part)
                       for kind in ("lost", "new") for label, prefix in (("labelled", "labelled"), ("timing", "timing"))}})
    return {"cohorts": cohorts, "isolated_branches": branches}


def feature_index(study, inputs, config):
    result = {}
    for path in sorted((study / "features").glob("*/metadata.json")):
        metadata = inputs.document(path)
        specification = metadata["specification"]
        equal(specification["config"], config, tolerance=0)
        inputs.manifest(specification["sources"])
        inputs.track(HERE / "controlled_evaluate.py", specification["cache_writer_sha256"])
        inputs.track(path.parent / "features.npz", metadata["archive_sha256"])
        if path.parent.name != hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest():
            raise AssertionError("Feature cache key differs from its acoustic specification")
        audio_hash = specification["audio_sha256"]
        if audio_hash in result:
            raise AssertionError("Multiple feature specifications for one fixed input")
        result[audio_hash] = path.parent / "features.npz"
    return result


def verify_old_deletion(times, arrays, previous, prediction):
    path = arrays["path_joint_model"].copy()
    for index in previous["selected_run_indices"]:
        middle = previous["runs"][index]
        path[middle["event_start"]:middle["event_end_exclusive"]] = previous["runs"][index - 1]["state"]
    np.testing.assert_array_equal(path, arrays["path_anchored_excursion"])
    equal(prediction, path_intervals(times, path, previous["duration"]), tolerance=0)
    before = triples(path_intervals(times, arrays["path_joint_model"], previous["duration"]))
    after = triples(prediction)
    if not after <= before or len(before) - len(after) != 2 * len(previous["selected_run_indices"]):
        raise AssertionError("Inherited anchored baseline violates its exact-edge property")
    return {"new_edges_subset_old": True, "original_edges": len(before), "edited_edges": len(after),
            "removed_edges": [list(r) for r in sorted(before - after)],
            "selected_centres": len(previous["selected_run_indices"]), "removed_equals_twice_selected": True}


def check_diagnostics(saved, evidence, metric, reference, identity):
    from episode_diagnostic import classify
    chord = _chord_reference(reference, metric["duration_seconds"])
    expected = []
    for row, veto in zip(evidence[NEW[0]]["aba_rows"], evidence[NEW[1]]["aba_rows"]):
        overlap = [{"start": max(a, row["start"]), "end": min(b, row["end"]), "label": label}
                   for a, b, label in chord if min(b, row["end"]) > max(a, row["start"])]
        expected.append({**identity, **row, **classify({**row, "before": row["a"], "after": row["b"], "is_aba": True}, metric, chord),
            "c": row["middle_projection_top1_label"], "c_is_third": row["middle_projection_top1_state"] not in (row["a_state"], row["b_state"]),
            "reference_overlap": overlap, "scoreable_overlap_seconds": sum(r["end"] - r["start"] for r in overlap),
            "full_state_operation": row["operation"], "veto_operation": veto["operation"]})
    equal(saved, expected)
    return expected


def function_calls(path, name):
    tree = ast.parse(Path(path).read_text())
    function = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)
    def dotted(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            prefix = dotted(node.value)
            return f"{prefix}.{node.attr}" if prefix else node.attr
        return ""
    return {dotted(node.func) for node in ast.walk(function) if isinstance(node, ast.Call)}


def timing_source_check(inputs, study):
    outer = study / "source_snapshot/docs/research/whole_change_2026-12-06/third_state_timing.py"
    worker = study / "source_snapshot/docs/research/complementary_evidence_2026-12-04/time_methods.py"
    inputs.track(outer)
    inputs.track(worker)
    first, second = function_calls(outer, "run_method"), function_calls(worker, "predict_neural")
    if not {"worker.predict", "extract_projected_features", "projection_cells", "full_state_excursion_path", "path_intervals"} <= first:
        raise AssertionError("Frozen full-audio method omits an acoustic branch")
    if not {"librosa.load", "enframe", "forward", "deframe"} <= second:
        raise AssertionError("Frozen neural timing does not reread and recompute audio")
    if {"np.load", "cached_projection", "read_intervals"} & (first | second):
        raise AssertionError("Saved evidence enters a timed prediction function")
    return {"run_method_calls": sorted(first), "neural_worker_calls": sorted(second),
            "scope": "Frozen source calls reread audio and recompute both acoustic branches. Output equality alone does not prove cache absence; OS caches, kernels and the in-memory dictionary may be warm as recorded by the protocol."}


def finite_costs(row):
    for key, value in row.items():
        if key.endswith("seconds") and isinstance(value, (int, float)) and (not np.isfinite(value) or value < 0):
            raise AssertionError(f"Invalid timing value: {key}")


def audit_timing(study, manifest, inputs):
    folder = study / "timing"
    run = inputs.document(folder / "run.json")
    finite_costs(run)
    equal(run, {"calls": 420, "all_predictions_exact": True, "source_and_input_hashes_unchanged": True,
                "execution_freeze_sha256": digest(study / "execution_freeze.json")})
    artifacts = artifact_inventory(inputs, folder, run.get("artifact_manifest_sha256"))
    settings = inputs.document(folder / "settings.json")
    equal(settings, {"rounds": 1, "execution_freeze_sha256": digest(study / "execution_freeze.json"),
                     "manifest_sha256": digest(study / "manifest.json")})
    equal(settings["worker"], {key: manifest["external_context"][key] for key in CONTEXT}, tolerance=0)
    inputs.manifest(settings["expected_output_sha256"])
    records = sorted(manifest["records"], key=lambda r: (r["recording"], r["channel"]))
    record_index = {name: i for i, name in enumerate(sorted({r["recording"] for r in records}))}
    channel_index = {name: i for i, name in enumerate(sorted({r["channel"] for r in records}))}
    jobs = [(r, method) for r in records for method in (TIMED if (record_index[r["recording"]] + channel_index[r["channel"]]) % 2 == 0 else TIMED[::-1])]
    equal(settings["job_order"], [[r["id"], method] for r, method in jobs])
    expected_paths = {str((study / "evaluation/predictions" / r["id"] / f"{method}.csv").relative_to(ROOT)) for r, method in jobs}
    if set(settings["expected_output_sha256"]) != expected_paths:
        raise AssertionError("Timing lacks an original expected output")
    rows = inputs.document(folder / "per_file.json")
    if len(rows) != 420:
        raise AssertionError("Full-audio timing did not cover every fixed pair")
    for index, (row, (record, method)) in enumerate(zip(rows, jobs)):
        required_costs = {"wall_seconds", "neural_worker_wall_seconds", "neural_audio_read_resample_seconds",
                          "neural_padding_enframe_seconds", "neural_network_spectrogram_seconds", "neural_event_decode_seconds",
                          "neural_compute_seconds", "projection_audio_features_seconds", "projection_cells_seconds",
                          "excursion_decode_seconds", "path_intervals_seconds"}
        if not required_costs <= row.keys():
            raise AssertionError("A full-audio timing stage is missing")
        equal(row, {key: record[key] for key in ("id", "recording", "channel", "cohort")} | {
            "order": index, "method": method, "audio_seconds": record["duration_seconds"],
            "maximum_endpoint_difference_seconds": 0.0, "matches_saved_predictions": True})
        finite_costs(row)
        equal(row["runtime_over_audio"], row["wall_seconds"] / row["audio_seconds"])
        if method == "joint_model":
            equal(row, {key: 0.0 for key in ("projection_audio_features_seconds", "projection_cells_seconds", "excursion_decode_seconds", "path_intervals_seconds")})
        elif row["projection_audio_features_seconds"] <= 0:
            raise AssertionError("Full-state timing omits acoustic projection cost")
        expected = inputs.intervals(study / "evaluation/predictions" / record["id"] / f"{method}.csv")
        equal(inputs.intervals(folder / "predictions" / record["id"] / f"{method}.csv"), expected, tolerance=0)
    if set(settings["pipeline_warmup"]) != set(TIMED):
        raise AssertionError("A full-pipeline warmup is missing")
    finite_costs(settings)
    finite_costs(settings["worker"])
    if any(key not in settings["worker"] for key in ("model_loading_seconds", "warmup_seconds")) or "worker_startup_seconds" not in settings:
        raise AssertionError("Model loading, startup or warmup costs are missing")
    for cost in settings["pipeline_warmup"].values():
        finite_costs(cost)
    summaries = []
    for cohort in ("all", *sorted(COUNTS)):
        for method in TIMED:
            part = [r for r in rows if r["method"] == method and (cohort == "all" or r["cohort"] == cohort)]
            totals = {key: sum(r[key] for r in part) for key in rows[0] if key.endswith("_seconds") and key != "maximum_endpoint_difference_seconds"}
            summaries.append({"cohort": cohort, "method": method, "audio_files": len(part), **totals,
                              "runtime_over_audio": totals["wall_seconds"] / totals["audio_seconds"], "all_predictions_exact": True})
    equal(inputs.document(folder / "summary.json"), summaries)
    return {"run": run, "settings": settings, "per_file": rows, "summary": summaries,
            "source_recomputation_check": timing_source_check(inputs, study), "artifacts_verified": len(artifacts),
            "interpretation": "One full-audio timing round; nested stage costs are not additive to their enclosing wall. Pooled timing across cohorts is throughput only, not a pooled accuracy endpoint."}


def parse_process_time(text, *, require_success=True):
    fields = ("wall_seconds", "user_seconds", "system_seconds", "maximum_rss_kb", "exit_status")
    observed, formats = defaultdict(list), set()
    for match in re.finditer(r"^\s*(wall_seconds|user_seconds|system_seconds|maximum_rss_kb|exit_status)=([^\s]+)\s*$", text, re.MULTILINE):
        observed[match.group(1)].append(match.group(2))
        formats.add("key_value")
    patterns = {"user_seconds": r"^\s*User time \(seconds\):\s*(\S+)\s*$",
                "system_seconds": r"^\s*System time \(seconds\):\s*(\S+)\s*$",
                "maximum_rss_kb": r"^\s*Maximum resident set size \(kbytes\):\s*(\S+)\s*$",
                "exit_status": r"^\s*Exit status:\s*(\S+)\s*$",
                "wall_seconds": r"^\s*Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)\s*$"}
    for key, pattern in patterns.items():
        for match in re.finditer(pattern, text, re.MULTILINE):
            observed[key].append(match.group(1))
            formats.add("gnu_time")
    if (len(formats) != 1 or any(len(observed[key]) != 1 for key in fields)
            or len(re.findall(r"^\s*Command being timed:", text, re.MULTILINE)) > 1):
        raise AssertionError("Expected one complete, unambiguous whole-process timing report")
    values = {}
    try:
        for key in fields:
            raw = observed[key][0]
            if key == "wall_seconds" and "gnu_time" in formats:
                parts = [float(value) for value in raw.split(":")]
                if len(parts) not in (2, 3) or any(not np.isfinite(value) or value < 0 for value in parts) or any(value >= 60 for value in parts[1:]):
                    raise ValueError("Malformed elapsed time")
                values[key] = sum(value * 60 ** i for i, value in enumerate(reversed(parts)))
            else:
                values[key] = float(raw)
    except ValueError as error:
        raise AssertionError("Malformed whole-process timing value") from error
    if (any(not np.isfinite(value) or value < 0 for value in values.values())
            or (require_success and values["exit_status"] != 0)):
        raise AssertionError("Whole-process timing is nonfinite, negative or unsuccessful")
    return values


def process_records(inputs, paths):
    resolved = {stage: Path(path).resolve() for stage, path in paths.items()}
    if len(set(resolved.values())) != len(resolved):
        raise AssertionError("One process timing file cannot represent multiple execution stages")
    result = {}
    for stage, path in resolved.items():
        inputs.track(path)
        result[stage] = {"path": str(path), "sha256": digest(path), **parse_process_time(path.read_text())}
    return result


def acquisition_cost_link(inputs, folder, manifest, receipt, *, diagnostic_root=None):
    """Bind an independent all-attempt audit; missing evidence stays unknown."""
    folder = Path(folder).resolve() if folder is not None else None
    if folder is None or not (folder / "run.json").is_file():
        return {"status": "not_available", "path": str(folder) if folder else None,
                "attempt_and_diagnostic_process_coverage_complete": False,
                "all_attempt_process_wall_seconds": None}
    run = inputs.document(folder / "run.json")
    hashes = inputs.document(folder / "input_hashes.json")
    rows = inputs.document(folder / "records.json")
    inputs.manifest(hashes)
    if (run["audit_mode"] != "complete" or run["status"] not in ("passed", "integrity_passed_cost_incomplete")
            or run["expected_records"] != 210 or run["records"] != 210
            or run["missing_ids"] or run["incomplete_pairs"]):
        raise AssertionError("A partial acquisition audit cannot certify prospective acquisition costs")
    for key in ("selection_sha256", "acquisition_receipt_sha256"):
        if run[key] != manifest[key]:
            raise AssertionError("Acquisition cost audit refers to different source inputs")
    if run["selection_freeze_sha256"] != receipt["selection_freeze_sha256"]:
        raise AssertionError("Acquisition cost audit uses a different source freeze")
    if (run["verified_present_ids"] != [r["id"] for r in manifest["records"]]
            or [(r["id"], r["audio_sha256"]) for r in rows] != [(r["id"], r["audio_sha256"]) for r in manifest["records"]]):
        raise AssertionError("Acquisition cost audit does not cover these audio files")
    data = (ROOT / manifest["acquisition_receipt_path"]).parent
    costs, assigned_paths = run["costs"], {}
    attempts = costs["attempts"]
    expected_attempts = {p.name for p in (data / "attempts").iterdir() if p.is_dir()}
    if len(attempts) != len(expected_attempts) or {r["id"] for r in attempts} != expected_attempts:
        raise AssertionError("Acquisition audit omits or duplicates an acquisition attempt")
    measured = []
    for attempt in attempts:
        if attempt["process_time"] is None:
            continue
        if not attempt["process_logs"]:
            raise AssertionError("Acquisition attempt cost lacks its original process log")
        for record in attempt["process_logs"]:
            path = (ROOT / record["path"]).resolve()
            if path in assigned_paths and assigned_paths[path] != attempt["id"]:
                raise AssertionError("One acquisition process log was assigned to two attempts")
            assigned_paths[path] = attempt["id"]
            inputs.track(path, record["sha256"])
            value = parse_process_time(path.read_text(), require_success=False)
            value["max_rss_kbytes"] = value.pop("maximum_rss_kb")
            equal(attempt["process_time"], value, tolerance=0)
            equal(record, value, tolerance=0)
        if (attempt["status"] == "complete" and value["exit_status"] != 0) or (attempt["status"] == "failed" and value["exit_status"] == 0):
            raise AssertionError("Acquisition process outcome differs from its attempt status")
        measured.append(value)
    for saved, field in (("measured_process_wall_seconds", "wall_seconds"), ("measured_user_seconds", "user_seconds"), ("measured_system_seconds", "system_seconds")):
        equal(costs[saved], sum(row[field] for row in measured))
    equal(costs["max_rss_kbytes_across_attempts"], max((r["max_rss_kbytes"] for r in measured), default=None))
    diagnostic_root = Path(diagnostic_root) if diagnostic_root is not None else HERE / "source_evidence"
    expected_diagnostics = {p.parent.resolve() for p in diagnostic_root.glob("third_state_transport_head_*/run.json")}
    diagnostics = costs["transport_diagnostics"]
    if len(diagnostics) != len(expected_diagnostics) or {(ROOT / r["path"]).resolve() for r in diagnostics} != expected_diagnostics:
        raise AssertionError("Acquisition audit omits or duplicates a transport diagnostic")
    for row in diagnostics:
        path = ROOT / row["path"] / "process_time.txt"
        inputs.track(path)
        value = parse_process_time(path.read_text(), require_success=False)
        value["max_rss_kbytes"] = value.pop("maximum_rss_kb")
        equal(row["process_time"], value, tolerance=0)
    complete = not costs["warnings"] and len(measured) == len(attempts) and all(r["status"] in ("complete", "failed") for r in attempts)
    equal(costs["all_attempt_process_wall_seconds"], costs["measured_process_wall_seconds"] if complete else None)
    return {"status": run["status"], "path": str(folder), "run_sha256": digest(folder / "run.json"),
            "attempt_and_diagnostic_process_coverage_complete": complete, "costs": costs,
            "scope": "All recorded prospective acquisition attempts and transport diagnostics, including failures. Diagnostic process walls may overlap attempts and are not added as serial elapsed time. Earlier metadata retrieval and historical development are outside this coverage."}


def audit(study, include_timing, process_paths, acquisition_audit=None):
    from controlled_evaluate import validate_external
    import soundfile as sf
    started, inputs = time.perf_counter(), Inputs()
    for path in (__file__, HERE / "third_state_result_audit.py", HERE / "anchored_result_audit.py"):
        inputs.track(path)
    frozen = inputs.document(study / "execution_freeze.json")
    inputs.track(study / "manifest.json", frozen["manifest_sha256"])
    inputs.track(HERE / "third_state_confirmation_protocol.md", frozen["protocol_sha256"])
    for key in ("sources", "inputs"):
        inputs.manifest(frozen[key])
    inputs.manifest(frozen["sources"], study / "source_snapshot")
    inputs.manifest(frozen["external_sources"], frozen["external_root"])
    inputs.manifest(frozen["external_sources"], study / "external_source_snapshot")
    inputs.track(frozen["checkpoint"], frozen["checkpoint_sha256"])
    manifest = inputs.document(study / "manifest.json")
    equal(manifest, {"methods": list(METHODS), "primary_cohorts": list(PRIMARY), "threshold": .3,
                     "tolerance_seconds": .1, "stable_margin_seconds": .1, "correct_duration_tolerance": 1e-9})
    equal(manifest["config"], inputs.document(ROOT / "results/strumming_comparison/baseline_selection.json")["config"], tolerance=0)
    expected_context = inputs.document(ROOT / "results/strumming_comparison/external/development/run.json")
    equal(manifest["external_context"], {key: expected_context[key] for key in CONTEXT}, tolerance=0)
    equal(manifest["external_context"], {"source_sha256": frozen["external_sources"], "checkpoint_sha256": frozen["checkpoint_sha256"]}, tolerance=0)
    records = manifest["records"]
    coverage(records)
    inputs.track(ROOT / manifest["selection_path"], manifest["selection_sha256"])
    inputs.track(ROOT / manifest["selection_freeze_path"], manifest["selection_freeze_sha256"])
    inputs.track(ROOT / manifest["acquisition_receipt_path"], manifest["acquisition_receipt_sha256"])
    selection, receipt = inputs.document(ROOT / manifest["selection_path"]), inputs.document(ROOT / manifest["acquisition_receipt_path"])
    selection_freeze = inputs.document(ROOT / manifest["selection_freeze_path"])
    inputs.track(ROOT / selection_freeze["selection_path"], selection_freeze["selection_sha256"])
    inputs.track(ROOT / selection_freeze["protocol_path"], selection_freeze["protocol_sha256"])
    inputs.manifest(selection_freeze["sources"])
    inputs.manifest(selection_freeze["input_sha256"])
    equal(receipt, {"schema": "third_state_acquisition_receipt_v1", "status": "complete",
                    "selection_sha256": manifest["selection_sha256"], "selection_freeze_sha256": manifest["selection_freeze_sha256"]})
    inputs.track(ROOT / receipt["attempt_log"], receipt["attempt_log_sha256"])
    if [r["id"] for r in selection["records"]] != [r["id"] for r in records] or [r["id"] for r in receipt["records"]] != [r["id"] for r in records]:
        raise AssertionError("Selection, acquisition and execution identities differ")
    for declared, received, record in zip(selection["records"], receipt["records"], records):
        equal(received, {key: value for key, value in declared.items() if key not in ("duration_seconds", "audio_sha256", "sample_rate")}, tolerance=0)
        equal(record, {key: value for key, value in received.items() if key != "reference_intervals"}, tolerance=0)
        if "reference_intervals" in record:
            raise AssertionError("Inference manifest unexpectedly embeds reference intervals")
        for key in ("audio", "annotation"):
            inputs.track(ROOT / record[key], record[f"{key}_sha256"])
            equal(frozen["inputs"][record[key]], record[f"{key}_sha256"])
        source_bytes(ROOT / record["audio"], record["source"])
        info = sf.info(ROOT / record["audio"])
        header = {"frames": info.frames, "sample_rate": info.samplerate, "channels": info.channels, "format": info.format, "subtype": info.subtype, "duration_seconds": info.frames / info.samplerate}
        equal(record["header"], header, tolerance=0)
    external, evaluation = study / "external", study / "evaluation"
    neural_run = inputs.document(external / "run.json")
    equal(neural_run, {key: manifest["external_context"][key] for key in CONTEXT} | {
        "records": [r["id"] for r in records], "execution_freeze_sha256": digest(study / "execution_freeze.json"), "manifest_sha256": digest(study / "manifest.json")}, tolerance=0)
    external_hashes = artifact_inventory(inputs, external, neural_run["artifact_manifest_sha256"])
    if set(external_hashes) != {str((external / r["id"] / name).relative_to(ROOT)) for r in records for name in EXTERNAL_FILES}:
        raise AssertionError("Expected all six raw external artifacts for each audio")
    run = inputs.document(evaluation / "run.json")
    equal(run, {"records": 210, "method_rows": 1260, "cohort_records": COUNTS,
                "execution_freeze_sha256": digest(study / "execution_freeze.json"), "manifest_sha256": digest(study / "manifest.json"), "neural_run": neural_run})
    artifact_inventory(inputs, evaluation, run["artifact_manifest_sha256"])
    inputs.manifest(inputs.document(evaluation / "inputs.json"))
    features = feature_index(study, inputs, manifest["config"])
    if set(features) != {r["audio_sha256"] for r in records}:
        raise AssertionError("Feature caches do not cover exactly the selected audio hashes")
    saved_rows = inputs.document(evaluation / "per_record.json")
    saved_index = {(r["id"], r["method"]): r for r in saved_rows}
    if len(saved_rows) != 1260 or set(saved_index) != {(r["id"], method) for r in records for method in METHODS}:
        raise AssertionError("Missing or repeated per-file method rows")
    checked, isolated, branches, diagnostics, structures, numeric, contrasts = [], [], [], [], [], [], []
    metadata_by_id = {}
    for record, received in zip(records, receipt["records"]):
        identity = {key: record[key] for key in IDENTITY}
        folder = evaluation / "predictions" / record["id"]
        arrays = inputs.arrays(folder / "evidence.npz")
        evidence = inputs.document(folder / "observables_before_reference.json")
        predictions = {method: inputs.intervals(folder / f"{method}.csv") for method in METHODS}
        times, original, structure, local_branches, numbers = check_actions(arrays, evidence["anchored_excursion"], evidence, arrays, predictions, record["duration_seconds"])
        structure["anchored_excursion"] = verify_old_deletion(times, arrays, evidence["anchored_excursion"], predictions["anchored_excursion"])
        equal(inputs.document(folder / "structural_checks.json"), structure, tolerance=0)
        structures.append({**identity, "neural_events": len(times), **structure})
        numeric.append({"id": record["id"], **numbers})
        branches.extend({**identity, **row} for row in local_branches)
        saved_features = inputs.arrays(features[record["audio_sha256"]])
        np.testing.assert_allclose(arrays["projection"], projection_cells(saved_features, times), atol=1e-12, rtol=0)
        equal(predictions["projection_viterbi8"], prediction_intervals(saved_features["times"], arrays["path_projection_viterbi8"], record["duration_seconds"], LABELS), tolerance=0)
        equal(predictions["relative"], path_intervals(times, arrays["path_relative"], record["duration_seconds"]), tolerance=0)
        events, frames, metadata, external_prediction = validate_external(external / record["id"], record, record["audio_sha256"], manifest["external_context"])
        equal(metadata, {key: manifest["external_context"][key] for key in CONTEXT}, tolerance=0)
        metadata_by_id[record["id"]] = metadata
        np.testing.assert_array_equal(times, events["times"])
        np.testing.assert_array_equal(arrays["neural"], events["chord_scores"])
        equal(predictions["joint_model"], external_prediction, tolerance=0)
        reference = reference_for(record)
        equal(reference, received["reference_intervals"], tolerance=0)
        equal(inputs.intervals(folder / "reference.csv"), reference, tolerance=0)
        metrics = {method: evaluate_intervals(reference, prediction, record["duration_seconds"], tolerance=.1, stable_margin=.1) for method, prediction in predictions.items()}
        equal(inputs.document(folder / "metrics.json"), metrics)
        for key in metrics[NEW[0]]:
            if key.startswith("boundary_") or key.startswith("stable_"):
                equal(metrics[NEW[0]][key], metrics[NEW[1]][key], tolerance=0)
        for method, metric in metrics.items():
            row = {**identity, "method": method, **metric, "original": metrics["joint_model"], **comparison(metrics["joint_model"], metric)}
            equal(saved_index[record["id"], method], row)
            checked.append(row)
            if method in NEW and (metric["stable_switches"] > metrics["joint_model"]["stable_switches"] or metric["boundary_matches"] > metrics["joint_model"]["boundary_matches"]):
                raise AssertionError("A time subset increased a timing-only count")
        if record["cohort"] == "klangio_constant_control" and metrics["joint_model"]["change_reference_count"]:
            raise AssertionError("4011 no longer has a constant supported reference")
        local = check_isolated(times, original, local_branches, reference, record["duration_seconds"], metrics, inputs.document(folder / "isolated_actions.json"))
        isolated.extend({**identity, **row} for row in local)
        diagnostics.extend(check_diagnostics(inputs.document(folder / "aba_diagnostics.json"), evidence, metrics["joint_model"], reference, identity))
        contrasts.append({**identity, **comparison(metrics[NEW[1]], metrics[NEW[0]])})
    for filename, expected in (("structural_checks", structures), ("isolated_actions", isolated), ("aba_diagnostics", diagnostics), ("identity_action_contrast", contrasts)):
        equal(inputs.document(evaluation / f"{filename}.json"), expected)
    summary = grouped_summary(checked)
    indexed = {(r["cohort"], r["scope"], r["group"], r["method"]): r for r in summary}
    saved_summary = inputs.document(evaluation / "summary.json")
    if len(saved_summary) != len(summary) or {(r["cohort"], r["scope"], r["group"], r["method"]) for r in saved_summary} != set(indexed):
        raise AssertionError("Cohort/channel/tempo/source summaries are incomplete")
    for saved in saved_summary:
        expected = indexed[saved["cohort"], saved["scope"], saved["group"], saved["method"]]
        equal(saved, {key: value for key, value in expected.items() if not key.startswith("files_losing_")})
    primary = {cohort: indexed[cohort, "cohort", cohort, NEW[0]] for cohort in PRIMARY}
    saved_primary = inputs.document(evaluation / "primary_cohort_outcomes.json")["cohorts"]
    if set(saved_primary) != set(PRIMARY):
        raise AssertionError("The control entered a primary endpoint")
    for cohort in PRIMARY:
        equal(saved_primary[cohort], {key: value for key, value in primary[cohort].items() if not key.startswith("files_losing_")})
    mechanisms = observed_branches(diagnostics, isolated)
    equal(inputs.document(evaluation / "mechanism_summary.json"), mechanisms)
    eligible = sum(r["eligible"] for r in diagnostics)
    equal(run, {"eligible_centres": eligible, "all_original_aba": len(diagnostics), "isolated_action_rows": 2 * eligible,
                "zero_support_records": sum(r["method"] == "joint_model" and r["scoreable_seconds"] == 0 for r in checked),
                "zero_neural_event_records": sum(r["neural_events"] == 0 for r in structures)})
    equal(inputs.document(evaluation / "prediction_pass_complete.json"), {"records": 210, "methods": list(METHODS),
          "elapsed_seconds_including_prevalidation": run["prediction_pass_seconds_including_prevalidation"]})
    costs = inputs.document(evaluation / "costs.json")
    if len(costs) != 210 or [r["id"] for r in costs] != [r["id"] for r in records]:
        raise AssertionError("Shared-experiment cost coverage/order changed")
    totals = defaultdict(float)
    for cost in costs:
        required_costs = {"external_output_read_validation_seconds", "projection_audio_read_seconds", "projection_resampling_seconds",
                          "projection_feature_compute_seconds", "projection_extract_total_seconds", "cache_write_seconds", "cache_read_seconds",
                          "projection_cells_seconds", "structural_validation_seconds", "prediction_write_seconds", "prediction_pass_wall_seconds",
                          "scoring_seconds", "scoring_output_write_seconds"}
        if not required_costs <= cost.keys():
            raise AssertionError("A shared extraction, validation or I/O timer is missing")
        finite_costs(cost)
        if set(cost["decoder_seconds"]) != set(METHODS):
            raise AssertionError("A decoder cost is missing")
        for value in cost["decoder_seconds"].values():
            if not np.isfinite(value) or value < 0:
                raise AssertionError("Invalid decoder timer")
        neural_keys = ("audio_loading_resampling_seconds", "enframe_seconds", "network_including_spectrogram_seconds",
                       "postprocessing_seconds", "audio_to_intervals_seconds")
        equal(cost["neural_stages"], {key: metadata_by_id[cost["id"]][key] for key in neural_keys})
        equal(cost["projection_extract_total_seconds"], sum(cost[key] for key in ("projection_audio_read_seconds", "projection_resampling_seconds", "projection_feature_compute_seconds")))
        for key, value in cost.items():
            if key.endswith("seconds") and isinstance(value, (int, float)):
                totals[key] += value
    decoder = {method: sum(row["decoder_seconds"][method] for row in costs) for method in METHODS}
    equal(run["decoder_seconds"], decoder)
    equal(run["acquisition_costs"], receipt["costs"])
    process_paths = {"acquisition": ROOT / receipt["process_time_path"], **process_paths}
    processes = process_records(inputs, process_paths)
    core_process_complete = {"acquisition", "infer", "evaluation", "timing"} <= processes.keys()
    acquisition_history = acquisition_cost_link(inputs, acquisition_audit, manifest, receipt)
    historical_cost_records = ["results/whole_change/third_state_exposed/execution_failure.json",
                               "docs/research/whole_change_2026-12-06/third_state_recovery.md"]
    for path in historical_cost_records:
        inputs.track(ROOT / path)
    timing = audit_timing(study, manifest, inputs) if include_timing else None
    return {"per_record": checked, "summary": summary, "primary_cohort_outcomes": primary,
            "negative_control": [r for r in checked if r["cohort"] == "klangio_constant_control"],
            "branches": branches, "isolated_actions": isolated, "aba_diagnostics": diagnostics, "mechanism_summary": mechanisms,
            "structural_checks": structures, "inherited_numerical_equivalence": numeric, "identity_action_contrast": contrasts,
            "timing": timing, "inputs": inputs.hashes,
            "source_provenance": {"selection_path": manifest["selection_path"], "acquisition_receipt_path": manifest["acquisition_receipt_path"],
                                  "archive_validation": receipt["archive_validation"], "selected_audio_source_bytes_independently_verified": True},
            "costs": {"acquisition": receipt["costs"], "neural_run": neural_run, "evaluation_run": run,
                      "decoder_totals_seconds": decoder, "shared_stage_totals_nested_seconds": dict(totals), "whole_process_records": processes,
                      "core_stage_process_coverage_complete": core_process_complete,
                      "independent_acquisition_audit": acquisition_history, "historical_unknown_cost_records": historical_cost_records,
                      "scope": "Core stages cover the successful prospective acquisition, inference, evaluation and timing commands only. Other acquisition attempts and transport diagnostics are covered only by the linked independent audit. Neither certifies total historical research cost. Cached/shared experiment components are not independent full-method timings; timed joint and relabel costs are separate. Nested timers must not be added twice."},
            "audit": {"records": 210, "method_rows": 1260, "eligible_centres": eligible,
                      "deleted_centres": sum(not r["c_is_third"] for r in branches), "third_class_centres": sum(r["c_is_third"] for r in branches),
                      "timing_audited": include_timing, "verified_files": len(inputs.hashes), "predictors_called": False,
                      "core_stage_process_coverage_complete": core_process_complete,
                      "acquisition_attempt_and_diagnostic_process_coverage_complete": acquisition_history["attempt_and_diagnostic_process_coverage_complete"],
                      "scope": "Finite prospective endpoints remain separate; no control selection, historical-loss cancellation or automatic goal completion.",
                      "audit_compute_seconds": time.perf_counter() - started}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/whole_change/third_state_confirmation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-only", action="store_true", help="Explicit partial audit before the separate complete timing run")
    parser.add_argument("--process-time", action="append", default=[], metavar="STAGE=PATH", help="Whole-process record for infer, evaluation or timing")
    parser.add_argument("--acquisition-audit", type=Path, default=ROOT / "results/whole_change/third_state_acquisition_audit", help="Independent complete acquisition audit; absent costs remain unknown")
    args = parser.parse_args()
    study, output = args.study.resolve(), args.output.resolve()
    required = [study / "evaluation/run.json"] + ([] if args.evaluation_only else [study / "timing/run.json"])
    if any(not path.is_file() for path in required):
        parser.error("Required completion markers are missing; no model or study evaluation is run")
    if output.exists():
        parser.error("Use a new audit output directory")
    processes = {}
    for argument in args.process_time:
        stage, separator, path = argument.partition("=")
        if not separator or stage not in ("infer", "evaluation", "timing") or stage in processes:
            parser.error("Use each --process-time STAGE=PATH at most once")
        processes[stage] = Path(path).resolve()
    result = audit(study, not args.evaluation_only, processes, args.acquisition_audit)
    summary = result.pop("audit")
    output.mkdir(parents=True)
    for name, value in result.items():
        with (output / f"{name}.json").open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
    hashes = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): digest(path) for path in sorted(output.iterdir())}
    with (output / "artifacts.json").open("x") as stream:
        json.dump(hashes, stream, indent=2)
    summary["artifact_manifest_sha256"] = digest(output / "artifacts.json")
    with (output / "run.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
