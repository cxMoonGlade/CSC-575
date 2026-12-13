"""Independently audit completed third-state outputs without running predictors."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from anchored_result_audit import Inputs, digest, equal, match_trace, pooled, triples, verify_observables
from chordrec.complement_decode import path_intervals
from chordrec.model import LABELS
from chordrec.strum_metrics import _chord_reference, evaluate_intervals

NEW = ("full_state_relabel", "third_state_veto")
BASELINES = ("joint_model", "projection_viterbi8", "relative", "anchored_excursion")
METHODS = BASELINES + NEW
REAL = ("original_development", "original_confirmation_exposed", "onset_confirmation_exposed", "confirmation")
COUNTS = dict(zip(REAL, (16, 16, 24, 24))) | {"constructed_exposed": 704, "idmt_128_exposed": 128}
IDENTITY = ("id", "population", "source_group", "channel", "piece_id", "tempo", "genre")
METRIC_KEYS = ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches",
               "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count")
PREVIOUS_AUDIT_SHA256 = "3ed3f0fe86f84096e7558b9a7686b77f0acd8b57ed7f20a0ed9744e4d9dfdc51"
RECONSTRUCTION_ATOL = 1e-12
MARGIN_FIELDS = ("left_margin", "middle_margin", "right_margin")


def inherited_equivalence(current, previous):
    """Allow absolute roundoff only in run means and the three contrasts."""
    for key in ("chord_labels", "duration", "event_times", "original_path", "epsilon"):
        equal(current[key], previous[key], f"inherited {key}", tolerance=0)
    equal(current["eligible_run_indices"], previous["selected_run_indices"], tolerance=0)
    if len(current["runs"]) != len(previous["runs"]) or len(current["aba_rows"]) != len(previous["aba_rows"]):
        raise AssertionError("Original run/ABA coverage changed")
    max_mean, max_margin = 0.0, 0.0
    for now, old in zip(current["runs"], previous["runs"]):
        for key, value in old.items():
            equal(now[key], value, f"inherited run {key}", tolerance=RECONSTRUCTION_ATOL if key == "projection_mean" else 0)
        if old["projection_mean"]:
            max_mean = max(max_mean, float(np.max(np.abs(np.asarray(now["projection_mean"]) - np.asarray(old["projection_mean"])))))
    for now, old in zip(current["aba_rows"], previous["aba_rows"]):
        for key, value in old.items():
            equal(now["eligible" if key == "selected" else key], value,
                  f"inherited ABA {key}", tolerance=RECONSTRUCTION_ATOL if key in MARGIN_FIELDS else 0)
        max_margin = max(max_margin, *(abs(now[key] - old[key]) for key in MARGIN_FIELDS))
    return {"atol": RECONSTRUCTION_ATOL, "rtol": 0,
            "max_projection_mean_difference": max_mean, "max_contrast_difference": max_margin,
            "all_other_inherited_fields_exact": True}


def trace(before, after, prefix):
    """Convert the independently computed identity trace to the saved schema."""
    detailed = match_trace(before, after, prefix)
    previous = sorted(detailed["previous_matches"], key=lambda row: row["reference_time"])
    old_pairs = before[f"{prefix}_pairs"]
    new_pairs = {(r["reference_time"], r["before"], r["after"]): r for r in after[f"{prefix}_pairs"]}
    return {"original_count": len(old_pairs),
            "retained_count": len(old_pairs) - len(detailed["lost_reference_matches"]),
            "lost": detailed["lost_reference_matches"], "new": detailed["new_reference_matches"],
            "reassigned": [{"original": {k: r[k] for k in ("reference_time", "prediction_time", "before", "after")},
                            "edited": new_pairs[r["reference_time"], r["before"], r["after"]]}
                           for r in previous if r["reference_still_matched"] and not r["same_prediction_retained"]],
            "previous_matches": [{k: v for k, v in row.items() if k != "same_prediction_retained"} for row in previous]}


def comparison(before, after):
    labelled, timing = trace(before, after, "change"), trace(before, after, "boundary")
    return {"correct_seconds_delta": after["correct_seconds"] - before["correct_seconds"],
            "stable_switches_delta": after["stable_switches"] - before["stable_switches"],
            "labelled_matches_delta": after["change_matches"] - before["change_matches"],
            "timing_matches_delta": after["boundary_matches"] - before["boundary_matches"],
            "labelled_trace": labelled, "timing_trace": timing,
            "duration_preserved": after["correct_seconds"] >= before["correct_seconds"] - 1e-9,
            "labelled_identities_preserved": not labelled["lost"],
            "timing_identities_preserved": not timing["lost"]}


def coverage(records):
    if len(records) != 912 or Counter(r["population"] for r in records) != Counter(COUNTS):
        raise AssertionError("Incomplete 912-record population coverage")
    if len({r["id"] for r in records}) != 912:
        raise AssertionError("Repeated record identity")
    if [r["processing_index"] for r in records] != list(range(912)):
        raise AssertionError("Processing order changed")
    real, controls, pieces = defaultdict(list), Counter(), defaultdict(list)
    for row in records:
        if set(row["baselines"]) != set(BASELINES):
            raise AssertionError("Missing inherited baseline")
        if row["population"] in REAL:
            real[row["source_group"]].append((row["population"], row["channel"]))
        elif row["population"] == "constructed_exposed":
            controls[row["source_group"]] += 1
        else:
            if row["id"] != f"idmt_{row['tempo']}_{row['piece_id']}":
                raise AssertionError("IDMT piece/tempo identity differs")
            pieces[row["piece_id"]].append(row["tempo"])
    if len(real) != 40 or any(len({s for s, _ in group}) != 1 or sorted(c for _, c in group) != ["line", "phone"] for group in real.values()):
        raise AssertionError("Klangio channel pairs incomplete or split across strata")
    if len(controls) != 44 or set(controls.values()) != {16}:
        raise AssertionError("Constructed source-pair blocks incomplete")
    if len(pieces) != 64 or any(sorted(v) != ["fast", "slow"] for v in pieces.values()):
        raise AssertionError("IDMT paired tempi incomplete")


def check_actions(arrays, previous, evidence, paths, predictions, duration):
    """Verify saved actions against original evidence, without a decoder call."""
    times, original = verify_observables(arrays, previous, duration)
    np.testing.assert_array_equal(paths["times"], times)
    np.testing.assert_array_equal(paths["path_joint_model"], original)
    equal(predictions["joint_model"], path_intervals(times, original, duration), tolerance=0)
    old_edges = {r[0]: r for r in triples(predictions["joint_model"])}
    structures, branches, numerical_checks = {}, [], {}
    for method, action in zip(NEW, ("relabel", "veto_only")):
        current = evidence[method]
        equal(current, {"schema": "whole_relabel_v1", "action": action})
        numerical_checks[method] = inherited_equivalence(current, previous)
        expected = original.copy()
        groups = {name: [] for name in ("eligible", "deleted", "relabelled", "vetoed")}
        for row in current["aba_rows"]:
            index = row["run_index"]
            middle = current["runs"][index]
            c = int(np.argmax(middle["projection_mean"]))
            operation, output = "ineligible", row["b_state"]
            if row["eligible"]:
                if c == row["b_state"]:
                    raise AssertionError("Eligible middle cannot favour original B")
                groups["eligible"].append(index)
                if c == row["a_state"]:
                    operation, output = "delete", c
                    groups["deleted"].append(index)
                elif action == "relabel":
                    operation, output = "relabel", c
                    groups["relabelled"].append(index)
                else:
                    operation = "veto"
                    groups["vetoed"].append(index)
                expected[middle["event_start"]:middle["event_end_exclusive"]] = output
                if method == NEW[0]:
                    branches.append({"run_index": index, "a": row["a"], "b": row["b"], "c": LABELS[c],
                                     "c_is_third": c != row["a_state"], "start": row["start"], "end": row["end"],
                                     "event_start": row["event_start"], "event_end_exclusive": row["event_end_exclusive"],
                                     "a_state": row["a_state"], "b_state": row["b_state"], "c_state": c,
                                     "left_projection": current["runs"][index - 1]["projection_mean"],
                                     "middle_projection": middle["projection_mean"],
                                     "right_projection": current["runs"][index + 1]["projection_mean"]})
            equal(row, {"middle_projection_top1_state": c, "middle_projection_top1_label": LABELS[c],
                        "output_state": output, "output_label": LABELS[output], "operation": operation,
                        "deleted": operation == "delete", "relabelled": operation == "relabel", "vetoed": operation == "veto"})
        for name, group in groups.items():
            equal(current[f"{name}_run_indices"], group)
        path = paths[f"path_{method}"]
        np.testing.assert_array_equal(path, expected)
        equal(predictions[method], path_intervals(times, path, duration), tolerance=0)
        for index in groups["eligible"]:
            for j in (index - 1, index + 1):
                anchor = current["runs"][j]
                lo, hi = anchor["event_start"], anchor["event_end_exclusive"]
                np.testing.assert_array_equal(path[lo:hi], original[lo:hi])
        edges = {r[0]: r for r in triples(predictions[method])}
        removed = old_edges.keys() - edges.keys()
        expected_removed = {current["runs"][i][key] for i in groups["deleted"] for key in ("start", "end")}
        if not edges.keys() <= old_edges.keys() or removed != expected_removed or len(removed) != 2 * len(groups["deleted"]):
            raise AssertionError("Time-subset or exact two-times-per-deletion property failed")
        changed = [{"time": t, "before": list(old_edges[t][1:]), "after": list(edges[t][1:])}
                   for t in sorted(edges) if old_edges[t] != edges[t]]
        if len(changed) != 2 * len(groups["relabelled"]):
            raise AssertionError("Ordered transition replacements differ from relabelled centres")
        structures[method] = {"time_subset": True, "anchors_unchanged": True,
                              "eligible_count": len(groups["eligible"]), "deleted_count": len(groups["deleted"]),
                              "relabelled_count": len(groups["relabelled"]), "vetoed_count": len(groups["vetoed"]),
                              "removed_times": sorted(removed), "relabelled_transitions": changed, "retained_times": sorted(edges)}
    equal(structures[NEW[0]]["retained_times"], structures[NEW[1]]["retained_times"])
    if not any(r["c_is_third"] for r in branches):
        for method in NEW:
            equal(predictions[method], predictions["anchored_excursion"], tolerance=0)
    return times, original, structures, branches, numerical_checks


def check_isolated(times, original, branches, reference, duration, metrics, saved):
    """Recompute saved isolated-action evaluations; persist no predictions."""
    if len(saved) != 2 * len(branches):
        raise AssertionError("Isolated action coverage differs")
    by_key = {(r["method"], r["run_index"]): r for r in saved}
    if len(by_key) != len(saved):
        raise AssertionError("Repeated isolated action")
    supported = _chord_reference(reference, duration)
    results = []
    for branch in branches:
        overlap = [{"start": max(a, branch["start"]), "end": min(b, branch["end"]), "label": label}
                   for a, b, label in supported if min(b, branch["end"]) > max(a, branch["start"])]
        for method in NEW:
            state = branch["b_state"] if method == NEW[1] and branch["c_is_third"] else branch["c_state"]
            path = original.copy()
            path[branch["event_start"]:branch["event_end_exclusive"]] = state
            metric = evaluate_intervals(reference, path_intervals(times, path, duration), duration, tolerance=.1, stable_margin=.1)
            row = {"method": method, "run_index": branch["run_index"], "a": branch["a"], "b": branch["b"], "c": branch["c"],
                   "c_is_third": branch["c_is_third"], "start": branch["start"], "end": branch["end"],
                   "operation": "delete" if not branch["c_is_third"] else "relabel" if method == NEW[0] else "veto",
                   "reference_overlap": overlap, "scoreable_overlap_seconds": sum(r["end"] - r["start"] for r in overlap),
                   "metrics": metric, **comparison(metrics["joint_model"], metric)}
            equal(by_key[method, branch["run_index"]], row)
            results.append(row)
    for method in NEW:
        delta = metrics[method]["correct_seconds"] - metrics["joint_model"]["correct_seconds"]
        equal(sum(r["correct_seconds_delta"] for r in results if r["method"] == method), delta)
    return results


def summarize(rows, scope, group, method):
    totals = pooled(rows)
    baseline = pooled([r["original"] for r in rows])
    labelled_lost = sum(len(r["labelled_trace"]["lost"]) for r in rows)
    timing_lost = sum(len(r["timing_trace"]["lost"]) for r in rows)
    every = all(r["duration_preserved"] and r["labelled_identities_preserved"] and r["timing_identities_preserved"] for r in rows)
    lower = totals["stable_switches"] < baseline["stable_switches"]
    duration = totals["correct_seconds"] >= baseline["correct_seconds"] - 1e-9
    recall = totals["change_matches"] >= baseline["change_matches"]
    supported = bool(totals["scoreable_seconds"])
    strong = lower and duration and recall and not labelled_lost and not timing_lost
    if group == "constructed_exposed":
        strong = strong and every
    return {"scope": scope, "group": group, "method": method, "files": len(rows),
            "source_groups": len({r["source_group"] for r in rows}),
            "zero_support_files": sum(r["scoreable_seconds"] == 0 for r in rows),
            **totals, "original": baseline,
            "correct_seconds_delta": totals["correct_seconds"] - baseline["correct_seconds"],
            "stable_switches_delta": totals["stable_switches"] - baseline["stable_switches"],
            "labelled_matches_delta": totals["change_matches"] - baseline["change_matches"],
            "timing_matches_delta": totals["boundary_matches"] - baseline["boundary_matches"],
            "lost_labelled_identities": labelled_lost, "lost_timing_identities": timing_lost,
            "new_labelled_identities": sum(len(r["labelled_trace"]["new"]) for r in rows),
            "new_timing_identities": sum(len(r["timing_trace"]["new"]) for r in rows),
            "reassigned_labelled_identities": sum(len(r["labelled_trace"]["reassigned"]) for r in rows),
            "reassigned_timing_identities": sum(len(r["timing_trace"]["reassigned"]) for r in rows),
            "every_file_preservation": every,
            "lower_stable_switch_count": lower if supported else None,
            "duration_accuracy_preserved": duration if supported else None,
            "labelled_change_recall_preserved": recall if supported else None,
            "passes_joint_criterion": lower and duration and recall if supported else None,
            "strong_joint_criterion": strong if supported else None,
            "controls_per_clip_preservation": every if group == "constructed_exposed" else None,
            "files_losing_duration": [r["id"] for r in rows if not r["duration_preserved"]],
            "files_losing_labelled_identity": [r["id"] for r in rows if not r["labelled_identities_preserved"]],
            "files_losing_timing_identity": [r["id"] for r in rows if not r["timing_identities_preserved"]]}


def group_results(rows):
    groups = defaultdict(list)
    for row in rows:
        keys = [("population", row["population"])]
        if row["population"] in REAL:
            keys += [("population", "all_40_real_exposed"), ("klangio_performance", row["source_group"])]
        elif row["population"] == "constructed_exposed":
            keys.append(("construction_pair", row["source_group"]))
        else:
            keys += [("idmt_piece", row["piece_id"]), ("idmt_tempo", row["tempo"]), ("idmt_genre", row["genre"])]
        for scope, group in keys:
            groups[scope, group, row["method"]].append(row)
    return [summarize(members, *key) for key, members in sorted(groups.items())]


def branch_summary(rows):
    groups = defaultdict(list)
    for population in (*COUNTS, "all_40_real_exposed"):
        for method in NEW:
            for third in (False, True):
                groups[population, method, third] = []
    for row in rows:
        groups[row["population"], row["method"], row["c_is_third"]].append(row)
        if row["population"] in REAL:
            groups["all_40_real_exposed", row["method"], row["c_is_third"]].append(row)
    return [{"population": population, "method": method, "c_is_third": third,
             "episodes": len(members), "files": len({r["id"] for r in members}),
             "source_groups": len({r["source_group"] for r in members}),
             "scoreable_overlap_seconds": sum(r["scoreable_overlap_seconds"] for r in members),
             "zero_overlap_episodes": sum(r["scoreable_overlap_seconds"] == 0 for r in members),
             "improves": sum(r["correct_seconds_delta"] > 1e-9 for r in members),
             "harms": sum(r["correct_seconds_delta"] < -1e-9 for r in members),
             "neutral": sum(abs(r["correct_seconds_delta"]) <= 1e-9 for r in members),
             "isolated_correct_seconds_delta_sum": sum(r["correct_seconds_delta"] for r in members),
             "isolated_lost_labelled_identities": sum(len(r["labelled_trace"]["lost"]) for r in members),
             "isolated_new_labelled_identities": sum(len(r["labelled_trace"]["new"]) for r in members),
             "isolated_lost_timing_identities": sum(len(r["timing_trace"]["lost"]) for r in members),
             "isolated_new_timing_identities": sum(len(r["timing_trace"]["new"]) for r in members)}
            for (population, method, third), members in sorted(groups.items())]


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def audit(study):
    started = time.perf_counter()
    inputs = Inputs()
    inputs.track(__file__)
    inputs.track(HERE / "anchored_result_audit.py")
    evaluation = study / "evaluation"
    run = inputs.document(evaluation / "run.json")
    inputs.track(study / "execution_freeze.json", run["execution_freeze_sha256"])
    frozen = inputs.document(study / "execution_freeze.json")
    equal(frozen, {"reconstruction_validation": {"atol": RECONSTRUCTION_ATOL, "rtol": 0,
                  "fields": ["runs.projection_mean", "aba_rows.left_margin", "aba_rows.middle_margin", "aba_rows.right_margin"]}}, tolerance=0)
    inputs.track(ROOT / "results/whole_change/third_state_exposed/execution_freeze.json", frozen["recovery_of_freeze_sha256"])
    inputs.track(study / "manifest.json", run["manifest_sha256"])
    inputs.track(study / "manifest.json", frozen["manifest_sha256"])
    inputs.track(HERE / "third_state_protocol.md", frozen["protocol_sha256"])
    inputs.manifest(frozen["sources"])
    inputs.manifest(frozen["inputs"])
    inputs.manifest(frozen["sources"], study / "source_snapshot")
    inputs.track(evaluation / "artifacts.json", run["artifact_manifest_sha256"])
    artifacts = inputs.document(evaluation / "artifacts.json")
    inputs.manifest(artifacts)
    artifact_files = {str(p.relative_to(ROOT)) for p in evaluation.rglob("*") if p.is_file() and p.name not in ("artifacts.json", "run.json")}
    if artifact_files != set(artifacts):
        raise AssertionError("Output artifact manifest omits or adds files")
    manifest = inputs.document(study / "manifest.json")
    records = manifest["records"]
    coverage(records)
    equal(manifest, {"methods": list(METHODS), "tolerance_seconds": .1, "stable_margin_seconds": .1,
                     "correct_duration_tolerance": 1e-9})
    saved_rows = inputs.document(evaluation / "per_record.json")
    by_key = {(r["id"], r["method"]): r for r in saved_rows}
    expected_keys = {(r["id"], method) for r in records for method in METHODS}
    if len(saved_rows) != 5472 or set(by_key) != expected_keys:
        raise AssertionError("Incomplete or duplicate six-method metrics")
    checked, branches, isolated, structures, contrasts, numerical = [], [], [], [], [], []
    for record in records:
        identity = {key: record[key] for key in IDENTITY}
        folder = evaluation / "predictions" / record["id"]
        arrays = inputs.arrays(ROOT / record["arrays"])
        previous = inputs.document(ROOT / record["previous_evidence"])
        evidence = inputs.document(folder / "observables_before_reference.json")
        paths = inputs.arrays(folder / "paths.npz")
        predictions = {method: inputs.intervals(folder / f"{method}.csv") for method in METHODS}
        for method, source in record["baselines"].items():
            equal(predictions[method], inputs.intervals(ROOT / source), tolerance=0)
        times, original, structure, local_branches, numerical_check = check_actions(arrays, previous, evidence, paths, predictions, record["duration"])
        numerical.append({"id": record["id"], **numerical_check})
        equal(inputs.document(folder / "structural_checks.json"), structure, tolerance=0)
        structures.append({"id": record["id"], **structure})
        branches.extend({**identity, **row} for row in local_branches)
        reference = inputs.intervals(ROOT / record["reference"])
        equal(inputs.intervals(folder / "reference.csv"), reference, tolerance=0)
        metrics = {method: evaluate_intervals(reference, prediction, record["duration"], tolerance=.1, stable_margin=.1)
                   for method, prediction in predictions.items()}
        equal(inputs.document(folder / "metrics.json"), metrics)
        for key in metrics[NEW[0]]:
            if key.startswith("boundary_") or key.startswith("stable_"):
                equal(metrics[NEW[0]][key], metrics[NEW[1]][key], f"equal timing outcomes/{key}", tolerance=0)
        original_metric = metrics["joint_model"]
        for method, metric in metrics.items():
            row = {**identity, "method": method, **metric, "original": original_metric, **comparison(original_metric, metric)}
            equal(by_key[record["id"], method], row)
            checked.append(row)
            if method in NEW and (metric["stable_switches"] > original_metric["stable_switches"] or metric["boundary_matches"] > original_metric["boundary_matches"]):
                raise AssertionError("Subset output increased timing-only count")
        local = check_isolated(times, original, local_branches, reference, record["duration"], metrics,
                               inputs.document(folder / "isolated_actions.json"))
        isolated.extend({**identity, **row} for row in local)
        contrasts.append({**identity, **comparison(metrics[NEW[1]], metrics[NEW[0]])})
    equal(inputs.document(evaluation / "structural_checks.json"), structures, tolerance=0)
    equal(inputs.document(evaluation / "isolated_actions.json"), isolated)
    equal(inputs.document(evaluation / "identity_action_contrast.json"), contrasts)
    if len(branches) != 26 or sum(r["c_is_third"] for r in branches) != 4:
        raise AssertionError("The 22 A / 4 third-class branches differ from frozen exposed eligibility")
    for method in METHODS:
        zero = [r for r in checked if r["method"] == method and r["population"] == "idmt_128_exposed" and r["scoreable_seconds"] == 0]
        if len(zero) != 13:
            raise AssertionError("Zero-support IDMT files were lost or changed")
    summaries = group_results(checked)
    summary_index = {(r["scope"], r["group"], r["method"]): r for r in summaries}
    saved_summary = inputs.document(evaluation / "summary.json")
    expected_summary_keys = {key for key in summary_index if key[0] not in ("klangio_performance", "idmt_genre")}
    if len(saved_summary) != len(expected_summary_keys) or {(r["scope"], r["group"], r["method"]) for r in saved_summary} != expected_summary_keys:
        raise AssertionError("Saved population/source summaries omit a fixed group")
    for row in saved_summary:
        expected = summary_index[row["scope"], row["group"], row["method"]]
        fields = ("scope", "group", "method", "files", "source_groups", "zero_support_files", *METRIC_KEYS,
                  "duration_accuracy", "correct_seconds_delta", "stable_switches_delta", "labelled_matches_delta",
                  "timing_matches_delta", "lost_labelled_identities", "lost_timing_identities", "new_labelled_identities",
                  "new_timing_identities", "every_file_preservation", "lower_stable_switch_count",
                  "duration_accuracy_preserved", "labelled_change_recall_preserved", "passes_joint_criterion",
                  "strong_joint_criterion", "controls_per_clip_preservation")
        equal(row, {key: expected[key] for key in fields})
    known_failures = [r for r in checked if r["method"] in NEW and r["population"] in REAL and r["timing_trace"]["lost"]]
    for method in NEW:
        lost = [r for r in known_failures if r["method"] == method]
        if sum(len(r["timing_trace"]["lost"]) for r in lost) != 3 or {r["id"] for r in lost} != {"recording_4013_phone", "recording_4013_line"}:
            raise AssertionError("Known C=A Klangio timing failures were not retained")
    costs = inputs.document(evaluation / "costs.json")
    if len(costs) != 912 or [r["id"] for r in costs] != [r["id"] for r in records]:
        raise AssertionError("Cached cost coverage/order changed")
    stage_totals = defaultdict(float)
    for cost, record in zip(costs, records):
        required = {"id", "processing_index", "cache_read_seconds", "decoder_seconds", "structural_validation_seconds",
                    "prediction_write_seconds", "prediction_pass_wall_seconds", "scoring_seconds", "scoring_output_write_seconds"}
        if not required <= cost.keys():
            raise AssertionError("Missing recorded cache experiment cost stage")
        equal(cost["processing_index"], record["processing_index"])
        if set(cost["decoder_seconds"]) != set(NEW):
            raise AssertionError("Missing cached decoder timer")
        for key, value in cost.items():
            if key.endswith("seconds") and isinstance(value, (int, float)):
                if not np.isfinite(value) or value < 0:
                    raise AssertionError("Invalid cached stage timer")
                stage_totals[key] += value
        if any(not np.isfinite(value) or value < 0 for value in cost["decoder_seconds"].values()):
            raise AssertionError("Invalid cached decoder timer")
    decoder_totals = {method: sum(r["decoder_seconds"][method] for r in costs) for method in NEW}
    equal(run, {"records": 912, "method_rows": 5472, "isolated_action_rows": 52, "decoder_seconds": decoder_totals})
    pass_complete = inputs.document(evaluation / "prediction_pass_complete.json")
    equal(pass_complete, {"records": 912, "methods": list(NEW), "elapsed_seconds_including_prevalidation": run["prediction_pass_seconds_including_prevalidation"]})
    if not 0 <= run["prediction_pass_seconds_including_prevalidation"] <= run["command_internal_wall_before_run_write_seconds"]:
        raise AssertionError("Invalid recorded pass timings")
    return {"per_record": checked, "summary": summaries, "branches": branches, "isolated_actions": isolated,
            "branch_summary": branch_summary(isolated),
            "inherited_numerical_equivalence": numerical,
            "structural_checks": structures, "identity_action_contrast": contrasts,
            "known_klangio_failures": known_failures,
            "costs": {"run": run, "decoder_totals_seconds": decoder_totals, "stage_totals_nested_seconds": dict(stage_totals),
                      "interpretation": "Cached evidence only; stage timers are nested and not additional full pipeline runtimes. No fresh neural inference or acoustic extraction is included."},
            "inputs": inputs.hashes,
            "audit": {"records": 912, "method_rows": 5472, "eligible_centres": 26, "third_class_centres": 4, "a_class_centres": 22,
                      "known_klangio_failures_retained": True, "verified_files": len(inputs.hashes),
                      "predictors_called": False, "predictions_persisted": False,
                      "audit_revision": "R2 verification equivalence only; original unused audit script retained by hash",
                      "previous_audit_script_sha256": PREVIOUS_AUDIT_SHA256,
                      "reconstruction_validation_atol": RECONSTRUCTION_ATOL, "reconstruction_validation_rtol": 0,
                      "automatic_confirmation_gate": "Not defined by this mechanism study",
                      "audit_compute_seconds": time.perf_counter() - started}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/whole_change/third_state_exposed_r2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.study = args.study.resolve()
    args.output = args.output.resolve()
    if not (args.study / "evaluation/run.json").is_file():
        parser.error("Completed evaluation/run.json is required; no prediction or evaluation is started")
    if args.output.exists():
        parser.error("Use a new audit output directory")
    result = audit(args.study)
    args.output.mkdir(parents=True)
    summary = result.pop("audit")
    for name, value in result.items():
        save(args.output / f"{name}.json", value)
    hashes = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p)
              for p in sorted(args.output.iterdir()) if p.is_file()}
    save(args.output / "artifacts.json", hashes)
    summary["artifact_manifest_sha256"] = digest(args.output / "artifacts.json")
    save(args.output / "run.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
