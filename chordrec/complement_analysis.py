"""Verify predictions and summarize the fixed complementary-evidence comparisons."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .evaluate import _normalize
from .onset_analysis import check_close, exact_accuracy
from .regions import merge
from .run import read_intervals, save_csv, save_json
from .strum_metrics import (
    _atoms, _chord_reference, _error_category, _events, _inside,
    evaluate_intervals, pair_complementarity,
)
from .strum_study import ROOT, file_hash

METHODS = ("joint_model", "relative", "absolute", "rolled", "projection_viterbi",
           "simple_viterbi", "learned_projection")
SPLITS = ("original_development", "original_confirmation_exposed",
          "onset_confirmation_exposed", "confirmation")
SEED = 20261204
DRAWS = 10000
DELTA_METRICS = ("duration_accuracy", "stable_switches_per_minute", "change_recall",
                 "change_precision", "change_f1", "boundary_recall", "boundary_f1")
SUM_FIELDS = ("scoreable_seconds", "correct_seconds", "stable_seconds", "stable_switches",
              "change_matches", "change_reference_count", "change_predicted_count",
              "boundary_matches", "boundary_reference_count", "boundary_predicted_count",
              "other_root_seconds", "same_root_wrong_quality_seconds", "chord_to_n_seconds",
              "missing_or_unsupported_seconds")


def safe_ratio(a, b):
    return a / b if b else None


def aggregate(rows):
    result = {key: sum(row[key] for row in rows) for key in SUM_FIELDS}
    result.update(audio_files=len(rows),
                  duration_accuracy=safe_ratio(result["correct_seconds"], result["scoreable_seconds"]),
                  stable_switches_per_minute=safe_ratio(60 * result["stable_switches"], result["stable_seconds"]))
    for prefix in ("change", "boundary"):
        matches, refs, preds = (result[f"{prefix}_{key}"] for key in
                                ("matches", "reference_count", "predicted_count"))
        result.update({f"{prefix}_precision": safe_ratio(matches, preds),
                       f"{prefix}_recall": safe_ratio(matches, refs),
                       f"{prefix}_f1": safe_ratio(2 * matches, refs + preds)})
        errors = [error for row in rows for error in row[f"{prefix}_timing_errors_seconds"]]
        if len(errors) != matches:
            raise ValueError("Timing observations differ from matched-change counts")
        result[f"{prefix}_mae_seconds"] = float(np.mean(np.abs(errors))) if errors else None
        result[f"{prefix}_mean_signed_error_seconds"] = float(np.mean(errors)) if errors else None
    return result


def primary_criterion(baseline, candidate):
    lower_switches = candidate["stable_switches"] < baseline["stable_switches"]
    accuracy_preserved = candidate["correct_seconds"] >= baseline["correct_seconds"] - 1e-9
    recall_preserved = candidate["change_matches"] >= baseline["change_matches"]
    return {"lower_stable_switch_count": lower_switches,
            "duration_accuracy_preserved": accuracy_preserved,
            "labelled_change_recall_preserved": recall_preserved,
            "passes_joint_criterion": lower_switches and accuracy_preserved and recall_preserved,
            "interpretation": "Descriptive criterion; no noninferiority or population inference."}


def deltas(first, second):
    return {f"delta_{key}": second[key] - first[key]
            if second[key] is not None and first[key] is not None else None for key in DELTA_METRICS}


def paired_bootstrap(first, second):
    names = sorted({row["recording"] for row in first})
    a = [aggregate([r for r in first if r["recording"] == name]) for name in names]
    b = [aggregate([r for r in second if r["recording"] == name]) for name in names]
    selection = np.random.default_rng(SEED).integers(0, len(names), (DRAWS, len(names)))
    totals = []
    for group in (a, b):
        totals.append({key: np.asarray([r[key] for r in group])[selection].sum(axis=1)
                       for key in SUM_FIELDS})

    def metrics(values):
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                "duration_accuracy": values["correct_seconds"] / values["scoreable_seconds"],
                "stable_switches_per_minute": 60 * values["stable_switches"] / values["stable_seconds"],
                "change_recall": values["change_matches"] / values["change_reference_count"],
                "change_precision": values["change_matches"] / values["change_predicted_count"],
                "change_f1": 2 * values["change_matches"] / (values["change_reference_count"] + values["change_predicted_count"]),
                "boundary_recall": values["boundary_matches"] / values["boundary_reference_count"],
                "boundary_f1": 2 * values["boundary_matches"] / (values["boundary_reference_count"] + values["boundary_predicted_count"]),
            }
    am, bm = (metrics(value) for value in totals)
    output = {}
    for key in DELTA_METRICS:
        difference = bm[key] - am[key]
        finite = difference[np.isfinite(difference)]
        output[key] = {"lower_95": float(np.quantile(finite, .025)) if len(finite) else None,
                       "upper_95": float(np.quantile(finite, .975)) if len(finite) else None,
                       "finite_draws": len(finite)}
    return {"seed": SEED, "draws": DRAWS, "performances": len(names),
            "unit": "Performance, retaining both paired channels; pooled metric recomputed per draw.",
            "interpretation": "Descriptive intervals; filename groups do not establish performer independence.",
            "delta_intervals": output}


def matched_changes(first, second, identity):
    def keyed(rows):
        result = {(round(p["reference_time"], 9), p["before"], p["after"]): p for p in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate matched reference change")
        return result
    a, b = keyed(first["change_pairs"]), keyed(second["change_pairs"])
    rows = []
    for key in sorted(a.keys() | b.keys()):
        pa, pb = a.get(key), b.get(key)
        rows.append({**identity, "status": "common" if pa and pb else "lost" if pa else "gained",
                     "reference_time": key[0], "before": key[1], "after": key[2],
                     "baseline_prediction_time": pa["prediction_time"] if pa else None,
                     "candidate_prediction_time": pb["prediction_time"] if pb else None,
                     "baseline_error_seconds": pa["prediction_time"] - pa["reference_time"] if pa else None,
                     "candidate_error_seconds": pb["prediction_time"] - pb["reference_time"] if pb else None})
    common = [r for r in rows if r["status"] == "common"]
    summary = {"common_matched_changes": len(common),
               "lost_matched_changes": len(a.keys() - b.keys()),
               "gained_matched_changes": len(b.keys() - a.keys()),
               "common_baseline_absolute_error_sum_seconds": sum(abs(r["baseline_error_seconds"]) for r in common),
               "common_candidate_absolute_error_sum_seconds": sum(abs(r["candidate_error_seconds"]) for r in common),
               "common_equal_timestamps": sum(abs(r["baseline_prediction_time"] - r["candidate_prediction_time"]) <= 1e-9 for r in common)}
    return summary, rows


def event_category(event, metrics, reference):
    time, before, after = event
    if any(abs(p["prediction_time"] - time) <= 1e-9 and p["before"] == before and p["after"] == after
           for p in metrics["change_pairs"]):
        return "true_matched"
    stable = [(a + .1, b - .1) for a, b, _ in reference if b - a > .2]
    if _inside(time, stable):
        return "stable_false"
    if _inside(time, merge([(a, b) for a, b, _ in reference])):
        return "unmatched_nonstable"
    return "outside_reference"


def exact_transitions(baseline, candidate, a_metrics, b_metrics, reference, duration, identity):
    first, second = _events(_normalize(baseline, duration)), _events(_normalize(candidate, duration))
    remaining, rows = set(range(len(second))), []
    for event in first:
        match = next((j for j in sorted(remaining) if abs(event[0] - second[j][0]) <= 1e-9
                      and event[1:] == second[j][1:]), None)
        if match is not None:
            remaining.remove(match)
        rows.append({**identity, "status": "retained" if match is not None else "removed",
                     "time": event[0], "before": event[1], "after": event[2],
                     "baseline_category": event_category(event, a_metrics, reference),
                     "candidate_category": event_category(second[match], b_metrics, reference) if match is not None else None})
    for j in sorted(remaining):
        event = second[j]
        rows.append({**identity, "status": "added", "time": event[0], "before": event[1], "after": event[2],
                     "baseline_category": None, "candidate_category": event_category(event, b_metrics, reference)})
    counts = Counter(row["status"] for row in rows)
    summary = {f"transitions_{key}": counts[key] for key in ("retained", "removed", "added")}
    for status, category_field in (("removed", "baseline_category"), ("added", "candidate_category")):
        for category in ("true_matched", "stable_false", "unmatched_nonstable", "outside_reference"):
            summary[f"transitions_{status}_{category}"] = sum(r["status"] == status and r[category_field] == category for r in rows)
    if counts["retained"] + counts["removed"] != len(first) or counts["retained"] + counts["added"] != len(second):
        raise AssertionError("Transition accounting failed")
    return summary, rows


def error_changes(reference, baseline, candidate, duration, identity):
    reference = _chord_reference(reference, duration)
    first, second = _normalize(baseline, duration), _normalize(candidate, duration)
    rows = []
    for start, end, label, (a, b) in _atoms(reference, first, second):
        if a == b:
            continue
        kind = "introduced" if a == label else "corrected" if b == label else "changed_wrong_label"
        rows.append({**identity, "kind": kind, "start": start, "end": end, "seconds": end - start,
                     "reference": label, "baseline_label": a, "candidate_label": b,
                     "baseline_error": _error_category(label, a), "candidate_error": _error_category(label, b)})
    summary = {f"{kind}_seconds": sum(r["seconds"] for r in rows if r["kind"] == kind)
               for kind in ("introduced", "corrected", "changed_wrong_label")}
    for category in ("other_root", "same_root_wrong_quality", "chord_to_n", "missing_or_unsupported"):
        summary[f"introduced_{category}_seconds"] = sum(r["seconds"] for r in rows
                                                        if r["kind"] == "introduced" and r["candidate_error"] == category)
    return summary, rows


def verify_split(directory):
    saved = json.loads((directory / "per_recording.json").read_text())
    indexed, predictions, references, hashes = {}, {}, {}, {}
    for row in saved:
        identity = (row["recording"], row["channel"], row["method"])
        if identity in indexed or row["method"] not in METHODS:
            raise ValueError(f"Duplicate or unexpected result: {identity}")
        if row["id"] != f"{row['recording']}_{row['channel']}":
            raise ValueError("Audio ID differs from recording and channel")
        folder = directory / "predictions" / row["id"]
        rp, pp = folder / "reference.csv", folder / f"{row['method']}.csv"
        ref, pred = read_intervals(rp), read_intervals(pp)
        for path in (rp, pp):
            hashes[str(path.relative_to(directory))] = file_hash(path)
        measured = evaluate_intervals(ref, pred, row["duration_seconds"])
        for key, value in measured.items():
            check_close(value, row[key], f"{identity}/{key}")
        support, correct = exact_accuracy(ref, pred)
        check_close(support, measured["scoreable_seconds"], "Independent support integration")
        check_close(correct, measured["correct_seconds"], "Independent correct-time integration")
        if not pred or abs(pred[0][0]) > 1e-9 or abs(pred[-1][1] - row["duration_seconds"]) > 1e-9:
            raise ValueError("Predictions do not cover the complete recording")
        if any(b <= a for a, b, _ in pred) or any(abs(a[1] - b[0]) > 1e-9 for a, b in zip(pred, pred[1:])):
            raise ValueError("Predictions contain invalid or noncontiguous intervals")
        indexed[identity] = {**measured, "recording": row["recording"], "channel": row["channel"],
                             "method": row["method"], "id": row["id"]}
        predictions[identity] = pred
        references[identity[:2]] = ref
    recordings = sorted({key[0] for key in indexed})
    expected = {(name, channel, method) for name in recordings for channel in ("phone", "line") for method in METHODS}
    if not recordings or set(indexed) != expected:
        raise ValueError("Expected all seven methods and both paired channels for every performance")
    hashes["per_recording.json"] = file_hash(directory / "per_recording.json")
    return indexed, predictions, references, hashes


def analyze(study, split):
    directory = study / split
    indexed, predictions, references, hashes = verify_split(directory)
    summary = []
    for method in METHODS:
        for channel in ("pooled", "phone", "line"):
            rows = [r for r in indexed.values() if r["method"] == method and
                    (channel == "pooled" or r["channel"] == channel)]
            summary.append({"split": split, "method": method, "channel": channel, **aggregate(rows)})
    case_rows, real_rows, transition_rows, error_rows, paired_rows = [], [], [], [], []
    comparisons = []
    for method in METHODS[1:]:
        first = [r for r in indexed.values() if r["method"] == "joint_model"]
        second = [r for r in indexed.values() if r["method"] == method]
        for (recording, channel), reference in sorted(references.items()):
            a, b = indexed[recording, channel, "joint_model"], indexed[recording, channel, method]
            baseline, candidate = predictions[recording, channel, "joint_model"], predictions[recording, channel, method]
            identity = {"split": split, "recording": recording, "channel": channel, "method": method}
            real, real_detail = matched_changes(a, b, identity)
            transitions, transition_detail = exact_transitions(baseline, candidate, a, b,
                _chord_reference(reference, a["duration_seconds"]), a["duration_seconds"], identity)
            errors, error_detail = error_changes(reference, baseline, candidate, a["duration_seconds"], identity)
            overlap = pair_complementarity(reference, baseline, candidate, a["duration_seconds"])
            check_close(errors["corrected_seconds"] - errors["introduced_seconds"],
                        b["correct_seconds"] - a["correct_seconds"], "Paired error accounting")
            case_rows.append({**identity, **deltas(a, b), "delta_stable_switches": b["stable_switches"] - a["stable_switches"],
                              **real, **transitions, **errors, "both_wrong_seconds": overlap["both_wrong_seconds"]})
            real_rows.extend(real_detail)
            transition_rows.extend(transition_detail)
            error_rows.extend(error_detail)
        for recording in sorted({r["recording"] for r in first}):
            a = aggregate([r for r in first if r["recording"] == recording])
            b = aggregate([r for r in second if r["recording"] == recording])
            paired_rows.append({"split": split, "recording": recording, "method": method, **deltas(a, b),
                                "baseline_accuracy": a["duration_accuracy"], "candidate_accuracy": b["duration_accuracy"],
                                "delta_stable_switches": b["stable_switches"] - a["stable_switches"],
                                "delta_matched_changes": b["change_matches"] - a["change_matches"],
                                **primary_criterion(a, b)})
        a, b = aggregate(first), aggregate(second)
        cases = [r for r in case_rows if r["method"] == method]
        total_fields = [key for key in cases[0] if key.startswith(("transitions_", "common_", "lost_", "gained_", "introduced_"))
                        or key in ("corrected_seconds", "changed_wrong_label_seconds", "both_wrong_seconds")]
        accounting = {key: sum(row[key] for row in cases) for key in total_fields}
        common = accounting["common_matched_changes"]
        accounting["common_baseline_mae_seconds"] = safe_ratio(accounting["common_baseline_absolute_error_sum_seconds"], common)
        accounting["common_candidate_mae_seconds"] = safe_ratio(accounting["common_candidate_absolute_error_sum_seconds"], common)
        comparisons.append({"baseline": "joint_model", "candidate": method, "baseline_metrics": a,
                            "candidate_metrics": b, **deltas(a, b), **primary_criterion(a, b),
                            "event_and_error_accounting": accounting,
                            "paired_bootstrap": paired_bootstrap(first, second)})
    save_csv(directory / "analysis_summary.csv", summary)
    save_csv(directory / "paired_performances.csv", paired_rows)
    save_csv(directory / "case_comparisons.csv", case_rows)
    save_csv(directory / "matched_change_comparisons.csv", real_rows)
    save_csv(directory / "exact_transition_comparisons.csv", transition_rows)
    save_csv(directory / "error_changes.csv", error_rows)
    save_json(directory / "analysis.json", {
        "split": split, "evidence_role": "New method confirmation" if split == "confirmation" else "Exposed design evidence",
        "primary_candidate": "relative", "comparisons": comparisons,
        "transition_policy": "Exact ordered labels and timestamps within 1e-9 s; includes N transitions and unscoreable audio, with categories retained.",
        "real_change_policy": "One-to-one matches within 100 ms with correct ordered labels; lost/gained refer to reference events, not total count differences.",
        "error_policy": "Introduced means the joint model was correct and the candidate is wrong; interval rows retain labels and error types.",
    })
    save_json(directory / "analysis_verification.json", {
        "audio_files": len(references), "performances": len(references) // 2, "methods": list(METHODS),
        "checked_metric_rows": len(indexed), "all_saved_metrics_recomputed": True,
        "accuracy_independently_integrated": True, "paired_error_accounting_verified": True,
        "prediction_and_reference_hashes": hashes,
        "analysis_sha256": file_hash(__file__),
    })
    primary = comparisons[0]
    print(json.dumps({"split": split, "primary_criterion": primary["passes_joint_criterion"],
                      **{key: primary[key] for key in ("delta_duration_accuracy", "delta_change_recall", "delta_stable_switches_per_minute")}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/complementary_evidence")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, required=True)
    args = parser.parse_args()
    for split in args.splits:
        analyze(args.study, split)


if __name__ == "__main__":
    main()
