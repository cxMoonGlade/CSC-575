"""Regroup saved continuation-study diagnostics without new predictions."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/whole_change/continued_source"
OUTPUT = STUDY / "interpretation"
RELATIONS = ("all", "repeat", "quality_change", "root_plus5")
CONDITIONS = ("retain", "at_remove", "early_remove")
CONTRASTS = (("retain", "at_remove"), ("at_remove", "early_remove"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def counts(values):
    return dict(sorted(Counter(values).items()))


def distribution(values):
    values = sorted(values)
    return ({"n": len(values), "min": values[0], "median": statistics.median(values), "max": values[-1]}
            if values else None)


def concentration(rows):
    return {"rows": len(rows), "unique_pairs": len({r["pair_id"] for r in rows}),
            "unique_old_sources": len({r["old_source"] for r in rows}),
            "unique_new_sources": len({r["new_source"] for r in rows}),
            "by_family_instrument": counts(r["fingering"] + " | " + r["instrument"] for r in rows),
            "by_new_source": counts(r["new_source"] for r in rows),
            "pair_ids": sorted(r["pair_id"] for r in rows)}


def main():
    started = time.perf_counter()
    paths = {name: STUDY / "evaluation" / (name + ".json") for name in
             ("summaries", "per_clip", "diagnostics", "paired_diagnostics", "paired_metrics")}
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    diag, pairs, metrics = (data[k] for k in ("diagnostics", "paired_diagnostics", "paired_metrics"))
    assert (len(diag), len(pairs), len(metrics), len(data["per_clip"])) == (768, 512, 1536, 2304)
    by = {(r["pair_id"], r["condition"]): r for r in diag}
    assert len(by) == len(diag)
    analysis = {
        "scope": "Post-execution regrouping of saved fields; no feature extraction, inference, fitting or new output decisions.",
        "definitions": {
            "native_common_match": "Both conditions have a saved matched new_event_time; missing cases remain in separate counts.",
            "correctness": "Saved comparison with the new source label, not a test of an available-input selector.",
            "contrasts": "Existing paired deltas are right minus left; no subtraction of contrasts to isolate a pure effect.",
            "exact_equality": "Use stored label and tuning equality, without a new threshold.",
            "concentration": "Count every member of each stated category; no case selection for an exception rule.",
            "dependence": "Directed pairs reuse sources and two fingering families; no independent-clip inference."},
        "conditions": [], "diagnostic_contrasts": [], "metric_contrasts": [],
        "error_concentration": [], "native_error_records": [], "changed_cases": [],
        "identity_change_records": [r for r in metrics if any(r[k] for k in
                                    ("change_old_lost", "change_new_gained", "boundary_old_lost", "boundary_new_gained"))]}
    for relation in RELATIONS:
        for condition in CONDITIONS:
            rows = [r for r in diag if r["condition"] == condition and (relation == "all" or r["relation"] == relation)]
            matched = [r for r in rows if r["new_event_time"] is not None]
            row = {"relation": relation, "condition": condition, "n": len(rows), "native_new_matches": len(matched)}
            for name in ("native_correctness", "oracle_correctness", "native_E_attribution", "native_P_attribution", "oracle_E_attribution", "oracle_P_attribution"):
                row[name] = counts(r[name] for r in rows)
            row.update(
                native_E_oracle_E_same_common=sum(r["native_E"] == r["oracle_E"] for r in matched),
                native_E_correct_oracle_E_wrong_common=sum(r["native_E"] == r["new_label"] and r["oracle_E"] != r["new_label"] for r in matched),
                native_E_wrong_oracle_E_correct_common=sum(r["native_E"] != r["new_label"] and r["oracle_E"] == r["new_label"] for r in matched),
                native_event_delay_seconds=distribution(r["new_event_time"] - 2 for r in matched),
                full_window_frames=distribution(len(r["oracle_P_frame_indices"]) for r in rows))
            analysis["conditions"].append(row)
    for condition in CONDITIONS:
        rows = [r for r in diag if r["condition"] == condition]
        for category, selected in (
                ("native_E_wrong_P_correct", [r for r in rows if r["native_correctness"] == "P_only_correct"]),
                ("oracle_E_wrong_P_correct", [r for r in rows if r["oracle_correctness"] == "P_only_correct"]),
                ("native_missing", [r for r in rows if r["native_correctness"] == "missing_event"])):
            analysis["error_concentration"].append({"condition": condition, "category": category, **concentration(selected)})
        analysis["native_error_records"].extend(
            {key: r[key] for key in ("id", "pair_id", "condition", "relation", "instrument", "fingering", "old_source", "new_source",
                                     "old_label", "new_label", "native_E", "native_P", "new_event_time")}
            for r in rows if r["native_correctness"] == "P_only_correct")
    for left, right in CONTRASTS:
        for relation in RELATIONS:
            ps = [r for r in pairs if r["left"] == left and (relation == "all" or r["relation"] == relation)]
            common = [r for r in ps if all(t is not None for t in r["new_event_time"])]
            row = {"left": left, "right": right, "relation": relation, "n": len(ps),
                   "native_matches": counts(("matched" if r["new_event_time"][0] is not None else "missing") + " -> " +
                                            ("matched" if r["new_event_time"][1] is not None else "missing") for r in ps),
                   "native_transitions": counts(" -> ".join(r["native_transition"]) for r in ps),
                   "native_common_transitions": counts(" -> ".join(r["native_transition"]) for r in common),
                   "oracle_transitions": counts(" -> ".join(r["oracle_transition"]) for r in ps),
                   "native_E_label_changed_common": sum(r["native_E"][0] != r["native_E"][1] for r in common),
                   "native_P_label_changed_common": sum(r["native_P"][0] != r["native_P"][1] for r in common),
                   "oracle_E_label_changed": sum(r["oracle_E"][0] != r["oracle_E"][1] for r in ps),
                   "oracle_P_label_changed": sum(r["oracle_P"][0] != r["oracle_P"][1] for r in ps),
                   "native_time_right_minus_left_common": distribution(r["new_event_time"][1] - r["new_event_time"][0] for r in common),
                   "oracle_E_score_max_abs_difference": distribution(r["oracle_E_max_abs_difference"] for r in ps),
                   "oracle_P_score_max_abs_difference": distribution(r["oracle_P_max_abs_difference"] for r in ps if r["oracle_P_max_abs_difference"] is not None)}
            for status, selected in (("same", [r for r in ps if r["tuning"][0] == r["tuning"][1]]),
                                     ("different", [r for r in ps if r["tuning"][0] != r["tuning"][1]])):
                row["tuning_" + status] = {"n": len(selected), "P_scores_exactly_equal": sum(r["oracle_P_max_abs_difference"] == 0 for r in selected),
                                           "P_max_abs_difference": distribution(r["oracle_P_max_abs_difference"] for r in selected if r["oracle_P_max_abs_difference"] is not None)}
            for label in ("native_E_attribution", "native_P_attribution", "oracle_E_attribution", "oracle_P_attribution"):
                row[label + "_transitions"] = counts(by[r["pair_id"], left][label] + " -> " + by[r["pair_id"], right][label] for r in ps)
            analysis["diagnostic_contrasts"].append(row)
            for method in ("joint_model", "raw_P", "projection_viterbi"):
                ms = [r for r in metrics if r["left"] == left and r["method"] == method and (relation == "all" or r["relation"] == relation)]
                sums = {k: sum(r[k] for r in ms) for k in ("delta_correct_seconds", "delta_post_correct_seconds", "delta_stable_switches",
                                                          "delta_post_stable_switches", "delta_change_matches", "delta_boundary_matches")}
                losses = {k: sum(len(r[k]) for r in ms) for k in ("change_old_lost", "change_new_gained", "boundary_old_lost", "boundary_new_gained")}
                analysis["metric_contrasts"].append({"left": left, "right": right, "relation": relation, "method": method, "n": len(ms), **sums, **losses})
        analysis["changed_cases"].extend(
            {**r, "old_label": by[r["pair_id"], left]["old_label"], "new_label": by[r["pair_id"], left]["new_label"]}
            for r in pairs if r["left"] == left and
            (r["native_transition"][0] != r["native_transition"][1] or r["oracle_E"][0] != r["oracle_E"][1]))
    OUTPUT.mkdir(exist_ok=False)
    save(OUTPUT / "analysis.json", analysis)
    prior = ROOT / "results/whole_change/continued_source_interpretation/analysis.json"
    run = {"input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in paths.values()},
           "source_sha256": digest(__file__), "python": sys.version,
           "wall_seconds": time.perf_counter() - started,
           "outputs": {"analysis.json": digest(OUTPUT / "analysis.json")},
           "new_features_or_inference": False,
           "prior_inline_regrouping_preserved": {"path": str(prior.relative_to(ROOT)), "sha256": digest(prior)},
           "cost_scope": "This regrouping only; prior inline regrouping separately reports its wall time; process timer is external."}
    save(OUTPUT / "run.json", run)
    print(json.dumps({"analysis": str(OUTPUT / "analysis.json"), "wall_seconds": run["wall_seconds"]}))


if __name__ == "__main__":
    main()
