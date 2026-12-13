"""Regroup completed fixed n17 tables without new predictions or signal extraction."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "results/whole_change/overlap_anchor"
KNOWN_CONTEXT_GROUPS = ("recording_4005", "recording_4013", "recording_4025", "recording_4027", "recording_4028")
STRATUM = ("dataset", "view", "role", "P_relation")
COUNT_FIELDS = ("events", "runs", "records", "source_groups", "cell_seconds", "reference_support_seconds",
                "ref_A_seconds", "ref_nonA_seconds", "stable_support_seconds", "stable_A_seconds", "stable_nonA_seconds",
                "unsupported_seconds", "nonstable_supported_seconds", "alternate_events", "alternate_cell_seconds",
                "alternate_event_coverage", "alternate_cell_coverage", "strict_flip_events", "mixed_cells", "zero_support_cells")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def ratio(a, b):
    return a / b if b else None


def summary(row):
    result = {key: row[key] for key in COUNT_FIELDS}
    result.update(nonA_fraction_of_supported_seconds=ratio(row["ref_nonA_seconds"], row["reference_support_seconds"]),
                  stable_nonA_fraction_of_stable_supported_seconds=ratio(row["stable_nonA_seconds"], row["stable_support_seconds"]),
                  unsupported_fraction_of_cell_seconds=ratio(row["unsupported_seconds"], row["cell_seconds"]))
    if "distributions" in row:
        result["original_margin_and_alternate_rank_distributions"] = row["distributions"]
    return result


def quartiles(values):
    return np.quantile(values, [.25, .5, .75], method="linear").tolist() if values else None


def summarize_group_contrasts(groups):
    output = []
    for dataset in ("idmt", "klangio"):
        for view in ("all", "core"):
            for role in ("anchor", "middle"):
                subset = [g for g in groups if (g["dataset"], g["view"], g["role"]) == (dataset, view, role)]
                for relation in ("same_argmax", "different_argmax"):
                    strata, differences, inner_differences = [], [], []
                    for group in subset:
                        same = next(r for r in group["categories"] if r["P_relation"] == relation and r["alt_status"] == "same")
                        flip = next(r for r in group["categories"] if r["P_relation"] == relation and r["alt_status"] == "flip_original_below_top")
                        fractions = [ratio(row["ref_nonA_seconds"], row["reference_support_seconds"]) for row in (same, flip)]
                        inner = [ratio(row["stable_nonA_seconds"], row["stable_support_seconds"]) for row in (same, flip)]
                        delta = fractions[1] - fractions[0] if all(x is not None for x in fractions) else None
                        inner_delta = inner[1] - inner[0] if all(x is not None for x in inner) else None
                        if delta is not None:
                            differences.append(delta)
                        if inner_delta is not None:
                            inner_differences.append(inner_delta)
                        strata.append({"source_group": group["source_group"], "same_events": same["events"], "strict_flip_events": flip["events"],
                                       "same": summary(same), "strict_flip": summary(flip),
                                       "nonA_fraction_difference_flip_minus_same": delta,
                                       "stable_nonA_fraction_difference_flip_minus_same": inner_delta})
                    def signs(values):
                        return {"defined_groups": len(values), "positive": sum(x > 0 for x in values),
                                "negative": sum(x < 0 for x in values), "exact_zero": sum(x == 0 for x in values),
                                "quartiles": quartiles(values)}
                    total_flip_events = sum(g["strict_flip_events"] for g in strata)
                    total_flip_support = sum(g["strict_flip"]["reference_support_seconds"] for g in strata)
                    total_flip_nonA = sum(g["strict_flip"]["ref_nonA_seconds"] for g in strata)
                    ranked = sorted(strata, key=lambda g: (-g["strict_flip_events"], g["source_group"]))
                    composition = [{"source_group": g["source_group"], "events": g["strict_flip_events"],
                                    "event_share": ratio(g["strict_flip_events"], total_flip_events),
                                    "support_seconds": g["strict_flip"]["reference_support_seconds"],
                                    "nonA_seconds": g["strict_flip"]["ref_nonA_seconds"],
                                    "supported_second_share": ratio(g["strict_flip"]["reference_support_seconds"], total_flip_support),
                                    "nonA_second_share": ratio(g["strict_flip"]["ref_nonA_seconds"], total_flip_nonA)} for g in ranked]
                    known = [g for g in strata if g["source_group"] in KNOWN_CONTEXT_GROUPS]
                    output.append({"dataset": dataset, "view": view, "role": role, "P_relation": relation,
                                   "inventory_groups": len(subset), "groups_with_strict_flip_events": sum(g["strict_flip_events"] > 0 for g in strata),
                                   "within_group_supported_contrast": signs(differences), "within_group_stable_contrast": signs(inner_differences),
                                   "all_source_group_rows": strata, "strict_flip_source_composition": composition,
                                   "previously_named_Klangio_context_groups": {
                                       "definition": list(KNOWN_CONTEXT_GROUPS),
                                       "events": sum(g["strict_flip_events"] for g in known), "total_events": total_flip_events,
                                       "nonA_seconds": sum(g["strict_flip"]["ref_nonA_seconds"] for g in known),
                                       "total_nonA_seconds": total_flip_nonA,
                                       "interpretation": "Previously identified cases, reported for concentration only; none excluded or used to choose a rule."}})
    return output


def summarize_actions(actions):
    cases = []
    for case in actions:
        old = case["original_action"]
        row = {key: case[key] for key in ("id", "dataset", "population", "source_group", "run_index", "operation", "in_primary_natural_scope", "flags")}
        row.update(original_a=old["a"], original_b=old["b"], original_c=old["c"],
                   original_correct_seconds_delta=old["correct_seconds_delta"], original_stable_switches_delta=old["stable_switches_delta"],
                   old_labelled_reference_ids_lost=old["labelled_trace"]["lost"], old_timing_reference_ids_lost=old["timing_trace"]["lost"],
                   roles={name: {key: case["roles"][name][key] for key in ("run_index", "state", "start", "end")} for name in ("left", "middle", "right")})
        for name in row["roles"]:
            row["roles"][name]["views"] = {
                view: {"total": summary(case["roles"][name]["views"][view]["total"]),
                       "categories": [{"P_relation": cat["P_relation"], "alt_status": cat["alt_status"], **summary(cat)}
                                      for cat in case["roles"][name]["views"][view]["categories"]]}
                for view in ("all", "core")}
        cases.append(row)
    inventory = []
    for dataset in sorted({r["dataset"] for r in cases}):
        for operation in sorted({r["operation"] for r in cases if r["dataset"] == dataset}):
            selected = [r for r in cases if (r["dataset"], r["operation"]) == (dataset, operation)]
            inventory.append({"dataset": dataset, "operation": operation, "cases": len(selected),
                              "source_groups": len({r["source_group"] for r in selected}), "records": len({r["id"] for r in selected}),
                              "duration_effects": dict(Counter(r["flags"]["duration_effect"] for r in selected)),
                              "failed_preservation_cases": sum(not r["flags"]["preserved_duration_and_old_identities"] for r in selected),
                              "previous_strong_criterion_cases": sum(r["flags"]["isolated_strong_criterion"] for r in selected),
                              "labelled_identities_lost": sum(r["flags"]["labelled_identities_lost"] for r in selected),
                              "timing_identities_lost": sum(r["flags"]["timing_identities_lost"] for r in selected),
                              "correct_seconds_delta": sum(r["original_correct_seconds_delta"] for r in selected),
                              "stable_switches_delta": sum(r["original_stable_switches_delta"] for r in selected)})
    return cases, inventory


def run(study, output):
    started = time.perf_counter()
    study, output = Path(study).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve previous interpretation outputs")
    marker_path, summary_path = study / "annotation_complete.json", study / "annotations/summaries.json"
    tick = time.perf_counter()
    marker_sha = digest(marker_path)
    marker = read(marker_path)
    summary_sha = digest(summary_path)
    if marker["artifacts"].get(relative(summary_path)) != summary_sha:
        raise ValueError("Fixed summary bytes differ from completed annotation ledger")
    if (marker["records"], marker["natural_records"], marker["natural_events"], marker["old_full_state_cases"], marker["primary_rows"]) != (419, 418, 38567, 37, 64):
        raise ValueError("Fixed completed inventory differs")
    if marker["new_prediction_paths"] or marker["learner_fitted"] or marker["veto_evaluated"]:
        raise ValueError("Unexpected experiment scope")
    input_hash_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    fixed = read(summary_path)
    if (len(fixed["rows"]), len(fixed["group_rows"]), len(fixed["action_rows"])) != (64, 580, 37):
        raise ValueError("Fixed table coverage differs")
    input_parse_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    primary = [{**{key: row[key] for key in (*STRATUM, "alt_status")}, **summary(row)} for row in fixed["rows"]]
    cases, action_inventory = summarize_actions(fixed["action_rows"])
    result = {"schema": "overlap_anchor_interpretation_v1", "scope": "Post hoc descriptive regrouping of all predeclared n17 tables; no new signal, score, selector, prediction, cutoff or model.",
              "primary_64_rows": primary, "source_group_16_contrasts_from_all_580_rows": summarize_group_contrasts(fixed["group_rows"]),
              "complete_inventory": fixed["inventory"], "old_37_actions": cases, "old_action_inventory": action_inventory,
              "supplementary_records": fixed["supplementary_records"],
              "interpretation_limits": [
                  "Non-A proportions divide supported seconds, not event counts; mixed cells retain their fractional support.",
                  "Stable-inner proportions use the inherited trimmed reference, not an independent ground truth.",
                  "Primary anchors and middles are unique within a role but can overlap; action L/M/R rows are occurrences and may share runs.",
                  "Source groups preserve paired channels/tempi/instruments; valid-group contrasts are descriptive, not independent randomized effects.",
                  "Missing and zero support remain undefined, never correct agreement. All zero-event category rows and source groups remain.",
                  "Original E/P margin and alternate-rank distributions do not identify an incremental effect after conditioning on margins.",
                  "Old action consequences remain those of the frozen full-state method; no hypothetical context veto is evaluated.",
                  "The source/reference concern in 4013 remains unresolved; no labels or cases are changed.",
                  "Margin quartiles and rank quartiles are inherited fixed tables, not rescanned bins or thresholds."]}
    regroup_seconds = time.perf_counter() - tick
    output.mkdir(parents=True)
    tick = time.perf_counter()
    save(output / "summary.json", result)
    output_write_seconds = time.perf_counter() - tick
    inputs = {relative(marker_path): marker_sha, relative(summary_path): summary_sha}
    save(output / "input_hashes.json", inputs)
    save(output / "run.json", {"status": "complete", "script": relative(__file__), "script_sha256": digest(__file__),
        "inputs": inputs, "input_ledger": relative(marker_path), "input_freeze_sha256_from_marker": marker["freeze_sha256"],
        "output_sha256": {"summary.json": digest(output / "summary.json"), "input_hashes.json": digest(output / "input_hashes.json")},
        "coverage": {"primary_rows": len(primary), "group_rows_consumed": len(fixed["group_rows"]), "old_action_cases": len(cases),
                     "all_ABA_role_rows_in_input": len(fixed["aba_role_rows"]), "annotation_records_individually_reread": 0},
        "costs_nested": {"input_hash_and_marker_read_seconds": input_hash_seconds, "summary_parse_seconds": input_parse_seconds,
                         "formal_regroup_seconds": regroup_seconds, "summary_write_seconds": output_write_seconds},
        "internal_seconds_before_run_write": time.perf_counter() - started,
        "cost_scope": "This formal regrouping only. Earlier exploratory table reads were not timed; this is not complete research analysis cost. External GNU time includes startup/final output. No historical input inventory was rehashed.",
        "numpy_version": np.__version__, "python": sys.version})
    print(json.dumps({"primary_rows": len(primary), "group_rows": len(fixed["group_rows"]), "actions": len(cases)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT / "interpretation")
    args = parser.parse_args()
    run(args.study, args.output)
