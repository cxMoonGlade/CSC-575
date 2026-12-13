"""Regroup completed context observations without changing scores or predictions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "results/whole_change/overlap_context"
EPS = 1e-9  # The frozen annotation's numerical zero convention.


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "q1_median_q3": np.quantile(values, [.25, .5, .75], method="linear").tolist()
            if len(values) else None}


def difference_description(values):
    values = np.asarray(values, dtype=float)
    return {"greater_count": int(np.sum(values > EPS)), "less_count": int(np.sum(values < -EPS)),
            "numerical_equal_count": int(np.sum(abs(values) <= EPS)),
            "positive_seconds": float(values[values > 0].sum()),
            "negative_seconds": float(values[values < 0].sum())}


def third_group(rows):
    positive = [r for r in rows if r["t_z"] > 0]
    novel = [r for r in positive if r["t_a"] == 0 and r["t_b"] == 0]
    supported = [r for r in rows if r["target_support_seconds"] > 0]
    result = {"events": len(rows), "records": len({r["id"] for r in rows}),
              "effect_counts": {k: sum(r["effect"] == k for r in rows) for k in
                                ("beneficial", "harmful", "both_wrong", "equal_supported", "unsupported")},
              "z_positive_support_events": len(positive),
              "z_zero_on_supported_cells": sum(r["t_z"] == 0 for r in supported),
              "unsupported_cells": len(rows) - len(supported),
              "z_positive_with_both_original_supports_zero": len(novel),
              "z_support_seconds": sum(r["t_z"] for r in rows),
              "target_support_seconds": sum(r["target_support_seconds"] for r in rows),
              "z_positive_support_seconds": quantiles([r["t_z"] for r in positive]),
              "z_coverage_fraction_among_supported_cells": quantiles([r["t_z"] / r["target_support_seconds"] for r in supported]),
              "z_minus_E_coverage": difference_description([r["t_z"] - r["t_a"] for r in rows]),
              "z_minus_P_coverage": difference_description([r["t_z"] - r["t_b"] for r in rows]),
              "z_minus_larger_original_coverage": difference_description([r["t_z"] - max(r["t_a"], r["t_b"]) for r in rows]),
              "original_labelled_match_events": sum(r["labelled_match"] for r in rows),
              "original_timing_match_events": sum(r["timing_match"] for r in rows),
              "original_stable_switch_events": sum(r["stable_switch"] for r in rows)}
    if result["z_positive_support_events"] + result["z_zero_on_supported_cells"] + result["unsupported_cells"] != len(rows):
        raise ValueError("Third-state support partition does not cover its observations")
    return result


def regroup(rows, fixed, manifest):
    third, third_sources, contrasts, concentration = [], [], [], []
    for dataset in ("klangio", "idmt"):
        all_groups = sorted({r["source_group"] for r in manifest["records"] if r["dataset"] == dataset})
        for support in ("all", "core"):
            population = [r for r in rows if r["dataset"] == dataset and (support == "all" or r["core"])]
            for disagree in (False, True):
                relation = "third" if disagree else "third_from_agreement"
                selected = [r for r in population if r["source_disagreement"] == disagree and r["choice_relation"] == relation]
                groups = defaultdict(list)
                for row in selected:
                    groups[row["source_group"]].append(row)
                group_rows = []
                for group in all_groups:
                    row = {"dataset": dataset, "support": support, "source_disagreement": disagree,
                           "source_group": group, **third_group(groups[group])}
                    third_sources.append(row)
                    group_rows.append(row)
                sizes = sorted(((r["source_group"], r["events"]) for r in group_rows if r["events"]),
                               key=lambda v: (-v[1], v[0]))
                new_support = sorted(((r["source_group"], r["z_positive_with_both_original_supports_zero"])
                                      for r in group_rows if r["z_positive_with_both_original_supports_zero"]),
                                     key=lambda v: (-v[1], v[0]))
                third.append({"dataset": dataset, "support": support, "source_disagreement": disagree,
                              "all_source_groups": len(all_groups), "groups_with_this_relation": len(sizes),
                              "groups_with_positive_z_support": sum(r["z_positive_support_events"] > 0 for r in group_rows),
                              "groups_with_z_support_both_original_zero": len(new_support),
                              "complete_group_counts_descending": sizes,
                              "complete_new_support_group_counts_descending": new_support,
                              **third_group(selected)})
            for choice in ("keep_E", "support_P"):
                saved = next(r for r in fixed["rows"] if r["level"] == "dataset" and r["dataset"] == dataset
                             and r["support"] == support and r["source_disagreement"] and r["choice_relation"] == choice)
                subset = [r for r in population if r["source_disagreement"] and r["choice_relation"] == choice]
                actual = Counter(r["effect"] for r in subset)
                if len(subset) != saved["events"] or any(actual[k] != v for k, v in saved["effect_counts"].items()):
                    raise ValueError("Regrouped observations disagree with the fixed summary")
                contrasts.append(saved)
            saved_groups = [r for r in fixed["group_rows"] if r["dataset"] == dataset and r["support"] == support
                            and r["source_disagreement"] and r["choice_relation"] == "support_P"]
            concentration.append({"dataset": dataset, "support": support, "all_source_groups": len(all_groups),
                "groups_with_support_P_relation": len(saved_groups),
                "groups_with_beneficial": sum(r["effect_counts"]["beneficial"] > 0 for r in saved_groups),
                "groups_with_harmful": sum(r["effect_counts"]["harmful"] > 0 for r in saved_groups),
                "groups_with_both": sum(r["effect_counts"]["beneficial"] > 0 and r["effect_counts"]["harmful"] > 0 for r in saved_groups),
                "groups_without_directional_effect": sum(r["effect_counts"]["beneficial"] + r["effect_counts"]["harmful"] == 0 for r in saved_groups),
                "complete_source_rows": saved_groups})
    return {"counts": {"records": len(manifest["records"]), "events": len(rows),
                        "zero_support_records_inherited": sum(r["zero_reference_support_inherited"] for r in manifest["records"])},
            "cutpoints": fixed["cutpoints"], "geometry_coverage": fixed["coverage"],
            "support_P_and_keep_E": contrasts, "support_P_source_concentration": concentration,
            "fixed_margin_tables": [r for r in fixed["rows"] if r["level"] == "margin_cell"],
            "fixed_original_edge_tables": [r for r in fixed["rows"] if r["level"] == "original_edge"],
            "third_state_support": third, "third_state_complete_source_groups": third_sources,
            "interpretation_limits": [
                "Positive t_z denotes reference overlap seconds; mixed cells are not converted to one true chord.",
                "Differences compare isolated event-cell support only. No alternate prediction path or full-output metric is generated.",
                "Group ordering describes concentration and does not select or exclude any source.",
                "All/core and margin cuts are the frozen strata. Coarse margin cells do not eliminate continuous-margin or source confounding.",
                "The original sources are exposed; these regroupings are post-execution interpretation, not fresh confirmation."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    study = args.study.resolve()
    output = args.output.resolve() if args.output else study / "interpretation"
    if output.exists():
        raise FileExistsError("Keep the original interpretation run")
    inputs, read_seconds = {}, 0.
    def document(path, expected=None):
        nonlocal read_seconds
        tick = time.perf_counter()
        data = path.read_bytes()
        actual = sha(data)
        if expected is not None and actual != expected:
            raise ValueError(f"Saved artifact changed: {relative(path)}")
        inputs[relative(path)] = actual
        value = json.loads(data)
        read_seconds += time.perf_counter() - tick
        return value
    frozen = document(study / "freeze.json")
    manifest = document(study / "manifest.json", frozen["manifest_sha256"])
    complete = document(study / "annotation_complete.json")
    if complete["records"] != len(manifest["records"]) or complete["new_prediction_paths"] or complete["learner_fitted"]:
        raise ValueError("The original annotation is not complete")
    expected = {relative(study / "annotations" / (r["id"] + ".json")) for r in manifest["records"]}
    expected.add(relative(study / "annotations/summaries.json"))
    if set(complete["artifacts"]) != expected:
        raise ValueError("The completed annotation inventory differs")
    fixed = document(study / "annotations/summaries.json", complete["artifacts"][relative(study / "annotations/summaries.json")])
    rows = []
    for record in manifest["records"]:
        path = study / "annotations" / (record["id"] + ".json")
        local = document(path, complete["artifacts"][relative(path)])
        if (len(local) != record["event_count"] or any(r["id"] != record["id"] or r["event_index"] != j
                                                     for j, r in enumerate(local))):
            raise ValueError("Annotated record coverage differs")
        rows.extend(local)
    if len(rows) != complete["events"]:
        raise ValueError("Complete event count differs")
    tick = time.perf_counter()
    summary = regroup(rows, fixed, manifest)
    regroup_seconds = time.perf_counter() - tick
    inputs[relative(__file__)] = sha(Path(__file__).read_bytes())
    output.mkdir(parents=True)
    tick = time.perf_counter()
    save(output / "summary.json", summary)
    save(output / "input_hashes.json", inputs)
    artifacts = {relative(output / name): sha((output / name).read_bytes()) for name in ("summary.json", "input_hashes.json")}
    output_seconds = time.perf_counter() - tick
    run = {"schema": "overlap_context_interpretation_v1", "status": "complete",
           "records": len(manifest["records"]), "events": len(rows), "inputs_read_and_bound": len(inputs),
           "artifacts": artifacts, "read_parse_hash_seconds": read_seconds, "regroup_seconds": regroup_seconds,
           "output_write_hash_seconds": output_seconds, "internal_seconds_before_run_write": time.perf_counter() - started,
           "python": sys.version, "numpy_version": np.__version__, "new_model_calls": 0, "new_predictions": False,
           "new_features_or_cutpoints": False, "prior_preview_cost": "unmeasured",
           "cost_scope": "This formal regrouping only. Input checks are limited to the frozen manifest and consumed completed annotation artifacts; no full historical inventory rehash. External GNU time includes startup/final publication. Earlier interactive previews and the full research history are not included."}
    save(output / "run.json", run)
    print(json.dumps({"status": "complete", "records": run["records"], "events": run["events"],
                      "seconds_before_run_write": run["internal_seconds_before_run_write"]}))


if __name__ == "__main__":
    main()
