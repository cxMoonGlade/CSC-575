"""Post-hoc accounting of fixed OOF predictions; no fitting or decoding."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grouped_identity as study_code

ROOT = study_code.ROOT
CATEGORIES = ("unchanged", "changed_to_projection_argmax", "changed_to_third_argmax")


def aggregate(rows):
    totals = {key: float(sum(r[key] for r in rows)) for key in (
        "support_seconds", "original_correct_seconds", "dual_correct_seconds", "correct_seconds_delta",
        "original_nll_seconds", "dual_nll_seconds", "nll_seconds_delta", "group_mean_ce_delta_contribution")}
    return {"cells": len(rows), "files": len({r["id"] for r in rows}), "groups": len({r["group"] for r in rows}),
        "supported_cells": sum(r["support_seconds"] > 0 for r in rows),
        "zero_support_cells": sum(r["support_seconds"] == 0 for r in rows),
        "mixed_cells": sum(r["supported_classes"] > 1 for r in rows),
        "correct_seconds_improved_cells": sum(r["correct_seconds_delta"] > 0 for r in rows),
        "correct_seconds_harmed_cells": sum(r["correct_seconds_delta"] < 0 for r in rows),
        "correct_seconds_equal_cells": sum(r["correct_seconds_delta"] == 0 for r in rows),
        "gross_correct_seconds_gain": float(sum(max(0., r["correct_seconds_delta"]) for r in rows)),
        "gross_correct_seconds_loss": float(sum(min(0., r["correct_seconds_delta"]) for r in rows)),
        "dual_in_projection_maximum_tie_set_cells": sum(r["dual_is_projection_exact_maximum"] for r in rows),
        "projection_maximum_tie_cells": sum(r["projection_exact_top_count"] > 1 for r in rows),
        "dual_maximum_tie_cells": sum(r["dual_exact_top_count"] > 1 for r in rows), **totals}


def run(study, output):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError("Preserve prior interpretation outputs")
    manifest, marker, _ = study_code.completed_predictions(study)
    completed = study_code.read_json(study / "evaluation_complete.json")
    if completed["status"] != "complete" or completed["prediction_complete_sha256"] != study_code.digest(study / "prediction_complete.json"):
        raise ValueError("Complete fixed evaluation is required")
    study_code.verify(completed["artifacts"])
    frozen = study_code.read_json(study / "freeze.json")
    inputs = {study_code.relative(study / name): study_code.digest(study / name) for name in (
        "manifest.json", "freeze.json", "prediction_complete.json", "evaluation_complete.json", "evaluation/summaries.json")}
    models = {(r["id"], r["method"]): r for r in marker["records"]}
    groups = {g["group"]: g for g in manifest["groups"]}
    valid_groups = {dataset: sum(g["dataset"] == dataset and g["event_support_seconds"] > 0 for g in groups.values())
                    for dataset in ("klangio", "idmt")}
    denominators = {dataset: sum(g["event_support_seconds"] for g in groups.values() if g["dataset"] == dataset)
                    for dataset in valid_groups}
    rows, per_record = [], []
    for record in manifest["records"]:
        if record["role"] != "real_oof":
            continue
        evidence = study_code.read_evidence(ROOT / record["evidence"], record["duration"])
        with np.load(ROOT / record["target"], allow_pickle=False) as archive:
            targets = archive["target_seconds"].copy()
        inputs[record["evidence"]] = frozen["inputs"][record["evidence"]]
        inputs[record["target"]] = frozen["inputs"][record["target"]]
        saved = {}
        for method in ("E_only", "E_plus_P"):
            path = models[record["id"], method]["archive"]
            inputs[path] = marker["artifacts"][path]
            with np.load(ROOT / path, allow_pickle=False) as archive:
                saved[method] = {k: archive[k].copy() for k in ("path", "log_probabilities", "exact_top_counts")}
        if not np.array_equal(saved["E_only"]["path"], evidence["path"]):
            raise ValueError("This explanation requires the observed positive E-only baseline equivalence")
        baseline, dual = saved["E_only"]["path"], saved["E_plus_P"]["path"]
        projection = np.argmax(evidence["projection"], axis=1)
        pmax = evidence["projection"].max(axis=1, keepdims=True)
        pties = np.count_nonzero(evidence["projection"] == pmax, axis=1)
        nll = {m: -np.sum(targets * saved[m]["log_probabilities"], axis=1) for m in saved}
        group = groups[record["fit_group"]]
        group_denominator = group["event_support_seconds"]
        local = []
        ends = np.r_[evidence["times"][1:], record["duration"]] if len(baseline) else []
        for i, (a, b, p) in enumerate(zip(baseline, dual, projection)):
            category = CATEGORIES[0] if a == b else CATEGORIES[1] if b == p else CATEGORIES[2]
            ce_delta = float(nll["E_plus_P"][i] - nll["E_only"][i])
            local.append({"id": record["id"], "dataset": record["dataset"], "population": record["population"],
                "group": record["fit_group"], "fold": record["fold"], "event_index": i,
                "start": float(evidence["times"][i]), "end": float(ends[i]), "category": category,
                "original_label": study_code.LABELS[a], "projection_argmax_label": study_code.LABELS[p],
                "dual_label": study_code.LABELS[b], "support_seconds": float(targets[i].sum()),
                "supported_classes": int(np.count_nonzero(targets[i] > 0)),
                "original_correct_seconds": float(targets[i, a]), "dual_correct_seconds": float(targets[i, b]),
                "correct_seconds_delta": float(targets[i, b] - targets[i, a]),
                "original_nll_seconds": float(nll["E_only"][i]), "dual_nll_seconds": float(nll["E_plus_P"][i]),
                "nll_seconds_delta": ce_delta,
                "group_mean_ce_delta_contribution": ce_delta / group_denominator / valid_groups[record["dataset"]] if group_denominator else 0.,
                "projection_exact_top_count": int(pties[i]), "dual_exact_top_count": int(saved["E_plus_P"]["exact_top_counts"][i]),
                "dual_is_projection_exact_maximum": bool(evidence["projection"][i, b] == pmax[i, 0])})
        rows.extend(local)
        for category in CATEGORIES:
            per_record.append({"id": record["id"], "dataset": record["dataset"], "group": record["fit_group"],
                "category": category, **aggregate([r for r in local if r["category"] == category])})
    published = {(r["name"], r["method"]): r for r in study_code.read_json(study / "evaluation/summaries.json")["rows"] if r["level"] == "dataset"}
    summary, group_rows = [], []
    for dataset in valid_groups:
        local = [r for r in rows if r["dataset"] == dataset]
        total = aggregate(local)
        expected = published[dataset, "E_plus_P"]
        baseline = published[dataset, "E_only"]
        if not np.isclose(total["correct_seconds_delta"], expected["correct_seconds_delta"], atol=1e-8, rtol=0):
            raise ValueError("Cell accounting does not recover published full-output correctness")
        if not np.isclose(total["group_mean_ce_delta_contribution"], expected["group_mean_ce"] - baseline["group_mean_ce"], atol=1e-12, rtol=0):
            raise ValueError("Cell accounting does not recover published group-mean CE contrast")
        if not np.isclose(total["nll_seconds_delta"] / denominators[dataset], expected["duration_ce"] - baseline["duration_ce"], atol=1e-12, rtol=0):
            raise ValueError("Cell accounting does not recover published duration CE contrast")
        for category in CATEGORIES:
            stats = aggregate([r for r in local if r["category"] == category])
            summary.append({"dataset": dataset, "category": category, "effective_groups": valid_groups[dataset],
                "dataset_event_support_seconds": denominators[dataset],
                "duration_ce_delta_contribution": stats["nll_seconds_delta"] / denominators[dataset], **stats})
    for group in sorted(groups):
        local = [r for r in rows if r["group"] == group]
        for category in CATEGORIES:
            group_rows.append({"group": group, "dataset": groups[group]["dataset"], "category": category,
                **aggregate([r for r in local if r["category"] == category])})
    output.mkdir(parents=True)
    cell_path = output / "cells.csv"
    with cell_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for name, payload in (("summary.json", summary), ("per_group.json", group_rows), ("per_record.json", per_record), ("input_hashes.json", inputs)):
        study_code.save(output / name, payload)
    artifacts = {study_code.relative(p): study_code.digest(p) for p in output.iterdir() if p.is_file()}
    study_code.verify(inputs)
    result = {"status": "complete", "scope": "Post-hoc explanatory accounting of already fixed OOF outputs. No fitting, new prediction, selector or parameter search.",
        "categories": list(CATEGORIES), "argmax_convention": "Original NumPy first-index argmax, exact equality; P and dual tie membership is also reported.",
        "correctness": "Full mixed-cell reference seconds, without converting targets to a single label. Gains/losses split at exact zero only for accounting.",
        "ce_contributions": "Category contributions use the same fixed group/duration denominators and sum to published dual-minus-E contrasts. Undefined groups contribute zero to the numerator and are excluded from group-mean denominators.",
        "real_records": len({r["id"] for r in per_record}), "cells": len(rows), "groups": len(groups),
        "effective_groups": valid_groups, "constructed_not_analyzed": 704,
        "source": study_code.relative(Path(__file__)), "source_sha256": study_code.digest(Path(__file__)),
        "artifacts": artifacts, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "internal_seconds_before_run_write": time.perf_counter() - started}
    study_code.save(output / "run.json", result)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=study_code.DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    study = args.study.resolve()
    summary = run(study, args.output.resolve() if args.output else study / "interpretation")
    print(json.dumps(summary, indent=2, allow_nan=False))
