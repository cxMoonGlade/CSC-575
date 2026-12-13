"""Summarize paired recordings and common matched changes after comparison."""
from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np

from .run import read_intervals, save_csv, save_json
from .strum_metrics import pair_complementarity
from .strum_study import ROOT, pooled_metrics


def common_boundaries(first, second):
    def indexed(rows):
        return {(r["recording"], r["channel"], p["reference_time"], p["before"], p["after"]):
                p["prediction_time"] - p["reference_time"]
                for r in rows for p in r["change_pairs"]}
    a, b = indexed(first), indexed(second)
    common = sorted(a.keys() & b.keys())
    delta_a = np.array([a[key] for key in common])
    delta_b = np.array([b[key] for key in common])
    return {"matched_by_both": len(common), "only_first_matched": len(a.keys() - b.keys()),
            "only_second_matched": len(b.keys() - a.keys()),
            "first_mae_seconds": float(np.mean(abs(delta_a))) if common else None,
            "second_mae_seconds": float(np.mean(abs(delta_b))) if common else None,
            "first_bias_seconds": float(np.mean(delta_a)) if common else None,
            "second_bias_seconds": float(np.mean(delta_b)) if common else None,
            "first_closer": int(np.sum(abs(delta_a) < abs(delta_b) - 1e-12)),
            "second_closer": int(np.sum(abs(delta_b) < abs(delta_a) - 1e-12))}


def bootstrap_accuracy(first, second, repetitions=10000, seed=20261204):
    """Resample performances, keeping paired channels in the same draw."""
    grouped = defaultdict(lambda: np.zeros(3))
    for row in first:
        grouped[row["recording"]][0] += row["correct_seconds"]
        grouped[row["recording"]][2] += row["scoreable_seconds"]
    second_support = defaultdict(float)
    for row in second:
        grouped[row["recording"]][1] += row["correct_seconds"]
        second_support[row["recording"]] += row["scoreable_seconds"]
    for key, values in grouped.items():
        if abs(values[2] - second_support[key]) > 1e-8:
            raise ValueError("Comparison methods have different reference support")
    values = np.array([grouped[key] for key in sorted(grouped)])
    draws = np.random.default_rng(seed).integers(0, len(values), size=(repetitions, len(values)))
    totals = values[draws].sum(axis=1)
    differences = (totals[:, 1] - totals[:, 0]) / totals[:, 2]
    return {"performances": len(values), "resamples": repetitions, "seed": seed,
            "accuracy_delta": float((values[:, 1].sum() - values[:, 0].sum()) / values[:, 2].sum()),
            "percentile_2_5": float(np.quantile(differences, 0.025)),
            "percentile_97_5": float(np.quantile(differences, 0.975)),
            "interpretation": "Descriptive performance-resampling interval; paired channels stay together. Performer independence has not been established."}


def analyse(directory):
    rows = json.loads((directory / "per_recording.json").read_text())
    for row in json.loads((directory / "hybrid_per_recording.json").read_text()):
        row["method"] = "hybrid_" + row["method"]
        rows.append(row)
    names = ("projection_viterbi", "onset_segments", "joint_model", "hybrid_joint_calibrated", "hybrid_librosa_calibrated")
    by_method = {name: [row for row in rows if row["method"] == name] for name in names}
    comparisons = []
    for first, second in (("projection_viterbi", "hybrid_joint_calibrated"),
                          ("hybrid_librosa_calibrated", "hybrid_joint_calibrated"),
                          ("joint_model", "hybrid_joint_calibrated")):
        a, b = by_method[first], by_method[second]
        aggregate_a, aggregate_b = pooled_metrics(a), pooled_metrics(b)
        pair_rows = []
        for recording in sorted({row["recording"] for row in a}):
            x = pooled_metrics([row for row in a if row["recording"] == recording])
            y = pooled_metrics([row for row in b if row["recording"] == recording])
            pair_rows.append({"recording": recording,
                "accuracy_delta": y["duration_accuracy"] - x["duration_accuracy"],
                "stable_rate_delta": y["stable_switches_per_minute"] - x["stable_switches_per_minute"],
                "labelled_recall_delta": y["change_recall"] - x["change_recall"]})
        comparisons.append({"first": first, "second": second, "first_metrics": aggregate_a,
            "second_metrics": aggregate_b, "common_boundaries": common_boundaries(a, b),
            "accuracy_resampling": bootstrap_accuracy(a, b), "paired_performances": pair_rows,
            "performances_improved_accuracy": sum(row["accuracy_delta"] > 1e-12 for row in pair_rows),
            "performances_worsened_accuracy": sum(row["accuracy_delta"] < -1e-12 for row in pair_rows)})
    complements = []
    for first, second in itertools.combinations(names[:4], 2):
        totals = defaultdict(float)
        for row in by_method[first]:
            folder = directory / "predictions" / f"{row['recording']}_{row['channel']}"
            result = pair_complementarity(read_intervals(folder / "reference.csv"),
                read_intervals(folder / f"{first}.csv"), read_intervals(folder / f"{second}.csv"), row["duration_seconds"])
            for key in ("both_correct_seconds", "only_a_correct_seconds", "only_b_correct_seconds", "both_wrong_seconds", "scoreable_seconds"):
                totals[key] += result[key]
        oracle = (totals["both_correct_seconds"] + totals["only_a_correct_seconds"] + totals["only_b_correct_seconds"])
        best = totals["both_correct_seconds"] + max(totals["only_a_correct_seconds"], totals["only_b_correct_seconds"])
        complements.append({"first": first, "second": second, **totals,
            "reference_selected_accuracy": oracle / totals["scoreable_seconds"],
            "gain_over_best_pooled_label_accuracy": (oracle - best) / totals["scoreable_seconds"]})
    save_json(directory / "analysis.json", {"comparisons": comparisons, "complementarity": complements})
    flattened = [{"first": row["first"], "second": row["second"], **pair}
                 for row in comparisons for pair in row["paired_performances"]]
    save_csv(directory / "paired_performances.csv", flattened)
    for comparison in comparisons:
        print(directory.name, comparison["first"], "to", comparison["second"],
              comparison["accuracy_resampling"], comparison["common_boundaries"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/strumming_comparison")
    parser.add_argument("--splits", nargs="+", default=["development", "confirmation"])
    args = parser.parse_args()
    for split in args.splits:
        analyse(args.results / split)


if __name__ == "__main__":
    main()
