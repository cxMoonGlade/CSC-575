"""Describe observable and reference-audited anchor reliability for all ABA runs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS
from chordrec.run import read_intervals, save_csv, save_json
from chordrec.strum_metrics import _chord_reference

EPS = 1e-12
METRICS = ("left_neural_top_two_mean", "middle_neural_top_two_mean", "right_neural_top_two_mean",
           "left_neural_mean_a_minus_b", "middle_neural_mean_a_minus_b", "right_neural_mean_a_minus_b",
           "left_projection_a_minus_b", "middle_projection_a_minus_b", "right_projection_a_minus_b",
           "left_event_count", "middle_event_count", "right_event_count",
           "left_reference_a_fraction", "right_reference_a_fraction")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_data(saved, duration):
    path, times = saved["path_joint_model"], saved["times"]
    starts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    ends = np.r_[times[1:], duration]
    runs = []
    for lo, hi in zip(starts[:-1], starts[1:]):
        weights = ends[lo:hi] - times[lo:hi]
        runs.append({"lo": int(lo), "hi": int(hi), "start": float(times[lo]), "end": float(ends[hi - 1]),
                     "state": int(path[lo]), "projection": np.average(saved["projection"][lo:hi], axis=0, weights=weights),
                     "neural": saved["neural"][lo:hi]})
    return runs


def describe(run, a, b, prefix):
    p, n = run["projection"], run["neural"]
    sorted_neural = np.sort(n, axis=1)
    confidence = sorted_neural[:, -1] - sorted_neural[:, -2]
    top = int(np.argmax(p))
    values = {"start": run["start"], "end": run["end"], "event_count": len(n),
              "projection_top1": LABELS[top], "projection_top1_is_a": top == a,
              "projection_a": float(p[a]), "projection_b": float(p[b]),
              "projection_a_minus_b": float(p[a] - p[b]),
              "projection_a_rank": 1 + int(np.sum(p > p[a] + EPS)),
              "projection_b_rank": 1 + int(np.sum(p > p[b] + EPS)),
              "projection_a_top_gap": float(p[top] - p[a]),
              "projection_a_is_comax": bool(p[top] - p[a] <= EPS),
              "neural_mean_a": float(n[:, a].mean()), "neural_mean_b": float(n[:, b].mean()),
              "neural_sum_a": float(n[:, a].sum()), "neural_sum_b": float(n[:, b].sum()),
              "neural_mean_a_minus_b": float((n[:, a] - n[:, b]).mean()),
              "neural_top_two_mean": float(confidence.mean()), "neural_top_two_min": float(confidence.min()),
              "neural_top_two_median": float(np.median(confidence)),
              "neural_argmax_a_events": int(np.sum(np.argmax(n, axis=1) == a)),
              "neural_argmax_b_events": int(np.sum(np.argmax(n, axis=1) == b))}
    return {prefix + "_" + key: value for key, value in values.items()}


def reference_at(reference, time):
    return next((label for start, end, label in reference if start <= time < end), None)


def correct_seconds(reference, start, end, label):
    return sum(max(0, min(end, b) - max(start, a)) for a, b, target in reference if target == label)


def reference_details(reference, start, end, a, prefix):
    support = sum(max(0, min(end, y) - max(start, x)) for x, y, _ in reference)
    correct = correct_seconds(reference, start, end, a)
    return {prefix + "_reference_midpoint_label": reference_at(reference, (start + end) / 2),
            prefix + "_reference_supported_seconds": support,
            prefix + "_reference_a_correct_seconds": correct,
            prefix + "_reference_a_fraction": correct / support if support else None}


def populations(rows):
    return (("all_aba", rows), ("both_flank_candidates", [r for r in rows if r["both_flank_candidate"]]))


def summary(rows, grouping, per_performance=False, distributions=False):
    output = []
    for population, population_rows in populations(rows):
        grouped = defaultdict(list)
        for row in population_rows:
            key = (row["stratum"], row[grouping])
            if per_performance:
                key += (row["recording"],)
            if distributions:
                key += (row["isolated_effect"],)
            grouped[key].append(row)
        if grouping == "observable_anchor_agreement" and not per_performance and not distributions:
            for stratum in {r["stratum"] for r in rows}:
                for agreement in ("both_agree", "disagree"):
                    grouped[stratum, agreement]
        for key, part in sorted(grouped.items()):
            result = {"population": population, "stratum": key[0], grouping: key[1],
                      "episodes": len(part), "performance_count": len({r["recording"] for r in part})}
            if per_performance:
                result["recording"] = key[2]
            if distributions:
                result["effect"] = key[-1]
            for effect in ("improves", "harms", "neutral"):
                subset = [r for r in part if r["isolated_effect"] == effect]
                result[effect + "_episodes"] = len(subset)
                result[effect + "_seconds"] = sum(abs(r["isolated_correct_seconds_delta"]) for r in subset)
            result["matched_ends_removed"] = sum(r["matched_ends_removed"] for r in part)
            if distributions:
                for metric in METRICS:
                    values = [r[metric] for r in part if r[metric] is not None]
                    for name, q in (("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1)):
                        result[metric + "_" + name] = float(np.quantile(values, q)) if values else None
            output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/diagnostic/anchor_reliability")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh diagnostic directory")
    source_path = ROOT / "results/whole_change/diagnostic/aba_contradiction/episode_rows.csv"
    with source_path.open() as stream:
        source_rows = list(csv.DictReader(stream))
    inputs = {str(source_path.relative_to(ROOT)): digest(source_path)}
    prepared, cache, references, metrics = [], {}, {}, {}
    for source in source_rows:
        stratum, recording, channel = source["stratum"], source["recording"], source["channel"]
        key = (stratum, recording, channel)
        folder = ROOT / "results/complementary_evidence" / stratum / "predictions" / f"{recording}_{channel}"
        if key not in cache:
            evidence_path = folder / "evidence.npz"
            joint_path = folder / "joint_model.csv"
            duration = read_intervals(joint_path)[-1][1]
            with np.load(evidence_path, allow_pickle=False) as archive:
                saved = {name: archive[name] for name in archive.files}
            cache[key] = run_data(saved, duration)
            for path in (evidence_path, joint_path):
                inputs[str(path.relative_to(ROOT))] = digest(path)
        runs, i = cache[key], int(source["run_index"])
        left, middle, right = runs[i - 1:i + 2]
        a, b = left["state"], middle["state"]
        if right["state"] != a or LABELS[a] != source["before"] or LABELS[b] != source["after"]:
            raise ValueError("Saved episode does not match the original neural runs")
        row = {"stratum": stratum, "recording": recording, "channel": channel, "run_index": i,
               "a": LABELS[a], "b": LABELS[b], "both_flank_candidate": source["inner_below_both"] == "True"}
        for role, run in (("left", left), ("middle", middle), ("right", right)):
            row.update(describe(run, a, b, role))
        both = row["left_projection_top1_is_a"] and row["right_projection_top1_is_a"]
        row["observable_anchor_agreement"] = "both_agree" if both else "disagree"
        row["observable_agreement_sides"] = ("both" if both else "left_only" if row["left_projection_top1_is_a"]
                                              else "right_only" if row["right_projection_top1_is_a"] else "neither")
        prepared.append(row)
    # Reference annotations enter only after every observable group is fixed.
    for row in prepared:
        stratum, recording, channel = row["stratum"], row["recording"], row["channel"]
        key = (stratum, recording, channel)
        if stratum not in metrics:
            path = ROOT / "results/complementary_evidence" / stratum / "per_recording.json"
            inputs[str(path.relative_to(ROOT))] = digest(path)
            metrics[stratum] = {(r["recording"], r["channel"]): r for r in json.loads(path.read_text()) if r["method"] == "joint_model"}
        metric = metrics[stratum][recording, channel]
        if key not in references:
            path = ROOT / "results/complementary_evidence" / stratum / "predictions" / f"{recording}_{channel}" / "reference.csv"
            inputs[str(path.relative_to(ROOT))] = digest(path)
            references[key] = _chord_reference(read_intervals(path), metric["duration_seconds"])
        reference = references[key]
        for role in ("left", "right"):
            row.update(reference_details(reference, row[role + "_start"], row[role + "_end"], row["a"], role))
        lm, rm = row["left_reference_midpoint_label"], row["right_reference_midpoint_label"]
        lc, rc = lm == row["a"], rm == row["a"]
        row["truth_anchor_midpoints"] = ("unscoreable" if lm is None or rm is None else "both_a" if lc and rc
                                         else "left_a" if lc else "right_a" if rc else "neither_a")
        a_seconds = correct_seconds(reference, row["middle_start"], row["middle_end"], row["a"])
        b_seconds = correct_seconds(reference, row["middle_start"], row["middle_end"], row["b"])
        delta = a_seconds - b_seconds
        row.update(middle_reference_a_seconds=a_seconds, middle_reference_b_seconds=b_seconds,
                   isolated_correct_seconds_delta=delta,
                   isolated_effect="improves" if delta > 1e-9 else "harms" if delta < -1e-9 else "neutral")
        row["matched_ends_removed"] = sum(any(abs(p["prediction_time"] - t) < 1e-8 and p["before"] == a and p["after"] == b
                                                for p in metric["change_pairs"])
                                           for t, a, b in ((row["middle_start"], row["a"], row["b"]),
                                                           (row["middle_end"], row["b"], row["a"])))
        row["observable_truth_cross"] = row["observable_anchor_agreement"] + "/" + row["truth_anchor_midpoints"]
    if len(prepared) != 397 or sum(r["both_flank_candidate"] for r in prepared) != 58:
        raise AssertionError("Population differs from the fixed diagnostic")
    args.output.mkdir(parents=True)
    save_csv(args.output / "episode_rows.csv", prepared)
    save_csv(args.output / "observable_summary.csv", summary(prepared, "observable_anchor_agreement"))
    save_csv(args.output / "truth_summary.csv", summary(prepared, "truth_anchor_midpoints"))
    save_csv(args.output / "cross_summary.csv", summary(prepared, "observable_truth_cross"))
    save_csv(args.output / "performance_summary.csv", summary(prepared, "observable_anchor_agreement", per_performance=True))
    save_csv(args.output / "confidence_distributions.csv", summary(prepared, "observable_anchor_agreement", distributions=True))
    protocol = Path(__file__).with_name("anchor_reliability_protocol.json")
    save_json(args.output / "provenance.json", {"script_sha256": digest(Path(__file__)), "protocol_sha256": digest(protocol),
                "inputs": inputs, "all_aba_count": 397, "both_flank_candidate_count": 58,
                "scope": "Exposed failure decomposition only; observable groups fixed before reference audit; no revised selector or predictions."})
    print(json.dumps(summary(prepared, "observable_anchor_agreement"), indent=2))


if __name__ == "__main__":
    main()
