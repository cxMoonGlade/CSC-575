"""Audit fixed whole-episode contradictions and isolated reference effects."""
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
from chordrec.run import read_intervals, save_csv, save_json
from chordrec.strum_metrics import _chord_reference

CONDITIONS = ("inner_below_left", "inner_below_right", "inner_below_both", "absolute_inner_negative")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows, by_performance=False):
    groups = defaultdict(list)
    for row in rows:
        for condition in CONDITIONS:
            if row[condition]:
                key = (row["stratum"], condition)
                if by_performance:
                    key += (row["recording"],)
                groups[key].append(row)
    output = []
    for key, group in sorted(groups.items()):
        result = {"stratum": key[0], "condition": key[1], "episodes": len(group),
                  "performances": len({r["recording"] for r in group})}
        if by_performance:
            result["recording"] = key[2]
        for effect in ("improves", "harms", "neutral"):
            part = [r for r in group if r["isolated_effect"] == effect]
            result[effect + "_episodes"] = len(part)
            result[effect + "_performance_count"] = len({r["recording"] for r in part})
            result[effect + "_seconds"] = sum(abs(r["isolated_correct_seconds_delta"]) for r in part)
        result["original_true_matches_removed"] = sum(r["matched_ends_removed"] for r in group)
        result["episodes_removing_true_matches"] = sum(r["matched_ends_removed"] > 0 for r in group)
        result["median_duration_seconds"] = float(np.median([r["end"] - r["start"] for r in group]))
        result["median_event_count"] = float(np.median([r["event_count"] for r in group]))
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/whole_change/diagnostic/run_rows.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/diagnostic/aba_contradiction")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    with args.input.open() as stream:
        source = [r for r in csv.DictReader(stream) if r["is_aba"] == "True"]
    prepared = []
    for row in source:
        left, centre, right = (float(row[f"projection_{position}_margin"]) for position in ("left", "centre", "right"))
        low_left, low_right = centre < left - 1e-12, centre < right - 1e-12
        prepared.append({"stratum": row["stratum"], "recording": row["recording"], "channel": row["channel"],
                         "run_index": int(row["run_index"]), "start": float(row["start"]), "end": float(row["end"]),
                         "before": row["before"], "after": row["after"], "event_count": int(row["event_count"]),
                         "left_margin": left, "inner_margin": centre, "right_margin": right,
                         "inner_below_left": low_left, "inner_below_right": low_right,
                         "inner_below_both": low_left and low_right,
                         "absolute_inner_negative": centre < -1e-12})
    inputs = {str(args.input.resolve().relative_to(ROOT)): digest(args.input)}
    metrics, references = {}, {}
    for row in prepared:
        stratum, recording, channel = row["stratum"], row["recording"], row["channel"]
        key = (stratum, recording, channel)
        if stratum not in metrics:
            path = ROOT / "results/complementary_evidence" / stratum / "per_recording.json"
            inputs[str(path.relative_to(ROOT))] = digest(path)
            metrics[stratum] = {(r["recording"], r["channel"]): r
                                for r in json.loads(path.read_text()) if r["method"] == "joint_model"}
        metric = metrics[stratum][recording, channel]
        if key not in references:
            path = ROOT / "results/complementary_evidence" / stratum / "predictions" / f"{recording}_{channel}" / "reference.csv"
            inputs[str(path.relative_to(ROOT))] = digest(path)
            references[key] = _chord_reference(read_intervals(path), metric["duration_seconds"])
        durations = {label: sum(max(0, min(row["end"], b) - max(row["start"], a))
                               for a, b, reference in references[key] if reference == label)
                     for label in (row["before"], row["after"])}
        delta = durations[row["before"]] - durations[row["after"]]
        row.update(reference_a_seconds=durations[row["before"]], reference_b_seconds=durations[row["after"]],
                   isolated_correct_seconds_delta=delta,
                   isolated_effect="improves" if delta > 1e-9 else "harms" if delta < -1e-9 else "neutral")
        row["matched_ends_removed"] = sum(any(abs(p["prediction_time"] - t) < 1e-8
                                                 and p["before"] == a and p["after"] == b
                                                 for p in metric["change_pairs"])
                                          for t, a, b in ((row["start"], row["before"], row["after"]),
                                                          (row["end"], row["after"], row["before"])))
    args.output.mkdir(parents=True)
    save_csv(args.output / "episode_rows.csv", prepared)
    save_csv(args.output / "summary.csv", summarize(prepared))
    save_csv(args.output / "performance_summary.csv", summarize(prepared, True))
    protocol = Path(__file__).with_name("aba_contradiction_protocol.json")
    save_json(args.output / "provenance.json", {"script_sha256": digest(Path(__file__)),
                "protocol_sha256": digest(protocol), "inputs": inputs, "episodes": len(prepared),
                "interpretation": "Each effect is for one isolated reference-scored edit; overlapping edits are not combined into predictions."})
    print(json.dumps(summarize(prepared), indent=2))


if __name__ == "__main__":
    main()
