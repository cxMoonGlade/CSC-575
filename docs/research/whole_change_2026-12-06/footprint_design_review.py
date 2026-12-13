"""Describe source and duration overlap among existing ABA categories only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CATEGORIES = ("false_excursion", "true_excursion", "other_excursion")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(values):
    array = np.asarray(values, dtype=float)
    return {"count": len(array), "minimum": float(array.min()),
            "q25": float(np.quantile(array, .25, method="linear")),
            "median": float(np.median(array)), "q75": float(np.quantile(array, .75, method="linear")),
            "maximum": float(array.max())}


def check_frame_support(inputs):
    directory = ROOT / "results/whole_change/frame_support_real"
    protocol_path = ROOT / "docs/research/whole_change_2026-12-06/frame_support_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    for path, expected in protocol["input_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Footprint input hash changed: {path}")
    files = [protocol_path, directory / "run_support.csv", directory / "summary.json",
             directory / "observables_before_categories.json", directory / "audit.json"]
    inputs.update({str(path.relative_to(ROOT)): digest(path) for path in files})
    with (directory / "run_support.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    unclassified = json.loads((directory / "observables_before_categories.json").read_text())
    assert len(rows) == len(unclassified) == 1191
    assert not any("excursion_category" in row or "transition_category" in row for row in unclassified)
    half = protocol["n_fft"] / (2 * protocol["sample_rate"])
    hop = protocol["hop"] / protocol["sample_rate"]
    eps = protocol["boundary_tolerance_seconds"]
    maximum_fraction_error = 0.0
    for row in rows:
        start, end = float(row["start"]), float(row["end"])
        count = max(0, math.floor((end - half + eps) / hop)
                    - max(0, math.ceil((start + half - eps) / hop)) + 1)
        assert count == int(row["complete_internal_windows"])
        # Any complete nominal STFT window is much wider than its midpoint
        # cell, so that cell contributes exactly one hop in these recordings.
        error = abs(count * hop / (end - start) - float(row["complete_internal_weight_fraction"]))
        maximum_fraction_error = max(maximum_fraction_error, error)
        assert error < 1e-10
    triplets = {}
    for category in CATEGORIES:
        grouped = {}
        for row in rows:
            if row["excursion_category"] == category:
                key = (row["stratum"], row["recording"], row["channel"], row["episode_run_index"])
                grouped.setdefault(key, {})[row["position"]] = int(row["complete_internal_windows"])
        assert all(set(value) == {"left", "middle", "right"} for value in grouped.values())
        triplets[category] = {"episodes": len(grouped), "all_three_runs_have_complete_window":
                             sum(all(n > 0 for n in value.values()) for value in grouped.values())}
    for summary in json.loads((directory / "summary.json").read_text()):
        selected = [r for r in rows if r["position"] == summary["position"]
                    and (summary["category"] == "all" or r["excursion_category"] == summary["category"])]
        assert summary["run_instances"] == len(selected)
        assert summary["no_complete_internal_window"] == sum(int(r["complete_internal_windows"]) == 0 for r in selected)
        assert abs(summary["median_complete_internal_weight_fraction"]
                   - np.median([float(r["complete_internal_weight_fraction"]) for r in selected])) < 1e-12
        assert abs(summary["pooled_complete_internal_weight_fraction"]
                   - sum(float(r["complete_internal_cell_seconds"]) for r in selected)
                   / sum(float(r["total_cell_seconds"]) for r in selected)) < 1e-12
    reported = json.loads((directory / "audit.json").read_text())
    return {"run_instances_independently_checked": len(rows), "frozen_input_hashes_checked": len(protocol["input_sha256"]),
            "formula": "Integer ceil/floor bounds on the fixed frame grid; complete midpoint cells each contribute one hop.",
            "maximum_fraction_difference": maximum_fraction_error, "triplets": triplets,
            "reported_24_score_reconstruction_error": reported["maximum_24_score_error"],
            "reported_original_margin_error": reported["maximum_original_margin_error"],
            "scope": "Counts, time-weight fractions and category summaries independently checked. The companion mean-reconstruction code was read; its recorded maximum errors are quoted, not a second acoustic recomputation."}


def main(output):
    if output.exists():
        raise FileExistsError(output)
    path = ROOT / "results/whole_change/diagnostic/run_rows.csv"
    with path.open() as stream:
        selected = [r for r in csv.DictReader(stream) if r["is_aba"] == "True"]
    if len(selected) != 397:
        raise ValueError("The review expects all 397 existing ABA rows")
    inputs = {str(path.relative_to(ROOT)): digest(path)}
    intervals, rows = {}, []
    for row in selected:
        file_id = f"{row['stratum']}/{row['recording']}_{row['channel']}"
        if file_id not in intervals:
            prediction = ROOT / "results/complementary_evidence" / row["stratum"] / "predictions" / f"{row['recording']}_{row['channel']}" / "joint_model.csv"
            inputs[str(prediction.relative_to(ROOT))] = digest(prediction)
            with prediction.open() as stream:
                intervals[file_id] = [(float(r["start"]), float(r["end"]), r["label"])
                                      for r in csv.DictReader(stream) if r["label"] != "N"]
        index = int(row["run_index"])
        left, centre, right = intervals[file_id][index - 1:index + 2]
        if (centre[:2] != (float(row["start"]), float(row["end"]))
                or left[2] != right[2] or left[2] != row["before"] or centre[2] != row["after"]):
            raise ValueError("Saved run index or triple differs")
        rows.append({"stratum": row["stratum"], "recording": row["recording"], "channel": row["channel"],
                     "file_id": file_id, "run_index": index, "before": row["before"], "after": row["after"],
                     "left": list(left), "centre": list(centre), "right": list(right),
                     "left_seconds": left[1] - left[0], "centre_seconds": centre[1] - centre[0],
                     "right_seconds": right[1] - right[0], "event_count": int(row["event_count"]),
                     "category": row["excursion_category"]})
    summaries, sets = {}, {}
    for category in CATEGORIES:
        part = [r for r in rows if r["category"] == category]
        recordings, files = {r["recording"] for r in part}, {r["file_id"] for r in part}
        sets[category] = {"recordings": recordings, "files": files}
        summaries[category] = {
            "episodes": len(part), "recording_count": len(recordings), "file_count": len(files),
            "recordings": sorted(recordings), "files": sorted(files),
            "recording_episode_counts": dict(sorted(Counter(r["recording"] for r in part).items())),
            "file_episode_counts": dict(sorted(Counter(r["file_id"] for r in part).items())),
            "channel_counts": dict(Counter(r["channel"] for r in part)),
            "durations_seconds": {name: distribution([r[name + "_seconds"] for r in part])
                                  for name in ("left", "centre", "right")},
            "centre_event_counts": distribution([r["event_count"] for r in part]),
        }
    overlaps = []
    for first, second in itertools.combinations(CATEGORIES, 2):
        a, b = summaries[first]["durations_seconds"]["centre"], summaries[second]["durations_seconds"]["centre"]
        lower, upper = max(a["minimum"], b["minimum"]), min(a["maximum"], b["maximum"])
        common_recordings = sets[first]["recordings"] & sets[second]["recordings"]
        common_files = sets[first]["files"] & sets[second]["files"]
        overlaps.append({"categories": [first, second], "recording_intersection": sorted(common_recordings),
                         "file_intersection": sorted(common_files),
                         "duration_range_intersection_seconds": [lower, upper] if lower <= upper else None,
                         "episodes_inside_shared_duration_range": {
                             c: sum(lower <= r["centre_seconds"] <= upper for r in rows if r["category"] == c)
                             for c in (first, second)},
                         "episodes_in_shared_recordings": {
                             c: sum(r["recording"] in common_recordings for r in rows if r["category"] == c)
                             for c in (first, second)},
                         "episodes_in_shared_files": {
                             c: sum(r["file_id"] in common_files for r in rows if r["category"] == c)
                             for c in (first, second)}})
    shared = sets["false_excursion"]["files"] & sets["true_excursion"]["files"]
    within_file = []
    for file_id in sorted(shared):
        part = [r for r in rows if r["file_id"] == file_id and r["category"] in ("false_excursion", "true_excursion")]
        pairs = {c: {(r["before"], r["after"]) for r in part if r["category"] == c}
                 for c in ("false_excursion", "true_excursion")}
        common_pairs = pairs["false_excursion"] & pairs["true_excursion"]
        within_file.append({"file_id": file_id, "shared_predicted_label_pairs": [list(p) for p in sorted(common_pairs)],
                            "all_true_false_episodes_in_file": part})
    footprint_check = check_frame_support(inputs)
    result = {
        "scope": "Read-only metadata review of all 397 previously classified ABA episodes; no acoustic feature values, distances, predictors or thresholds evaluated.",
        "input_sha256": inputs, "source_sha256": {str(Path(__file__).relative_to(ROOT)): digest(__file__)},
        "episode_count": len(rows), "recording_count": len({r["recording"] for r in rows}),
        "file_count": len(intervals), "categories": summaries, "pairwise_overlap": overlaps,
        "same_file_true_false_details": within_file, "all_episodes": rows,
        "companion_footprint_review": footprint_check,
        "interpretation": "Category differences in duration or spectral distance would be entangled with source composition. Source/time overlap is descriptive, not a criterion for deleting a run or evidence of generalization.",
        "feature_scope": "The companion footprint analysis concerns nominal STFT support only. Whole-recording tuning, resampling and run selection remain external dependencies; an interior STFT window does not make the complete feature pipeline depend only on run-interior audio.",
        "quantiles": "NumPy linear empirical quantiles; duration ranges are descriptive, not decision cutoffs.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"episodes": len(rows), "recordings": result["recording_count"], "files": result["file_count"],
                      "categories": {k: {"episodes": v["episodes"], "recordings": v["recording_count"],
                                          "files": v["file_count"], "centre_duration": v["durations_seconds"]["centre"]}
                                     for k, v in summaries.items()}, "overlaps": overlaps}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/footprint_design_review.json")
    main(parser.parse_args().output)
