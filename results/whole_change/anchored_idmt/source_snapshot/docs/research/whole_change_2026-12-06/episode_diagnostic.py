"""Measure fixed whole-run observables on previously exposed predictions."""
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
from chordrec.regions import merge
from chordrec.run import read_intervals, save_csv, save_json
from chordrec.strum_metrics import _chord_reference, _inside

STRATA = (
    ("original_development", "results/strumming_comparison/external/development"),
    ("original_confirmation_exposed", "results/strumming_comparison/external/confirmation"),
    ("onset_confirmation_exposed", "results/onset_mechanisms/external/confirmation"),
    ("confirmation", "results/complementary_evidence/external/confirmation"),
)
EPS = 1e-12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame_mean(times, scores, start, end, duration):
    edges = np.r_[0, (times[:-1] + times[1:]) / 2, duration]
    weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
    if abs(weights.sum() - (end - start)) > 1e-8:
        raise ValueError("Frame support does not cover the requested run")
    return weights @ scores / weights.sum()


def observables(saved, frames, duration):
    """Compute all candidate signals before accessing reference categories."""
    times, neural, projection, path = (saved[k] for k in ("times", "neural", "projection", "path_joint_model"))
    if not np.array_equal(path, np.argmax(neural, axis=1)):
        raise ValueError("Saved path is not the event argmax path")
    if list(frames["chord_labels"]) != list(LABELS[:24]):
        raise ValueError("Frame label order differs")
    changes = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    event_ends = np.r_[times[1:], duration]
    weights = event_ends - times
    runs = []
    for lo, hi in zip(changes[:-1], changes[1:]):
        start, end = float(times[lo]), float(event_ends[hi - 1])
        runs.append({"lo": int(lo), "hi": int(hi), "state": int(path[lo]),
                     "start": start, "end": end,
                     "projection": np.average(projection[lo:hi], axis=0, weights=weights[lo:hi])})
    output = []
    for index in range(1, len(runs)):
        before, run = runs[index - 1], runs[index]
        a, b, lo, hi = before["state"], run["state"], run["lo"], run["hi"]
        start, end = run["start"], run["end"]
        frame = frame_mean(frames["times"], frames["chord_scores"], start, end, duration)
        midpoint = (start + end) / 2
        first = frame_mean(frames["times"], frames["chord_scores"], start, midpoint, duration)
        second = frame_mean(frames["times"], frames["chord_scores"], midpoint, end, duration)
        neighborhood = []
        for time in times[lo:hi]:
            k = int(np.rint(time * float(frames["fps"])))
            neighborhood.append(frames["chord_scores"][max(0, k - 1):min(len(frames["times"]), k + 3)].mean(axis=0))
        neighborhood = np.mean(neighborhood, axis=0)
        local = float((projection[lo, b] - projection[lo, a]) - (projection[lo - 1, b] - projection[lo - 1, a]))
        run_margin = float(run["projection"][b] - run["projection"][a])
        prior_margin = float(before["projection"][b] - before["projection"][a])
        frame_margin = float(frame[b] - frame[a])
        target_margin = float(neighborhood[b] - neighborhood[a])
        has_return = index + 1 < len(runs) and runs[index + 1]["state"] == a
        right_margin = (float(runs[index + 1]["projection"][b] - runs[index + 1]["projection"][a])
                        if has_return else None)
        event_margins = neural[lo:hi, b] - neural[lo:hi, a]
        top = np.sort(neural[lo:hi], axis=1)
        output.append({
            "run_index": index, "event_start": lo, "event_end_exclusive": hi,
            "start": start, "end": end, "before": LABELS[a], "after": LABELS[b],
            "duration_seconds": end - start, "event_count": hi - lo,
            "local_projection_contrast": local, "local_projection_positive": local > EPS,
            "run_projection_contrast": run_margin - prior_margin,
            "run_projection_positive": run_margin - prior_margin > EPS,
            "event_margin_mean": float(event_margins.mean()), "event_margin_sum": float(event_margins.sum()),
            "event_top_two_margin_mean": float((top[:, -1] - top[:, -2]).mean()),
            "frame_margin": frame_margin, "frame_positive": frame_margin > EPS,
            "frame_first_half_margin": float(first[b] - first[a]),
            "frame_second_half_margin": float(second[b] - second[a]),
            "frame_both_halves_positive": bool(first[b] - first[a] > EPS and second[b] - second[a] > EPS),
            "target_window_margin": target_margin, "target_window_positive": target_margin > EPS,
            "is_aba": has_return, "projection_centre_margin": run_margin,
            "projection_left_margin": prior_margin, "projection_right_margin": right_margin,
            "projection_both_flanks_positive": bool(run_margin - prior_margin > EPS and run_margin - right_margin > EPS) if has_return else None,
        })
    return output


def matched(time, a, b, pairs):
    return any(abs(p["prediction_time"] - time) < 1e-8 and p["before"] == a and p["after"] == b for p in pairs)


def classify(row, metrics, reference):
    t, a, b = row["start"], row["before"], row["after"]
    pairs = metrics["change_pairs"]
    stable = [(x + .1, y - .1) for x, y, _ in reference if y - x > .2]
    if matched(t, a, b, pairs):
        category = "true_matched"
    elif _inside(t, stable):
        category = "stable_false"
    elif _inside(t, merge([(x, y) for x, y, _ in reference])):
        category = "unmatched_nonstable"
    else:
        category = "outside_reference"
    excursion = "not_aba"
    if row["is_aba"]:
        if category == "true_matched" and matched(row["end"], b, a, pairs):
            excursion = "true_excursion"
        elif any(label == a and x + .1 < t and row["end"] < y - .1 for x, y, label in reference):
            excursion = "false_excursion"
        else:
            excursion = "other_excursion"
    return {"transition_category": category, "excursion_category": excursion}


def summaries(rows, category, by_recording=False):
    groups = defaultdict(list)
    for row in rows:
        keys = (row["stratum"], row[category])
        if by_recording:
            keys += (row["recording"],)
        groups[keys].append(row)
    output = []
    signs = ("local_projection_positive", "run_projection_positive", "frame_positive",
             "frame_both_halves_positive", "target_window_positive", "projection_both_flanks_positive")
    magnitudes = ("duration_seconds", "event_count", "event_margin_mean", "event_margin_sum",
                  "event_top_two_margin_mean", "frame_margin", "target_window_margin")
    for keys, group in sorted(groups.items()):
        result = {"stratum": keys[0], "category": keys[1], "count": len(group)}
        if by_recording:
            result["recording"] = keys[2]
        for key in signs:
            values = [r[key] for r in group if r[key] is not None]
            result[key + "_eligible"] = len(values)
            result[key + "_count"] = sum(values)
        for key in magnitudes:
            result[key + "_median"] = float(np.median([r[key] for r in group]))
        rejected = [r for r in group if not r["local_projection_positive"]]
        result["locally_rejected"] = len(rejected)
        for key in ("run_projection_positive", "frame_positive", "target_window_positive"):
            result["locally_rejected_but_" + key] = sum(r[key] for r in rejected)
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/diagnostic")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh diagnostic directory")
    study = ROOT / "results/complementary_evidence"
    rows, inputs = [], {}
    protocol = Path(__file__).with_name("episode_protocol.json")
    inputs[str(protocol.relative_to(ROOT))] = digest(protocol)
    for stratum, external in STRATA:
        per_path = study / stratum / "per_recording.json"
        inputs[str(per_path.relative_to(ROOT))] = digest(per_path)
        metrics = [r for r in json.loads(per_path.read_text()) if r["method"] == "joint_model"]
        for record in metrics:
            identifier = record["id"]
            folder = study / stratum / "predictions" / identifier
            evidence_path, frame_path, ref_path = folder / "evidence.npz", ROOT / external / identifier / "frames.npz", folder / "reference.csv"
            for path in (evidence_path, frame_path, ref_path):
                inputs[str(path.relative_to(ROOT))] = digest(path)
            with np.load(evidence_path, allow_pickle=False) as data:
                saved = {key: data[key] for key in data.files}
            with np.load(frame_path, allow_pickle=False) as data:
                frames = {key: data[key] for key in data.files}
            observed = observables(saved, frames, record["duration_seconds"])
            reference = _chord_reference(read_intervals(ref_path), record["duration_seconds"])
            for row in observed:
                rows.append({"stratum": stratum, "recording": record["recording"], "channel": record["channel"],
                             **row, **classify(row, record, reference)})
    args.output.mkdir(parents=True)
    save_csv(args.output / "run_rows.csv", rows)
    save_csv(args.output / "transition_summary.csv", summaries(rows, "transition_category"))
    save_csv(args.output / "excursion_summary.csv", summaries([r for r in rows if r["is_aba"]], "excursion_category"))
    save_csv(args.output / "transition_performance_summary.csv", summaries(rows, "transition_category", True))
    save_csv(args.output / "excursion_performance_summary.csv", summaries([r for r in rows if r["is_aba"]], "excursion_category", True))
    source = ROOT.parent / "external/strumming-model/klangio/modules/strumming_crnn"
    save_json(args.output / "provenance.json", {"script_sha256": digest(Path(__file__)), "inputs": inputs,
                "training_target_source_sha256": {str(source / name): digest(source / name) for name in ("data.py", "lit.py")},
                "scope": "All 40 performances are exposed. No new prediction paths, threshold selection, or unused audio.",
                "row_count": len(rows), "aba_rows": sum(r["is_aba"] for r in rows),
                "performance_count": len({r["recording"] for r in rows})})
    print(json.dumps({"rows": len(rows), "aba_rows": sum(r["is_aba"] for r in rows)}))


if __name__ == "__main__":
    main()
