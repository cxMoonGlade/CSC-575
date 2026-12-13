"""Separate boundary movement, segment evidence and temporal decoding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import normalize_chroma
from .evaluate import prediction_intervals
from .model import LABELS, chord_templates, decode
from .run import read_intervals, save_csv, save_intervals, save_json
from .strum_hybrid import learned_onsets, viterbi
from .strum_metrics import evaluate_intervals
from .strum_study import ROOT, PENALTIES, cached_features, file_hash, load_records, merge_intervals, pooled_metrics

RADII = (0.0, 0.05, 0.1, 0.2, 0.3)
SHIFTS = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3)
KINDS = ("midpoint", "mean", "normalized")
SHARED_PENALTY = 8.0


def move_boundaries(intervals, *, onsets=None, radius=None, shift=None):
    """Move major/minor boundaries inside disjoint cells, retaining every label."""
    if not intervals:
        return [], []
    if (shift is None) == (radius is None):
        raise ValueError("Specify either an onset radius or a fixed shift")
    if shift is not None and not np.isfinite(shift):
        raise ValueError("Shift must be finite")
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("Radius must be finite and nonnegative")
    intervals = [(float(a), float(b), str(label)) for a, b, label in intervals]
    if not np.isfinite([(a, b) for a, b, _ in intervals]).all():
        raise ValueError("Interval endpoints must be finite")
    if any(b <= a or label not in LABELS for a, b, label in intervals):
        raise ValueError("Intervals must have positive durations and supported labels")
    if any(abs(left[1] - right[0]) > 1e-9 for left, right in zip(intervals, intervals[1:])):
        raise ValueError("Predictions must be contiguous")
    boundaries = np.array([intervals[0][0]] + [row[1] for row in intervals])
    if not np.isfinite(boundaries).all():
        raise ValueError("Boundary times must be finite")
    detected = np.unique(np.asarray([] if onsets is None else onsets, dtype=float))
    if not np.isfinite(detected).all():
        raise ValueError("Onset times must be finite")
    updated, moves = boundaries.copy(), []
    for index in range(1, len(boundaries) - 1):
        old = boundaries[index]
        before, after = intervals[index - 1][2], intervals[index][2]
        lower = (boundaries[index - 1] + old) / 2
        upper = (old + boundaries[index + 1]) / 2
        new = old
        if before != "N" and after != "N":
            if shift is not None:
                new = float(np.clip(old + shift, np.nextafter(lower, upper), np.nextafter(upper, lower)))
            else:
                eligible = detected[(detected > lower) & (detected < upper) & (abs(detected - old) <= radius)]
                if len(eligible):
                    new = float(eligible[np.argmin(abs(eligible - old))])
        updated[index] = new
        moves.append({"boundary_id": index, "before": before, "after": after,
                      "original_time": old, "adjusted_time": new,
                      "shift_seconds": new - old, "cell_start": lower, "cell_end": upper})
    if np.any(np.diff(updated) <= 0):
        raise AssertionError("Boundary correction changed the interval order")
    result = [(float(a), float(b), row[2]) for a, b, row in zip(updated[:-1], updated[1:], intervals)]
    return result, moves


def segment_evidence(features, onsets, config):
    """Build all segment scores using one partition and one RMS gate."""
    times = np.asarray(features["times"], dtype=float)
    chroma = np.asarray(features["chroma"], dtype=float)
    rms = np.asarray(features["rms"], dtype=float)
    duration = float(features["duration"])
    if times.ndim != 1 or len(times) < 1 or chroma.shape != (12, len(times)) or rms.shape != times.shape:
        raise ValueError("Feature dimensions do not align")
    if not all(np.isfinite(array).all() for array in (times, chroma, rms)) or np.any(chroma < 0) or np.any(rms < 0):
        raise ValueError("Features must be finite and nonnegative")
    if not np.isfinite(duration) or duration <= 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Duration must be positive and finite; frame times must strictly increase")
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, duration]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Frame cells must have positive duration")
    onsets = np.asarray(onsets, dtype=float)
    if not np.isfinite(onsets).all():
        raise ValueError("Onsets must be finite")
    starts = np.unique(onsets[(onsets >= 0) & (onsets < duration)])
    ends = np.r_[starts[1:], duration] if len(starts) else starts.copy()
    modes = (*KINDS, "quarter", "three_quarter")
    emissions = {name: np.full((25, len(starts)), -np.inf) for name in modes}
    mean_norms = np.zeros(len(starts))
    silence = np.zeros(len(starts), dtype=bool)
    templates = chord_templates()
    fps = config["sample_rate"] / config["hop_length"]
    threshold = max(1e-12, float(np.max(rms)) * 10 ** (config["silence_db"] / 20))
    for index, (start, end) in enumerate(zip(starts, ends)):
        weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        total = weights.sum()
        mean = chroma @ weights / total
        mean_norms[index] = np.linalg.norm(mean)
        silence[index] = np.dot(rms, weights) / total <= threshold
        vectors = {"mean": mean, "normalized": normalize_chroma(mean[:, None])[:, 0]}
        for name, position in (("quarter", .25), ("midpoint", .5), ("three_quarter", .75)):
            frame = int(np.argmin(abs(times - (start + position * (end - start)))))
            vectors[name] = chroma[:, frame]
        for name in modes:
            if silence[index]:
                emissions[name][24, index] = 0.0
            else:
                emissions[name][:24, index] = templates @ vectors[name] * (end - start) * fps
    return {"starts": starts, "ends": ends, "emissions": emissions,
            "mean_norms": mean_norms, "silence": silence, "duration": duration}


def predict_segments(evidence, kind, penalty):
    starts, ends = evidence["starts"], evidence["ends"]
    if not len(starts):
        return [(0.0, evidence["duration"], "N")]
    scores = evidence["emissions"][kind]
    indices = np.argmax(scores, axis=0) if penalty == 0 else viterbi(scores, penalty)
    result = [(0.0, float(starts[0]), "N")] if starts[0] > 0 else []
    result.extend((float(a), float(b), LABELS[index]) for a, b, index in zip(starts, ends, indices))
    return merge_intervals(result)


def choose(rows, field, tie_key):
    maximum = max(row["duration_accuracy"] for row in rows)
    return min((row[field] for row in rows if maximum - row["duration_accuracy"] <= 1e-12), key=tie_key)


def freeze_check(path, manifest):
    saved = json.loads(path.read_text())
    for name, expected in saved["sources"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Frozen source differs: {name}")
    if saved["confirmation_manifest_sha256"] != file_hash(manifest):
        raise ValueError("Confirmation manifest differs from the freeze")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    parser.add_argument("--output", type=Path, default=ROOT / "results/onset_mechanisms")
    parser.add_argument("--cache", type=Path, default=ROOT / "docs/datasets/klangio_gst/features")
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    directory = args.output / args.split
    if directory.exists():
        parser.error("Use a new split output directory")
    if args.split == "confirmation":
        freeze_check(args.freeze or args.output / "freeze.json", args.manifest)
    selected_path = args.output / "selection.json"
    original = json.loads((ROOT / "results/strumming_comparison/baseline_selection.json").read_text())
    config = {**original["config"], "switch_penalty": original["penalty"]}
    records = load_records(args.manifest, args.split)
    prepared = []
    for record in records:
        features, _ = cached_features(record["audio"], args.cache, original["config"])
        detected = {"simple": features["onsets"], "learned": learned_onsets(args.external / record["id"] / "events.csv")}
        frame = prediction_intervals(features["times"], decode(features["chroma"], features["rms"], config), record["duration"], LABELS)
        prepared.append((record, features, frame, detected,
                         {source: segment_evidence(features, onsets, config) for source, onsets in detected.items()}))
    grids = []
    if args.split == "development":
        for source in ("simple", "learned"):
            for radius in RADII:
                scores = [evaluate_intervals(r["reference"], move_boundaries(frame, onsets=onsets[source], radius=radius)[0], r["duration"])
                          for r, _, frame, onsets, _ in prepared]
                grids.append({"family": "snap", "source": source, "kind": "none", "value": radius, **pooled_metrics(scores)})
            for kind in KINDS:
                for penalty in PENALTIES:
                    scores = [evaluate_intervals(r["reference"], predict_segments(e[source], kind, penalty), r["duration"])
                              for r, _, _, _, e in prepared]
                    grids.append({"family": "segment", "source": source, "kind": kind, "value": penalty, **pooled_metrics(scores)})
        for shift in SHIFTS:
            scores = [evaluate_intervals(r["reference"], move_boundaries(frame, shift=shift)[0], r["duration"])
                      for r, _, frame, _, _ in prepared]
            grids.append({"family": "shift", "source": "none", "kind": "none", "value": shift, **pooled_metrics(scores)})
        selection = {"config": config, "development_manifest_sha256": file_hash(args.manifest),
                     "radii": {}, "penalties": {}, "source_sha256": file_hash(__file__)}
        for source in ("simple", "learned"):
            selection["radii"][source] = choose([r for r in grids if r["family"] == "snap" and r["source"] == source], "value", float)
            selection["penalties"][source] = {kind: choose([r for r in grids if r["family"] == "segment" and r["source"] == source and r["kind"] == kind], "value", float) for kind in KINDS}
        selection["shift"] = choose([r for r in grids if r["family"] == "shift"], "value", lambda value: (abs(value), value))
        save_json(selected_path, selection)
        save_csv(directory / "development_grid.csv", grids)
    else:
        selection = json.loads(selected_path.read_text())
        if selection["config"] != config or selection["source_sha256"] != file_hash(__file__):
            raise ValueError("Method or configuration differs from development selection")
    rows, movements, checks = [], [], []
    for record, features, frame, onsets, evidence in prepared:
        folder = directory / "predictions" / record["id"]
        save_intervals(folder / "reference.csv", record["reference"])
        predictions = {"frame_viterbi": frame,
                       "frame_raw": prediction_intervals(features["times"], decode(features["chroma"], features["rms"], config, smooth=False), record["duration"], LABELS),
                       "joint_model": read_intervals(args.external / record["id"] / "prediction.csv")}
        predictions["constant_shift"], moves = move_boundaries(frame, shift=selection["shift"])
        movements.extend({"recording": record["recording"], "channel": record["channel"], "method": "constant_shift", **move} for move in moves)
        for source in ("simple", "learned"):
            name = f"snap_{source}"
            predictions[name], moves = move_boundaries(frame, onsets=onsets[source], radius=selection["radii"][source])
            movements.extend({"recording": record["recording"], "channel": record["channel"], "method": name, **move} for move in moves)
            for kind in KINDS:
                for setting, penalty in (("raw", 0.0), ("shared", SHARED_PENALTY), ("calibrated", selection["penalties"][source][kind])):
                    predictions[f"{source}_{kind}_{setting}"] = predict_segments(evidence[source], kind, penalty)
            for kind in ("quarter", "three_quarter"):
                predictions[f"{source}_{kind}_raw"] = predict_segments(evidence[source], kind, 0.0)
            e = evidence[source]
            active = (~e["silence"]) & (e["mean_norms"] > 1e-12)
            mean = e["emissions"]["mean"][:24, active]
            normed = e["emissions"]["normalized"][:24, active]
            delta = np.max(abs(normed * e["mean_norms"][active] - mean), initial=0)
            raw_mismatch = np.flatnonzero(np.argmax(mean, axis=0) != np.argmax(normed, axis=0))
            tie_only = all(max(mean[:, i]) - mean[np.argmax(normed[:, i]), i] <= 1e-12 and
                           max(normed[:, i]) - normed[np.argmax(mean[:, i]), i] <= 1e-12 for i in raw_mismatch)
            checks.append({"recording": record["recording"], "channel": record["channel"], "source": source,
                           "segment_count": len(e["starts"]), "normalization_identity_error": float(delta),
                           "raw_argmax_mismatches": len(raw_mismatch), "mismatches_are_ties": bool(tie_only)})
        for name, prediction in predictions.items():
            save_intervals(folder / f"{name}.csv", prediction)
            score = evaluate_intervals(record["reference"], prediction, record["duration"])
            rows.append({"recording": record["recording"], "channel": record["channel"], "method": name,
                         "whole_recording_intervals": len(prediction), **score})
        print(f"Saved {record['id']}", flush=True)
    summary = []
    for method in sorted({row["method"] for row in rows}):
        for channel in ("pooled", "phone", "line"):
            part = [r for r in rows if r["method"] == method and (channel == "pooled" or r["channel"] == channel)]
            summary.append({"method": method, "channel": channel, **pooled_metrics(part)})
    save_json(directory / "per_recording.json", rows)
    save_csv(directory / "summary.csv", summary)
    save_json(directory / "boundary_moves.json", movements)
    save_json(directory / "normalization_checks.json", checks)
    if args.split == "confirmation":
        freeze_check(args.freeze or args.output / "freeze.json", args.manifest)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
