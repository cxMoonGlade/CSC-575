"""Cross automatic onset sources with temporal continuity on fixed chroma."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import normalize_chroma
from .model import LABELS, chord_templates
from .run import save_csv, save_intervals, save_json
from .strum_metrics import evaluate_intervals
from .strum_study import ROOT, PENALTIES, FEATURE_KEYS, cached_features, file_hash, load_records, merge_intervals, pooled_metrics


def viterbi(emissions, penalty):
    """Maximize accumulated emissions minus a cost for each state change."""
    emissions = np.asarray(emissions, dtype=float)
    if emissions.ndim != 2 or min(emissions.shape) < 1 or not np.isfinite(emissions).any(axis=0).all():
        raise ValueError("Each nonempty emission column needs a finite candidate")
    if np.isnan(emissions).any() or np.isposinf(emissions).any() or penalty < 0 or not np.isfinite(penalty):
        raise ValueError("Emissions and penalty are invalid")
    states, frames = emissions.shape
    previous = emissions[:, 0].copy()
    back = np.zeros((frames, states), dtype=int)
    for frame in range(1, frames):
        best = int(np.argmax(previous))
        switching = previous[best] - penalty
        back[frame] = np.where(previous >= switching, np.arange(states), best)
        previous = emissions[:, frame] + np.maximum(previous, switching)
    result = np.empty(frames, dtype=int)
    result[-1] = np.argmax(previous)
    for frame in range(frames - 1, 0, -1):
        result[frame - 1] = back[frame, result[frame]]
    return result


def event_emissions(features, onsets, config):
    """Score normalized segment chroma and weight it by segment duration."""
    duration = float(features["duration"])
    times = np.asarray(features["times"])
    edges = np.r_[0, (times[:-1] + times[1:]) / 2, duration]
    onsets = np.asarray(onsets, dtype=float)
    if not np.isfinite(onsets).all():
        raise ValueError("Nonfinite onset time")
    starts = np.unique(onsets[(onsets >= 0) & (onsets < duration)])
    if not len(starts):
        return starts, starts.copy(), np.empty((25, 0))
    ends = np.r_[starts[1:], duration]
    frames_per_second = config["sample_rate"] / config["hop_length"]
    threshold = max(1e-12, float(np.max(features["rms"])) * 10 ** (config["silence_db"] / 20))
    emissions = np.full((25, len(starts)), -np.inf)
    for index, (start, end) in enumerate(zip(starts, ends)):
        weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        if weights.sum() <= 0:
            raise ValueError("No feature support for an onset interval")
        rms = float(np.dot(features["rms"], weights) / weights.sum())
        if rms <= threshold:
            emissions[24, index] = 0
        else:
            chroma = normalize_chroma((features["chroma"] @ weights)[:, None])[:, 0]
            emissions[:24, index] = (chord_templates() @ chroma) * (end - start) * frames_per_second
    return starts, ends, emissions


def event_prediction(features, onsets, config, penalty=0):
    starts, ends, emissions = event_emissions(features, onsets, config)
    duration = float(features["duration"])
    if not len(starts):
        return [(0.0, duration, "N")]
    labels = np.argmax(emissions, axis=0) if penalty == 0 else viterbi(emissions, penalty)
    intervals = [(0.0, float(starts[0]), "N")] if starts[0] > 0 else []
    intervals.extend((float(start), float(end), LABELS[index]) for start, end, index in zip(starts, ends, labels))
    return merge_intervals(intervals)


def learned_onsets(path):
    """Read detected times only; external chord labels are not used."""
    with Path(path).open() as stream:
        return np.array([float(row["time"]) for row in csv.DictReader(stream)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    parser.add_argument("--output", type=Path, default=ROOT / "results/strumming_comparison")
    parser.add_argument("--cache", type=Path, default=ROOT / "docs/datasets/klangio_gst/features")
    args = parser.parse_args()
    config_source = json.loads((ROOT / "configs/note_projection.json").read_text())
    config = {key: config_source[key] for key in FEATURE_KEYS}
    selection_path = args.output / "hybrid_selection.json"
    if args.split == "confirmation" and not selection_path.exists():
        raise ValueError("Freeze development selections before confirmation")
    if args.split == "development":
        save_json(args.output / "hybrid_protocol.json", {
            "question": "Can learned strum times and temporal continuity improve projection chord intervals together?",
            "onset_sources": ["librosa", "joint"], "penalties": PENALTIES,
            "shared_penalty": 8.0,
            "emissions": "Cosine of the duration-averaged normalized chroma against triad templates, weighted by segment duration in 512/22050-second units",
            "selection": "Each onset source independently maximizes pooled development chord accuracy; smallest penalty within 1e-12",
            "comparison": "Fixed-penalty 2x2 and independently calibrated systems are both retained",
            "external_information": "Detected onset times only; no external chord labels or reference times",
            "manifest_sha256": file_hash(args.manifest), "source_sha256": file_hash(__file__),
        })
    records = load_records(args.manifest, args.split)
    directory = args.output / args.split
    prepared = []
    for record in records:
        features, _ = cached_features(record["audio"], args.cache, config)
        detected = learned_onsets(args.external / record["id"] / "events.csv")
        prepared.append((record, features, {"librosa": features["onsets"], "joint": detected}))
    grids, per_grid = [], []
    if args.split == "development":
        for source in ("librosa", "joint"):
            for penalty in PENALTIES:
                rows = []
                for record, features, onsets in prepared:
                    prediction = event_prediction(features, onsets[source], config, penalty)
                    score = evaluate_intervals(record["reference"], prediction, record["duration"])
                    rows.append(score)
                    per_grid.append({"recording": record["recording"], "channel": record["channel"],
                                     "onset_source": source, "penalty": penalty, **score})
                grids.append({"onset_source": source, "penalty": penalty, **pooled_metrics(rows)})
        choices = {}
        for source in ("librosa", "joint"):
            rows = [r for r in grids if r["onset_source"] == source]
            maximum = max(row["duration_accuracy"] for row in rows)
            choices[source] = min(row["penalty"] for row in rows if maximum - row["duration_accuracy"] <= 1e-12)
        save_csv(directory / "hybrid_grid.csv", grids)
        save_json(directory / "hybrid_grid_per_recording.json", per_grid)
        save_json(selection_path, {"penalties": choices, "config": config,
                                   "manifest_sha256": file_hash(args.manifest),
                                   "candidate": "joint_calibrated"})
    else:
        saved = json.loads(selection_path.read_text())
        if saved["manifest_sha256"] != file_hash(args.manifest) or saved["config"] != config:
            raise ValueError("Confirmation inputs differ from the selection specification")
        choices = saved["penalties"]
    rows = []
    for source in ("librosa", "joint"):
        for setting, penalty in (("raw", 0.0), ("shared", 8.0), ("calibrated", choices[source])):
            method = f"{source}_{setting}"
            for record, features, onsets in prepared:
                predictions = event_prediction(features, onsets[source], config, penalty)
                save_intervals(directory / "predictions" / record["id"] / f"hybrid_{method}.csv", predictions)
                score = evaluate_intervals(record["reference"], predictions, record["duration"])
                rows.append({"recording": record["recording"], "channel": record["channel"],
                             "method": method, "penalty": penalty, **score})
    save_json(directory / "hybrid_per_recording.json", rows)
    summary = []
    for method in sorted({row["method"] for row in rows}):
        for channel in ("pooled", "phone", "line"):
            part = [row for row in rows if row["method"] == method and (channel == "pooled" or row["channel"] == channel)]
            summary.append({"method": method, "channel": channel, "penalty": part[0]["penalty"], **pooled_metrics(part)})
    save_csv(directory / "hybrid_summary.csv", summary)
    print(json.dumps([row for row in summary if row["channel"] == "pooled"], indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
