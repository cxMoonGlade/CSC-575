"""Audit observable change evidence at previously evaluated neural transitions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from chordrec.model import LABELS, chord_templates
from chordrec.onset_mechanisms import segment_evidence
from chordrec.run import read_intervals, save_csv, save_json
from chordrec.regions import merge
from chordrec.strum_metrics import _chord_reference, _inside, evaluate_intervals
from chordrec.strum_study import file_hash, load_records


STRATA = (
    ("original_development", "docs/datasets/klangio_gst/manifest.json", "development",
     "results/strumming_comparison/external/development"),
    ("original_confirmation_exposed", "docs/datasets/klangio_gst/manifest.json", "confirmation",
     "results/strumming_comparison/external/confirmation"),
    ("onset_confirmation_exposed", "docs/datasets/klangio_onset_mechanisms/manifest.json", "confirmation",
     "results/onset_mechanisms/external/confirmation"),
)


def read_features(audio, config, inputs):
    audio_hash = file_hash(audio)
    matches = []
    paths = [p for name in ("klangio_gst", "klangio_onset_mechanisms")
             for p in (ROOT / "docs/datasets" / name / "features").glob("*/metadata.json")]
    for path in sorted(paths):
        metadata = json.loads(path.read_text())
        if (metadata["specification"]["audio_sha256"] == audio_hash
                and metadata["specification"]["config"] == config):
            matches.append((path, metadata))
    if not matches or len({m["archive_sha256"] for _, m in matches}) != 1:
        raise ValueError(f"Missing or conflicting saved features: {audio}")
    metadata_path, saved = matches[0]
    archive = metadata_path.parent / "features.npz"
    if file_hash(archive) != saved["archive_sha256"]:
        raise ValueError(f"Feature cache does not match its inputs: {archive}")
    inputs[str(archive.relative_to(ROOT))] = file_hash(archive)
    inputs[str(metadata_path.relative_to(ROOT))] = file_hash(metadata_path)
    with np.load(archive, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def observable_evidence(features, arrays, config):
    """Compute signs without reading annotations or reference intervals."""
    times = arrays["times"]
    labels = arrays["labels"]
    scores = arrays["chord_scores"]
    neural_labels = list(arrays["chord_labels"])
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected at least two distinct, increasing detected onsets")
    if list(labels) != list(arrays["chord_labels"][scores.argmax(axis=1)]):
        raise ValueError("Saved event labels differ from event-score argmax")
    evidence = segment_evidence(features, times, config)
    if not np.array_equal(evidence["starts"], times):
        raise ValueError("Detected events differ from onset partition")
    frame_times = features["times"]
    edges = np.r_[0.0, (frame_times[:-1] + frame_times[1:]) / 2, features["duration"]]
    projection = []
    for start, end in zip(evidence["starts"], evidence["ends"]):
        weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        projection.append(chord_templates() @ (features["chroma"] @ weights / weights.sum()))
    projection = np.asarray(projection)
    rows = []
    for j in range(1, len(times)):
        a, b = str(labels[j - 1]), str(labels[j])
        if a == b:
            continue
        ai, bi = LABELS.index(a), LABELS.index(b)
        na, nb = neural_labels.index(a), neural_labels.index(b)
        previous = float(projection[j - 1, bi] - projection[j - 1, ai])
        current = float(projection[j, bi] - projection[j, ai])
        delta = current - previous
        neural_delta = float((scores[j, nb] - scores[j, na]) -
                             (scores[j - 1, nb] - scores[j - 1, na]))
        rows.append({
            "event_index": j, "time": float(times[j]), "before": a, "after": b,
            "previous_cell_start": float(times[j - 1]), "current_cell_end": float(evidence["ends"][j]),
            "previous_silent": bool(evidence["silence"][j - 1]), "current_silent": bool(evidence["silence"][j]),
            "previous_pair_margin": previous, "current_pair_margin": current,
            "projection_contrast": delta, "projection_contrast_positive": delta > 0,
            "absolute_reversal": previous < 0 and current > 0,
            "absolute_after_support": current > 0,
            "neural_contrast": neural_delta, "neural_contrast_positive": neural_delta > 0,
            "valid_projection_cells": not bool(evidence["silence"][j - 1] or evidence["silence"][j]),
        })
    return rows, len(times)


def summarize(rows, by_recording=False):
    output = []
    keys = ("projection_contrast_positive", "absolute_reversal", "absolute_after_support",
            "neural_contrast_positive")
    groups = defaultdict(list)
    for row in rows:
        identity = (row["stratum"], row["recording"]) if by_recording else (row["stratum"],)
        groups[(*identity, row["category"], "all")].append(row)
        if row["valid_projection_cells"]:
            groups[(*identity, row["category"], "valid_projection_cells")].append(row)
    if not by_recording:
        for stratum, *_ in STRATA:
            for category in ("true_matched", "stable_false", "unmatched_nonstable", "outside_reference"):
                for scope in ("all", "valid_projection_cells"):
                    groups[(stratum, category, scope)]
    for identity, group in sorted(groups.items()):
        stratum, category, scope = identity[0], identity[-2], identity[-1]
        result = {"stratum": stratum, "category": category, "scope": scope, "count": len(group)}
        if by_recording:
            result["recording"] = identity[1]
        for key in keys:
            result[key + "_count"] = sum(row[key] for row in group)
            result[key + "_fraction"] = result[key + "_count"] / len(group) if group else None
        result["median_projection_contrast"] = float(np.median([row["projection_contrast"] for row in group])) if group else None
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/complementary_evidence/diagnostic")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    config_path = ROOT / "results/strumming_comparison/baseline_selection.json"
    config = json.loads(config_path.read_text())["config"]
    inputs = {str(config_path.relative_to(ROOT)): file_hash(config_path)}
    rows, recording_checks = [], []
    for name, manifest, split, external in STRATA:
        manifest = ROOT / manifest
        inputs[str(manifest.relative_to(ROOT))] = file_hash(manifest)
        for record in load_records(manifest, split):
            folder = ROOT / external / record["id"]
            events_path, prediction_path = folder / "events.npz", folder / "prediction.csv"
            for path in (events_path, prediction_path):
                inputs[str(path.relative_to(ROOT))] = file_hash(path)
            with np.load(events_path, allow_pickle=False) as arrays:
                values = {key: arrays[key] for key in arrays.files}
            features = read_features(record["audio"], config, inputs)
            observed, event_count = observable_evidence(features, values, config)
            prediction = read_intervals(prediction_path)
            metrics = evaluate_intervals(record["reference"], prediction, record["duration"])
            reference = _chord_reference(record["reference"], record["duration"])
            spans = merge([(a, b) for a, b, _ in reference])
            stable = [(a + .1, b - .1) for a, b, _ in reference if b - a > .2]
            matched = metrics["change_pairs"]
            for row in observed:
                t = row["time"]
                is_matched = any(abs(p["prediction_time"] - t) < 1e-8 and p["before"] == row["before"]
                                 and p["after"] == row["after"] for p in matched)
                in_support = _inside(t, spans)
                if is_matched:
                    category = "true_matched"
                elif _inside(t, stable):
                    category = "stable_false"
                elif in_support:
                    category = "unmatched_nonstable"
                else:
                    category = "outside_reference"
                rows.append({"stratum": name, "recording": record["recording"], "channel": record["channel"],
                             "category": category, **row})
            count_matched = sum(row["category"] == "true_matched" for row in rows
                                if row["stratum"] == name and row["recording"] == record["recording"]
                                and row["channel"] == record["channel"])
            if count_matched != metrics["change_matches"]:
                raise AssertionError("Diagnostic did not cover every matched chord change")
            expected_changes = sum(left[2] != "N" and right[2] != "N" and left[2] != right[2]
                                   for left, right in zip(prediction, prediction[1:]))
            if len(observed) != expected_changes:
                raise AssertionError("Diagnostic did not cover every predicted major/minor transition")
            recording_checks.append({"stratum": name, "recording": record["recording"], "channel": record["channel"],
                                     "detected_events": event_count, "chord_changes": len(observed),
                                     "matched_changes": count_matched, "reference_changes": metrics["change_reference_count"],
                                     "unsupported_projection_cells": sum(not r["valid_projection_cells"] for r in observed),
                                     "excluded_initial_n_transition": int(prediction[0][2] == "N"),
                                     "unexpected_exclusions": 0})
    summary = summarize(rows)
    save_csv(args.output / "transition_rows.csv", rows)
    save_csv(args.output / "summary.csv", summary)
    save_csv(args.output / "performance_summary.csv", summarize(rows, by_recording=True))
    save_json(args.output / "recording_checks.json", recording_checks)
    sources = [Path(__file__).resolve(), *(ROOT / "chordrec" / f"{name}.py" for name in
                ("model", "onset_mechanisms", "strum_metrics", "strum_study", "strum_data", "evaluate", "run"))]
    save_json(args.output / "provenance.json", {
        "scope": "All three strata have already been evaluated; this is a design diagnostic, not confirmation.",
        "score": "Linear mean template score in each adjacent detected-onset cell, without segment-duration weighting.",
        "contrast": "[P_j(b)-P_j(a)]-[P_(j-1)(b)-P_(j-1)(a)] > 0; fixed strict sign, no selected threshold.",
        "absolute_reversal": "P_(j-1)(a)>P_(j-1)(b) and P_j(b)>P_j(a).",
        "labels": "Annotations classify rows only after all observable signs have been computed.",
        "stable_false": "Unmatched predicted changes inside constant-reference interiors trimmed by 100 ms.",
        "unmatched_nonstable": "Unmatched changes elsewhere in reference support; not all are spurious changes.",
        "cost": "Cached diagnostic excludes audio feature extraction and neural inference; not a runtime benchmark.",
        "sources": {str(p.relative_to(ROOT)): file_hash(p) for p in sources}, "inputs": inputs,
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
