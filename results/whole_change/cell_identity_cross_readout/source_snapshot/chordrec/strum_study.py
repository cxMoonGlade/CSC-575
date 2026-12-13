"""Compare continuous and event-based chord predictions on paired guitar audio."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import librosa
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from .audio import normalize_chroma
from .evaluate import prediction_intervals
from .model import LABELS, chord_templates, decode
from .projection import extract_projected_features
from .run import read_intervals, save_csv, save_intervals, save_json

ROOT = Path(__file__).resolve().parents[1]
PENALTIES = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
FEATURE_KEYS = ("sample_rate", "hop_length", "n_fft_long", "midi_min", "n_octaves", "silence_db")
SOURCE_FILES = ("strum_study", "projection", "harmonic", "audio", "model", "evaluate")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_intervals(intervals):
    result = []
    for start, end, label in intervals:
        if end <= start:
            continue
        if result and result[-1][2] == label and abs(start - result[-1][1]) < 1e-9:
            result[-1] = (result[-1][0], float(end), str(label))
        else:
            result.append((float(start), float(end), str(label)))
    return result


def segment_prediction(times, chroma, rms, onsets, duration, silence_db=-45.0):
    """Average chroma over automatic onset intervals before template matching."""
    times, chroma, rms = np.asarray(times), np.asarray(chroma), np.asarray(rms)
    if len(times) < 1 or chroma.shape != (12, len(times)) or rms.shape != times.shape:
        raise ValueError("Expected aligned chroma, RMS and frame times")
    if not np.isfinite(chroma).all() or not np.isfinite(rms).all():
        raise ValueError("Features must be finite")
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, float(duration)]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Frame cells must have positive durations")
    onsets = np.asarray(onsets, dtype=float)
    if not np.isfinite(onsets).all():
        raise ValueError("Onset times must be finite")
    onsets = np.unique(onsets[(onsets >= 0) & (onsets < duration)])
    if not len(onsets):
        return [(0.0, float(duration), "N")]
    result = [(0.0, float(onsets[0]), "N")] if onsets[0] > 0 else []
    threshold = max(1e-12, float(np.max(rms)) * 10 ** (silence_db / 20))
    for start, end in zip(onsets, np.r_[onsets[1:], duration]):
        weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        energy = float(np.dot(weights, rms) / weights.sum())
        vector = normalize_chroma((chroma @ weights)[:, None])[:, 0]
        label = "N" if energy <= threshold else LABELS[int(np.argmax(chord_templates() @ vector))]
        result.append((float(start), float(end), label))
    return merge_intervals(result)


def detect_onsets(audio, sample_rate=22050, hop_length=512):
    samples, original_sr = sf.read(audio, dtype="float32", always_2d=True)
    y = samples.mean(axis=1)
    if original_sr != sample_rate:
        y = librosa.resample(y, orig_sr=original_sr, target_sr=sample_rate, res_type="soxr_hq")
    return librosa.onset.onset_detect(y=y, sr=sample_rate, hop_length=hop_length,
                                      backtrack=False, units="time", normalize=True)


def cached_features(audio, cache, config):
    """Cache features and automatic onsets with their source and input hashes."""
    sources = {name: file_hash(ROOT / "chordrec" / f"{name}.py") for name in SOURCE_FILES}
    specification = {"audio_sha256": file_hash(audio), "config": config, "sources": sources}
    key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    folder = Path(cache) / key
    archive, metadata = folder / "features.npz", folder / "metadata.json"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved["specification"] != specification or file_hash(archive) != saved["archive_sha256"]:
            raise ValueError("Feature cache does not match its recorded inputs")
    else:
        start = time.perf_counter()
        features = extract_projected_features(audio, config)
        extraction_seconds = time.perf_counter() - start
        start = time.perf_counter()
        onsets = detect_onsets(audio, config["sample_rate"], config["hop_length"])
        onset_seconds = time.perf_counter() - start
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive, chroma=features["harmonic"], times=features["times"],
                            rms=features["rms"], duration=features["duration"],
                            tuning=features["tuning"], onsets=onsets)
        save_json(metadata, {"specification": specification, "archive_sha256": file_hash(archive),
                             "extraction_seconds": extraction_seconds, "onset_seconds": onset_seconds})
    with np.load(archive, allow_pickle=False) as arrays:
        features = {key: arrays[key] for key in arrays.files}
    return features, json.loads(metadata.read_text())


def pooled_metrics(rows):
    valid = sum(row["scoreable_seconds"] for row in rows)
    correct = sum(row["correct_seconds"] for row in rows)
    stable = sum(row["stable_seconds"] for row in rows)
    switches = sum(row["stable_switches"] for row in rows)
    output = {"audio_files": len(rows), "scoreable_seconds": valid,
              "correct_seconds": correct, "duration_accuracy": correct / valid if valid else None,
              "stable_seconds": stable, "stable_switches": switches,
              "stable_switches_per_minute": 60 * switches / stable if stable else None}
    # Metric names are fixed by the interval evaluator, shared by every system.
    for key in ("change_matches", "change_reference_count", "change_predicted_count"):
        output[key] = sum(row[key] for row in rows)
    matches = output["change_matches"]
    refs, preds = output["change_reference_count"], output["change_predicted_count"]
    output.update(change_recall=matches / refs if refs else None,
                  change_precision=matches / preds if preds else None,
                  change_f1=2 * matches / (refs + preds) if refs + preds else None)
    for key in ("change_mae_seconds", "change_mean_signed_error_seconds"):
        total = sum(row[key] * row["change_matches"] for row in rows if row.get(key) is not None)
        output[key] = total / matches if matches else None
    return output


def load_records(manifest, split):
    from .strum_data import git_blob_sha, read_strums, reference_intervals
    document = json.loads(Path(manifest).read_text())
    selected = [r for r in document["records"] if r["split"] == split]
    rows = []
    for record in selected:
        annotation = ROOT / record["annotation"]
        if file_hash(annotation) != record["annotation_sha256"]:
            raise ValueError(f"Annotation differs from the manifest: {annotation}")
        events = read_strums(annotation)
        for channel in ("phone", "line"):
            audio = ROOT / record[f"{channel}_audio"]
            if git_blob_sha(audio.read_bytes()) != record["source_audio"][channel]["git_blob"]:
                raise ValueError(f"Audio differs from the fixed source: {audio}")
            duration = sf.info(audio).duration
            reference = reference_intervals(events, duration=duration, max_gap=2.0)
            rows.append({"recording": record["recording"], "channel": channel,
                         "id": f"{record['recording']}_{channel}", "audio": audio,
                         "duration": duration, "reference": reference})
    if not rows:
        raise ValueError(f"No records for {split}")
    return rows


def main():
    from .strum_metrics import evaluate_intervals, pair_complementarity
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "compare"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    parser.add_argument("--output", type=Path, default=ROOT / "results/strumming_comparison")
    parser.add_argument("--cache", type=Path, default=ROOT / "docs/datasets/klangio_gst/features")
    parser.add_argument("--external", type=Path)
    args = parser.parse_args()
    config_source = json.loads((ROOT / "configs/note_projection.json").read_text())
    config = {key: config_source[key] for key in FEATURE_KEYS}
    records = load_records(args.manifest, args.split)
    destination = args.output / args.split
    destination.mkdir(parents=True, exist_ok=True)
    selection_file = args.output / "baseline_selection.json"
    if args.stage == "baseline":
        if args.split == "confirmation" and not selection_file.exists():
            raise ValueError("Select development settings before confirmation")
        if args.split == "development":
            save_json(args.output / "baseline_protocol.json", {
                "penalties": PENALTIES, "selection": "Pooled duration accuracy; smallest penalty on a tie within 1e-12",
                "config": config, "manifest_sha256": file_hash(args.manifest),
                "reference_support": "First to last annotated onset; gaps over 2 seconds excluded",
                "timing": "Initial cached extraction timing is descriptive; final full runs are measured separately",
            })
        saved_features = {}
        # First-call compilation and library startup are outside later timing.
        warm = time.perf_counter()
        extract_projected_features(records[0]["audio"], config)
        detect_onsets(records[0]["audio"], config["sample_rate"], config["hop_length"])
        save_json(destination / "warmup.json", {"seconds": time.perf_counter() - warm})
        for record in records:
            features, metadata = cached_features(record["audio"], args.cache, config)
            saved_features[record["id"]] = features
            folder = destination / "predictions" / record["id"]
            save_intervals(folder / "reference.csv", record["reference"])
            save_json(folder / "features.json", metadata)
            for name, predictions in (
                ("projection_raw", prediction_intervals(features["times"],
                    decode(features["chroma"], features["rms"], config, smooth=False),
                    record["duration"], LABELS)),
                ("onset_segments", segment_prediction(features["times"], features["chroma"],
                    features["rms"], features["onsets"], record["duration"], config["silence_db"]))):
                save_intervals(folder / f"{name}.csv", predictions)
            print(f"Features ready: {record['id']}", flush=True)
        if args.split == "development":
            grid = []
            for penalty in PENALTIES:
                scores = []
                for record in records:
                    features = saved_features[record["id"]]
                    predictions = prediction_intervals(features["times"],
                        decode(features["chroma"], features["rms"], {**config, "switch_penalty": penalty}),
                        record["duration"], LABELS)
                    score = evaluate_intervals(record["reference"], predictions, record["duration"])
                    scores.append(score)
                    save_intervals(destination / "grid" / record["id"] / f"lambda_{penalty:g}.csv", predictions)
                grid.append({"penalty": penalty, **pooled_metrics(scores)})
            save_csv(destination / "baseline_grid.csv", grid)
            maximum = max(row["duration_accuracy"] for row in grid)
            penalty = min(row["penalty"] for row in grid if maximum - row["duration_accuracy"] <= 1e-12)
            save_json(selection_file, {"penalty": penalty, "config": config,
                                      "development_accuracy": maximum,
                                      "manifest_sha256": file_hash(args.manifest)})
        else:
            selected = json.loads(selection_file.read_text())
            if selected["config"] != config or selected["manifest_sha256"] != file_hash(args.manifest):
                raise ValueError("Confirmation inputs differ from development selection")
            penalty = selected["penalty"]
        for record in records:
            features = saved_features[record["id"]]
            predictions = prediction_intervals(features["times"],
                decode(features["chroma"], features["rms"], {**config, "switch_penalty": penalty}),
                record["duration"], LABELS)
            save_intervals(destination / "predictions" / record["id"] / "projection_viterbi.csv", predictions)
        print(f"Selected fixed penalty: {penalty}", flush=True)
    rows, complements = [], []
    for record in records:
        folder = destination / "predictions" / record["id"]
        predictions = {name: read_intervals(folder / f"{name}.csv")
                       for name in ("projection_raw", "projection_viterbi", "onset_segments")}
        if args.external is not None:
            source = args.external / record["id"] / "prediction.csv"
            predictions["joint_model"] = read_intervals(source)
            save_intervals(folder / "joint_model.csv", predictions["joint_model"])
        for method, intervals in predictions.items():
            score = evaluate_intervals(record["reference"], intervals, record["duration"])
            rows.append({"recording": record["recording"], "channel": record["channel"], "method": method, **score})
        for first, second in itertools.combinations(predictions, 2):
            complements.append({"recording": record["recording"], "channel": record["channel"],
                "method_a": first, "method_b": second, **pair_complementarity(
                    record["reference"], predictions[first], predictions[second], record["duration"])})
    save_json(destination / "per_recording.json", rows)
    save_json(destination / "complementarity.json", complements)
    summary = []
    for method in sorted({r["method"] for r in rows}):
        for channel in ("pooled", "phone", "line"):
            selected = [r for r in rows if r["method"] == method and (channel == "pooled" or r["channel"] == channel)]
            summary.append({"method": method, "channel": channel, **pooled_metrics(selected)})
    save_csv(destination / "summary.csv", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
