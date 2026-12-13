"""Calibrate pooled seventh templates on GuitarSet, then revisit fast IDMT."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from .calibrate import (PENALTIES, ROOT, SOURCE_PATHS, THREAD_KEYS, TIE_TOLERANCE,
                        cached_features, checked_selection, compare_intervals,
                        development_records, environment, frame_label_weights,
                        read_json, select_penalty, sha256, utc_now, verify_hashes)
from .evaluate import prediction_intervals
from .model import LABELS, decode as triad_decode
from .run import read_intervals, save_csv, save_intervals, save_json
from .seventh_templates import decode as pooled_decode
from experiments.root_validation.compare import aggregate, prepare, score_prediction

METHODS = ("triad", "pooled48")
NEW_SOURCES = SOURCE_PATHS + ("chordrec/seventh_templates.py", "chordrec/seventh_guitar.py")
CONFIG_PATH = "configs/note_projection.json"
METRIC_KEYS = ("correct_seconds", "scoreable_seconds", "chord_correct_seconds",
               "chord_scoreable_seconds", "root_correct_seconds", "root_scoreable_seconds",
               "same_root_wrong_quality_seconds")


def load_projection(audio, config, cache, sources):
    """Require a provenance-checked existing projection cache; never extract audio."""
    specification = dict(audio_sha256=sha256(audio), method="projection", config=config, sources=sources)
    key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    folder = cache / key
    if not (folder / "metadata.json").is_file() or not (folder / "features.npz").is_file():
        raise FileNotFoundError(f"Verified projection cache required: {folder}")
    started = time.perf_counter()
    features, provenance = cached_features(audio, "projection", config, cache, sources)
    return features, dict(archive=str(folder / "features.npz"),
                          archive_sha256=provenance["archive_sha256"],
                          metadata_sha256=sha256(folder / "metadata.json"),
                          audio_sha256=specification["audio_sha256"],
                          cache_load_seconds=time.perf_counter() - started)


def predict(features, config, method, penalty):
    """Time scoring and decoding from loaded chroma through output intervals."""
    if method not in METHODS:
        raise ValueError(f"Unknown template method: {method}")
    settings = dict(config, switch_penalty=4.0 if penalty is None else penalty)
    started = time.perf_counter()
    decoder = triad_decode if method == "triad" else pooled_decode
    indices = decoder(features["chroma"], features["rms"], settings, smooth=penalty is not None)
    intervals = prediction_intervals(features["times"], indices, float(features["duration"]), LABELS)
    return indices, intervals, time.perf_counter() - started


def quality_metrics(metrics):
    chord = metrics["chord_scoreable_seconds"]
    root = metrics["root_correct_seconds"]
    return dict(same_root_wrong_quality_rate=metrics["same_root_wrong_quality_seconds"] / chord if chord else None,
                quality_accuracy_given_correct_root=metrics["chord_correct_seconds"] / root if root else None)


def read_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def check_baseline(root, dataset, recording, decoder, prediction, metrics, prior_rows):
    """Reproduce the previous projection predictions and duration components."""
    path = root / "results/decoder_calibration" / dataset / "predictions" / recording / f"projection_{decoder}.csv"
    if not compare_intervals(prediction, read_intervals(path)):
        raise ValueError(f"Triad prediction differs from the previous calibration: {path}")
    previous = prior_rows[(recording, decoder)]
    errors = {key: abs(float(previous[key]) - metrics[key]) for key in METRIC_KEYS}
    if max(errors.values()) > 1e-7:
        raise ValueError(f"Triad duration metrics differ from the previous calibration: {recording}/{decoder}")
    return dict(recording=recording, decoder=decoder, prediction_checked=True,
                metrics_checked=list(METRIC_KEYS), max_metric_difference_seconds=max(errors.values()),
                archived_prediction=str(path.relative_to(root)), archived_prediction_sha256=sha256(path))


def evaluate_records(root, records, features_by_id, config, selection, output, dataset):
    rows, checks = [], []
    prior_path = root / "results/decoder_calibration" / dataset / "per_recording.csv"
    prior_rows = {(r["recording"], r["decoder"]): r for r in read_rows(prior_path) if r["method"] == "projection"}
    for index, record in enumerate(records, 1):
        features = features_by_id[record["recording"]]
        duration = float(features["duration"])
        folder = output / "predictions" / record["recording"]
        save_intervals(folder / "reference.csv", record["reference"])
        for method in METHODS:
            for decoder, penalty in (("raw", None), ("shared", 4.0),
                                     ("calibrated", selection["selected_penalties"][method])):
                _, prediction, seconds = predict(features, config, method, penalty)
                metrics = score_prediction(record["reference"], prediction, duration)
                rows.append(dict(recording=record["recording"], group=record["group"], method=method,
                                 decoder=decoder, penalty=penalty, audio_seconds=duration,
                                 runtime_seconds=None, cached_decode_seconds=seconds,
                                 **metrics, **quality_metrics(metrics)))
                save_intervals(folder / f"{method}_{decoder}.csv", prediction)
                if method == "triad":
                    checks.append(check_baseline(root, dataset, record["recording"], decoder,
                                                 prediction, metrics, prior_rows))
        if index % 20 == 0 or index == len(records):
            print(f"{dataset}: scored {index}/{len(records)}", flush=True)
    summaries = []
    for method in METHODS:
        for decoder in ("raw", "shared", "calibrated"):
            part = [r for r in rows if r["method"] == method and r["decoder"] == decoder]
            metrics = aggregate(part)
            summaries.append(dict(method=method, decoder=decoder, penalty=part[0]["penalty"],
                                  **metrics, **quality_metrics(metrics),
                                  cached_decode_seconds=sum(r["cached_decode_seconds"] for r in part)))
    save_csv(output / "per_recording.csv", rows)
    save_csv(output / "summary.csv", summaries)
    save_json(output / "summary.json", summaries)
    save_json(output / "baseline_checks.json", checks)
    return summaries


def load_all(records, config, cache, cache_sources, output):
    arrays, provenance = {}, []
    for record in records:
        features, checked = load_projection(record["audio"], config, cache, cache_sources)
        if "duration" in record and abs(record["duration"] - float(features["duration"])) > 1e-9:
            raise ValueError("Cached duration differs from the validated audio header")
        arrays[record["recording"]] = features
        provenance.append(dict(recording=record["recording"], **checked))
    save_json(output / "feature_provenance.json", provenance)
    return arrays


def frozen_result_hashes(output):
    return {str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "development_complete.json"
            and not path.is_relative_to(output / "idmt_fast")}


def check_frozen(root, output):
    selection, protocol = checked_selection(root, output)
    complete = read_json(output / "development_complete.json")
    verify_hashes(output, complete["results_sha256"])
    return selection, protocol


def run_development(args):
    root, output = args.project_root, args.output
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    config = read_json(root / CONFIG_PATH)
    if config["status"] != "frozen" or config["switch_penalty"] != 4:
        raise ValueError("Expected the original frozen projection configuration")
    records = development_records(root)
    sources = {path: sha256(root / path) for path in NEW_SOURCES}
    cache_sources = {path: sources[path] for path in SOURCE_PATHS}
    previous_protocol = read_json(root / "results/decoder_calibration/protocol.json")
    if cache_sources != previous_protocol["sources"]:
        raise ValueError("Original calibration sources changed; cache reuse is not valid")
    paths = [root / CONFIG_PATH, root / "configs/guitarset_split.json",
             root / "results/decoder_calibration/protocol.json",
             root / "results/decoder_calibration/development_grid_per_recording.csv",
             root / "results/decoder_calibration/development/per_recording.csv"]
    paths += [record[key] for record in records for key in ("audio", "annotation")]
    inputs = {str(path.relative_to(root)): sha256(path) for path in paths}
    protocol = dict(saved_at_utc=utc_now(), methods=list(METHODS), representation="frozen note_projection",
                    internal_templates="24 triads plus 12 dominant sevenths and 12 minor sevenths",
                    pooling="Maximum within each major/minor output label before 25-state decoding",
                    output_labels=list(LABELS), penalties=list(PENALTIES), tie_tolerance=TIE_TOLERANCE,
                    selection_metric="Pooled correct seconds / supported reference seconds, including N",
                    tie_rule="Smallest penalty within 1e-12 of the maximum accuracy",
                    development_recordings=119, development_progressions=[1, 2],
                    test_progression_accessed=False, fast_idmt_opened=False, shared_penalty=4,
                    grid_refinement=False, candidate_revisions=False,
                    runtime="Cached chroma scoring, decoding and interval construction only; excludes feature extraction, cache reading, scoring and I/O",
                    full_inference_runtime_measured=False, sources=sources, inputs=inputs,
                    cache_sources=cache_sources)
    save_json(output / "protocol.json", protocol)
    save_json(output / "base_configurations.json", {method: config for method in METHODS})
    save_json(output / "environment.json", environment())
    for path in NEW_SOURCES:
        target = output / "source_snapshot" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    features_by_id = load_all(records, config, args.cache, cache_sources, output / "development")
    prior_grid = {(r["recording"], float(r["penalty"])): r for r in read_rows(
        root / "results/decoder_calibration/development_grid_per_recording.csv") if r["method"] == "projection"}
    rows, grid_checks = [], []
    for index, record in enumerate(records, 1):
        features = features_by_id[record["recording"]]
        weights = frame_label_weights(record["reference"], features["times"], float(features["duration"]))
        for method in METHODS:
            for penalty in PENALTIES:
                indices, _, _ = predict(features, config, method, penalty)
                correct = float(weights[np.arange(len(indices)), indices].sum())
                row = dict(recording=record["recording"], group=record["group"], method=method,
                           penalty=penalty, correct_seconds=correct, scoreable_seconds=float(weights.sum()))
                rows.append(row)
                if method == "triad":
                    previous = prior_grid[(record["recording"], penalty)]
                    error = max(abs(float(previous[key]) - row[key])
                                for key in ("correct_seconds", "scoreable_seconds"))
                    if error > 1e-7:
                        raise ValueError("Triad grid differs from the previous calibration")
                    grid_checks.append(dict(recording=record["recording"], penalty=penalty,
                                            max_metric_difference_seconds=error))
        if index % 20 == 0 or index == len(records):
            print(f"development: swept {index}/{len(records)}", flush=True)
    grid = []
    for method in METHODS:
        for penalty in PENALTIES:
            part = [r for r in rows if r["method"] == method and r["penalty"] == penalty]
            correct, total = (sum(r[key] for r in part) for key in ("correct_seconds", "scoreable_seconds"))
            grid.append(dict(method=method, penalty=penalty, recordings=len(part),
                             correct_seconds=correct, scoreable_seconds=total, duration_accuracy=correct / total))
    save_csv(output / "development_grid_per_recording.csv", rows)
    save_csv(output / "development_grid.csv", grid)
    save_json(output / "development_grid_baseline_checks.json", grid_checks)
    verify_hashes(root, sources)
    verify_hashes(root, inputs)
    selection = dict(frozen_at_utc=utc_now(),
                     selected_penalties={method: select_penalty([r for r in grid if r["method"] == method])
                                         for method in METHODS},
                     protocol_sha256=sha256(output / "protocol.json"),
                     grid_sha256=sha256(output / "development_grid.csv"),
                     per_recording_grid_sha256=sha256(output / "development_grid_per_recording.csv"),
                     base_configurations_sha256=sha256(output / "base_configurations.json"),
                     fast_idmt_opened=False, test_progression_accessed=False)
    save_json(output / "frozen_selection.json", selection)
    evaluate_records(root, records, features_by_id, config, selection, output / "development", "development")
    verify_hashes(root, sources)
    verify_hashes(root, inputs)
    save_json(output / "development_complete.json", dict(completed_at_utc=utc_now(),
              frozen_selection_sha256=sha256(output / "frozen_selection.json"),
              all_hashes_verified=True, results_sha256=frozen_result_hashes(output),
              fast_idmt_opened=False, test_progression_accessed=False))
    print(json.dumps(selection, indent=2), flush=True)


def run_idmt(args):
    root, output = args.project_root, args.output
    selection, protocol = check_frozen(root, output)
    destination = output / "idmt_fast"
    if destination.exists():
        raise FileExistsError(f"IDMT results already exist: {destination}")
    config = read_json(output / "base_configurations.json")["triad"]
    selected, validation, records, manifest_paths = prepare(SimpleNamespace(
        data_root=root / "docs/datasets/IDMT-SMT-Guitar-fast",
        previous_selection=root / "results/root_optimization/fast/previous_selection.json"))
    paths = list(manifest_paths) + [record[key] for record in records for key in ("audio", "annotation")]
    paths.append(root / "results/decoder_calibration/idmt_fast/per_recording.csv")
    inputs = {str(path.relative_to(root)): sha256(path) for path in paths}
    save_json(destination / "preflight.json", dict(started_at_utc=utc_now(), recordings=len(records),
              frozen_selection_sha256=sha256(output / "frozen_selection.json"),
              development_complete_sha256=sha256(output / "development_complete.json"), inputs=inputs,
              scope="Exploratory revisit of the previously evaluated 64 fast IDMT recordings"))
    save_json(destination / "selection.json", selected)
    save_json(destination / "input_validation.json", validation)
    save_json(destination / "environment.json", environment())
    features = load_all(records, config, args.cache, protocol["cache_sources"], destination)
    evaluate_records(root, records, features, config, selection, destination, "idmt_fast")
    verify_hashes(root, inputs)
    check_frozen(root, output)
    hashes = {str(path.relative_to(destination)): sha256(path) for path in sorted(destination.rglob("*"))
              if path.is_file()}
    save_json(destination / "complete.json", dict(completed_at_utc=utc_now(), all_hashes_verified=True,
              frozen_selection_sha256=sha256(output / "frozen_selection.json"), results_sha256=hashes))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "idmt"))
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/seventh_guitar")
    parser.add_argument("--cache", type=Path, default=Path("/tmp/csc575-decoder-calibration-cache"))
    args = parser.parse_args(argv)
    for name in ("project_root", "output", "cache"):
        setattr(args, name, getattr(args, name).resolve())
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    os.environ.pop("LIBROSA_CACHE_DIR", None)
    with threadpool_limits(limits=1):
        (run_development if args.stage == "development" else run_idmt)(args)


if __name__ == "__main__":
    main()
