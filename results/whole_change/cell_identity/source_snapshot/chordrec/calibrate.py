"""Select decoder penalties on GuitarSet development data, then revisit IDMT."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .audio import extract_features
from .data import load_reference
from .evaluate import _normalize, prediction_intervals
from .model import LABELS, combine_features, decode
from .run import read_intervals, save_csv, save_intervals, save_json
from experiments.root_validation.compare import aggregate, prepare, score_prediction

ROOT = Path(__file__).resolve().parents[1]
PENALTIES = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
TIE_TOLERANCE = 1e-12
CONFIG_PATHS = {"long": "configs/frozen.json", "projection": "configs/note_projection.json",
                "nnls": "configs/note_nnls.json"}
SOURCE_PATHS = tuple(f"chordrec/{name}.py" for name in
                    ("calibrate", "audio", "data", "evaluate", "model", "run", "projection",
                     "harmonic", "error_analysis", "regions", "idmt")) + (
                         "experiments/root_validation/compare.py",)
THREAD_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def frame_label_weights(reference, times, duration):
    """Integrate reference labels over the decoder's exact midpoint cells."""
    prediction_intervals(times, np.zeros(len(times), dtype=int), duration, LABELS)
    edges = np.r_[0.0, (np.asarray(times[:-1]) + times[1:]) / 2, duration]
    weights = np.zeros((len(times), len(LABELS)))
    for start, end, label in _normalize(reference, duration):
        if label is not None:
            overlap = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
            weights[:, LABELS.index(label)] += overlap
    return weights


def select_penalty(rows):
    """Maximize pooled duration accuracy; near ties use the smaller penalty."""
    if not rows or len({r["penalty"] for r in rows}) != len(rows):
        raise ValueError("Expected one aggregate row per penalty")
    if any(not np.isfinite(r["duration_accuracy"]) or r["penalty"] < 0
           or not np.isfinite(r["penalty"]) for r in rows):
        raise ValueError("Penalties and accuracies must be finite")
    maximum = max(r["duration_accuracy"] for r in rows)
    return min(r["penalty"] for r in rows if maximum - r["duration_accuracy"] <= TIE_TOLERANCE)


def development_records(root):
    manifest = read_json(root / "configs/guitarset_split.json")
    records = [r for r in manifest["records"] if r["split"] == "development"]
    if (len(records) != 119 or len({r["id"] for r in records}) != 119
            or {r["progression"] for r in records} != {1, 2}):
        raise ValueError("Calibration requires the 119 progression-1/2 development recordings")
    return [dict(recording=r["id"], group=r["group"], audio=root / r["audio"],
                 annotation=root / r["annotation"], reference=load_reference(root / r["annotation"]))
            for r in sorted(records, key=lambda r: r["id"])]


def verify_hashes(root, hashes):
    for relative, expected in hashes.items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Source or input changed: {relative}")


def cached_features(audio, method, config, cache, sources):
    """Reuse only arrays whose inputs, implementation and saved bytes agree."""
    specification = dict(audio_sha256=sha256(audio), method=method, config=config, sources=sources)
    key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    folder = cache / key
    archive, metadata = folder / "features.npz", folder / "metadata.json"
    if metadata.exists():
        saved = read_json(metadata)
        if saved["specification"] != specification or sha256(archive) != saved["archive_sha256"]:
            raise ValueError("Cached feature provenance or bytes changed")
        with np.load(archive, allow_pickle=False) as arrays:
            return {key: arrays[key] for key in arrays.files}, saved
    if method == "long":
        features = extract_features(audio, config, required=("long",))
        chroma, _ = combine_features(features, "long", config)
    elif method == "projection":
        from .projection import extract_projected_features
        features = extract_projected_features(audio, config)
        chroma = features["harmonic"]
    elif method == "nnls":
        from .harmonic import extract_harmonic_features
        features = extract_harmonic_features(audio, config, config["harmonic_decay"])
        chroma = features["harmonic"]
    else:
        raise ValueError(f"Unknown representation: {method}")
    arrays = dict(chroma=chroma, times=features["times"], rms=features["rms"],
                  duration=np.asarray(features["duration"]), tuning=np.asarray(features["tuning"]))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, **arrays)
    saved = dict(specification=specification, archive_sha256=sha256(archive))
    save_json(metadata, saved)
    return arrays, saved


def indices_and_intervals(features, config, penalty=None):
    settings = dict(config, switch_penalty=4 if penalty is None else penalty)
    indices = decode(features["chroma"], features["rms"], settings, smooth=penalty is not None)
    intervals = prediction_intervals(features["times"], indices, float(features["duration"]), LABELS)
    return indices, intervals


def compare_intervals(actual, archived):
    if len(actual) != len(archived):
        return False
    return all(a[2] == b[2] and np.allclose(a[:2], b[:2], atol=1e-10, rtol=0)
               for a, b in zip(actual, archived))


def baseline_checks(root, dataset, recording, method, decoder, prediction, correct):
    """Check available archived tracks and duration scores without retuning."""
    legacy_method = "harmonic" if method == "nnls" else method
    old_decoder = "raw" if decoder == "raw" else "viterbi"
    archive = (root / "results/root_optimization/fast" if dataset == "idmt"
               else root / "results/dev_frozen")
    track = archive / "predictions" / recording / f"{legacy_method}_{old_decoder}.csv"
    checked = dict(recording=recording, method=method, decoder=decoder,
                   prediction_checked=False, score_checked=False)
    if track.exists():
        checked["prediction_checked"] = True
        if not compare_intervals(prediction, read_intervals(track)):
            raise ValueError(f"Prediction differs from archived baseline: {track}")
    if dataset == "development" and method != "long" and decoder == "shared":
        folder = "harmonic" if method == "nnls" else "projection"
        path = root / f"results/root_optimization/{folder}/per_recording.csv"
        with path.open() as stream:
            matches = [r for r in csv.DictReader(stream) if r["recording"] == recording
                       and (method != "nnls" or r["setting"] == "decay_0")]
        if len(matches) != 1 or abs(float(matches[0]["correct_seconds"]) - correct) > 1e-7:
            raise ValueError(f"Development score differs from archived baseline: {recording}/{method}")
        checked["score_checked"] = True
    if dataset == "development" and method == "long" and not checked["prediction_checked"]:
        raise FileNotFoundError(track)
    if dataset == "idmt" and not checked["prediction_checked"]:
        raise FileNotFoundError(track)
    return checked


def full_evaluation(root, records, configs, selection, cache, output, dataset, sources):
    rows, checks, cache_records = [], [], []
    for index, record in enumerate(records, 1):
        for method, config in configs.items():
            features, provenance = cached_features(record["audio"], method, config, cache, sources)
            duration = float(features["duration"])
            if "duration" in record and abs(duration - record["duration"]) > 1e-9:
                raise ValueError("Extracted duration differs from the validated audio header")
            cache_records.append(dict(recording=record["recording"], method=method,
                                      archive_sha256=provenance["archive_sha256"],
                                      audio_sha256=provenance["specification"]["audio_sha256"]))
            folder = output / "predictions" / record["recording"]
            save_intervals(folder / "reference.csv", record["reference"])
            for decoder, penalty in (("raw", None), ("shared", 4.0),
                                     ("calibrated", selection["selected_penalties"][method])):
                _, prediction = indices_and_intervals(features, config, penalty)
                metrics = score_prediction(record["reference"], prediction, duration)
                rows.append(dict(recording=record["recording"], group=record["group"], method=method,
                                 decoder=decoder, penalty=penalty, audio_seconds=duration,
                                 runtime_seconds=None, **metrics))
                save_intervals(folder / f"{method}_{decoder}.csv", prediction)
                if decoder != "calibrated":
                    checks.append(baseline_checks(root, dataset, record["recording"], method,
                                                  decoder, prediction, metrics["correct_seconds"]))
        if index % 10 == 0 or index == len(records):
            print(f"{dataset}: scored {index}/{len(records)} recordings", flush=True)
    summaries = [dict(method=method, decoder=decoder, penalty=(None if decoder == "raw" else
                      4.0 if decoder == "shared" else selection["selected_penalties"][method]),
                      **aggregate([r for r in rows if r["method"] == method and r["decoder"] == decoder]))
                 for method in configs for decoder in ("raw", "shared", "calibrated")]
    save_csv(output / "per_recording.csv", rows)
    save_json(output / "summary.json", summaries)
    save_csv(output / "summary.csv", summaries)
    save_json(output / "baseline_checks.json", checks)
    save_json(output / "feature_provenance.json", cache_records)
    return summaries


def environment():
    pools = threadpool_info()
    if any(pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError("Numerical thread pools must use one thread")
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages={name: importlib.metadata.version(name) for name in
                          ("numpy", "scipy", "librosa", "soundfile", "mir_eval", "threadpoolctl")},
                thread_environment={key: os.environ.get(key) for key in THREAD_KEYS}, threadpools=pools,
                execution="CPU, one numerical thread; cached decoding is not an inference benchmark")


def run_development(args):
    root, output = args.project_root, args.output
    if output.exists():
        raise FileExistsError(f"Choose a new calibration output: {output}")
    configs = {method: read_json(root / path) for method, path in CONFIG_PATHS.items()}
    if any(c["status"] != "frozen" or c["switch_penalty"] != 4 for c in configs.values()):
        raise ValueError("Expected the original frozen lambda-4 configurations")
    records = development_records(root)
    paths = [root / "configs/guitarset_split.json"] + [root / p for p in CONFIG_PATHS.values()]
    paths += [r[key] for r in records for key in ("audio", "annotation")]
    sources = {path: sha256(root / path) for path in SOURCE_PATHS}
    inputs = {str(path.relative_to(root)): sha256(path) for path in paths}
    protocol = dict(saved_at_utc=utc_now(), penalties=list(PENALTIES), tie_tolerance=TIE_TOLERANCE,
                    selection_metric="Pooled correct seconds / supported reference seconds, including N",
                    tie_rule="Smallest penalty within 1e-12 of the maximum accuracy",
                    development_recordings=119, development_progressions=[1, 2],
                    test_progression_accessed=False, evaluation="Exploratory revisit of the existing fast IDMT set",
                    raw_preserved=True, shared_penalty=4, grid_refinement=False,
                    sources=sources, inputs=inputs)
    save_json(output / "protocol.json", protocol)
    save_json(output / "base_configurations.json", configs)
    save_json(output / "environment.json", environment())
    for path in SOURCE_PATHS:
        target = output / "source_snapshot" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    rows = []
    for index, record in enumerate(records, 1):
        for method, config in configs.items():
            features, _ = cached_features(record["audio"], method, config, args.cache, sources)
            weights = frame_label_weights(record["reference"], features["times"], float(features["duration"]))
            scoreable = float(weights.sum())
            for penalty in PENALTIES:
                indices, prediction = indices_and_intervals(features, config, penalty)
                correct = float(weights[np.arange(len(indices)), indices].sum())
                rows.append(dict(recording=record["recording"], group=record["group"], method=method,
                                 penalty=penalty, correct_seconds=correct, scoreable_seconds=scoreable))
                if penalty == 4:
                    baseline_checks(root, "development", record["recording"], method, "shared",
                                    prediction, correct)
        if index % 10 == 0 or index == len(records):
            print(f"development: swept {index}/{len(records)} recordings", flush=True)
            save_csv(output / "development_grid_per_recording.csv", rows)
    grid = []
    for method in configs:
        for penalty in PENALTIES:
            part = [r for r in rows if r["method"] == method and r["penalty"] == penalty]
            correct = sum(r["correct_seconds"] for r in part)
            scoreable = sum(r["scoreable_seconds"] for r in part)
            grid.append(dict(method=method, penalty=penalty, recordings=len(part),
                             correct_seconds=correct, scoreable_seconds=scoreable,
                             duration_accuracy=correct / scoreable))
    save_csv(output / "development_grid.csv", grid)
    verify_hashes(root, sources)
    verify_hashes(root, inputs)
    selection = dict(frozen_at_utc=utc_now(),
                     selected_penalties={m: select_penalty([r for r in grid if r["method"] == m]) for m in configs},
                     protocol_sha256=sha256(output / "protocol.json"),
                     grid_sha256=sha256(output / "development_grid.csv"),
                     per_recording_grid_sha256=sha256(output / "development_grid_per_recording.csv"),
                     base_configurations_sha256=sha256(output / "base_configurations.json"),
                     fast_idmt_opened=False, test_progression_accessed=False)
    save_json(output / "frozen_selection.json", selection)
    print(json.dumps(selection, indent=2), flush=True)
    full_evaluation(root, records, configs, selection, args.cache, output / "development", "development", sources)
    verify_hashes(root, sources)
    verify_hashes(root, inputs)
    save_json(output / "development_complete.json", dict(completed_at_utc=utc_now(),
              frozen_selection_sha256=sha256(output / "frozen_selection.json"), all_hashes_verified=True))


def checked_selection(root, output):
    complete = read_json(output / "development_complete.json")
    if sha256(output / "frozen_selection.json") != complete["frozen_selection_sha256"]:
        raise ValueError("Frozen selection changed after development")
    selection = read_json(output / "frozen_selection.json")
    for filename, key in (("protocol.json", "protocol_sha256"), ("development_grid.csv", "grid_sha256"),
                          ("development_grid_per_recording.csv", "per_recording_grid_sha256"),
                          ("base_configurations.json", "base_configurations_sha256")):
        if sha256(output / filename) != selection[key]:
            raise ValueError(f"Frozen calibration evidence changed: {filename}")
    protocol = read_json(output / "protocol.json")
    verify_hashes(root, protocol["sources"])
    verify_hashes(root, protocol["inputs"])
    return selection, protocol


def run_idmt(args):
    root, output = args.project_root, args.output
    selection, protocol = checked_selection(root, output)
    destination = output / "idmt_fast"
    if destination.exists():
        raise FileExistsError(f"IDMT results already exist: {destination}")
    configs = read_json(output / "base_configurations.json")
    prepare_args = SimpleNamespace(data_root=root / "docs/datasets/IDMT-SMT-Guitar-fast",
                                  previous_selection=root / "results/root_optimization/fast/previous_selection.json")
    selected, validation, records, manifest_paths = prepare(prepare_args)
    paths = list(manifest_paths) + [r[key] for r in records for key in ("audio", "annotation")]
    inputs = {str(path.relative_to(root)): sha256(path) for path in paths}
    save_json(destination / "preflight.json", dict(started_at_utc=utc_now(), recordings=len(records),
              frozen_selection_sha256=sha256(output / "frozen_selection.json"), inputs=inputs,
              scope="Exploratory reuse of the previously evaluated 64 fast IDMT recordings"))
    save_json(destination / "selection.json", selected)
    save_json(destination / "input_validation.json", validation)
    save_json(destination / "environment.json", environment())
    full_evaluation(root, records, configs, selection, args.cache, destination, "idmt", protocol["sources"])
    verify_hashes(root, inputs)
    verify_hashes(root, protocol["sources"])
    save_json(destination / "complete.json", dict(completed_at_utc=utc_now(), all_hashes_verified=True,
              frozen_selection_sha256=sha256(output / "frozen_selection.json")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "idmt"))
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/decoder_calibration")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/decoder_calibration")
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
