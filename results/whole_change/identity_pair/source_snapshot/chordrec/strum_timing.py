"""Measure audio-to-interval runtime for the frozen strumming systems."""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("projection_viterbi", "onset_segments", "joint_model", "hybrid_joint_calibrated",
           "hybrid_librosa_calibrated")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def compare_intervals(actual, expected, tolerance=1e-9):
    """Require identical interval labels and endpoints within one nanosecond."""
    if len(actual) != len(expected):
        raise ValueError(f"Interval count differs: {len(actual)} versus {len(expected)}")
    maximum = 0.0
    for index, (found, saved) in enumerate(zip(actual, expected)):
        if found[2] != saved[2]:
            raise ValueError(f"Label differs at interval {index}: {found[2]} versus {saved[2]}")
        for a, b in zip(found[:2], saved[:2]):
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"Nonfinite endpoint at interval {index}")
            difference = abs(a - b)
            maximum = max(maximum, difference)
            if difference > tolerance:
                raise ValueError(f"Endpoint differs at interval {index}: {difference:.12g} seconds")
    return maximum


def environment_info():
    from threadpoolctl import threadpool_info
    packages = {}
    for package in ("numpy", "scipy", "librosa", "soundfile", "torch", "pytorch-lightning", "threadpoolctl"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "threadpools": threadpool_info(),
            "thread_environment": {key: os.environ.get(key) for key in THREAD_VARIABLES}}


def predict_in_memory(model, context, audio):
    """Follow the saved adapter's event path without exporting frame arrays."""
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from klangio.modules.strumming_crnn.infer_utils import enframe, forward, deframe
    from klangio.modules.strumming_crnn.lit import get_binarized_output_from_regression, strum_detection_wc
    from .strum_external import _synchronize, event_intervals

    _synchronize(context["device"])
    start = time.perf_counter()
    info = sf.info(audio)
    duration = info.frames / info.samplerate
    waveform, _ = librosa.load(audio, sr=context["sample_rate"], mono=True)
    segment_samples = int(context["sample_rate"] * context["segment_seconds"])
    padding = int(np.ceil(len(waveform) / segment_samples)) * segment_samples - len(waveform)
    padded = np.concatenate((waveform[None, :], np.zeros((1, padding))), axis=1)
    segments = enframe(padded, segment_samples)
    with torch.inference_mode():
        outputs = forward(model, segments, batch_size=1)
    _synchronize(context["device"])
    # Preserve the official sample-count slice, including its padded frames.
    raw = {key: deframe(values)[:len(waveform)] for key, values in outputs.items()}
    onset, shift = get_binarized_output_from_regression(raw["reg_strums_output"], threshold=0.3, neighbour=2)
    times, _, labels = strum_detection_wc(onset, shift, raw["chords_output"], context["fps"])
    order = sorted((i for i, t in enumerate(times) if 0 <= t < duration), key=lambda i: (times[i], i))
    times = [float(times[i]) for i in order]
    labels = [str(labels[i]) for i in order]
    intervals = event_intervals(times, labels, duration)
    return {"times": times, "intervals": intervals, "duration": duration,
            "compute_seconds": time.perf_counter() - start}


def worker(args):
    from threadpoolctl import threadpool_limits
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from .strum_external import load_model, warmup
        torch.set_num_interop_threads(1)
        with threadpool_limits(limits=1):
            model, context = load_model(args.source, args.checkpoint, args.device, threads=1)
            context["warmup_seconds"] = warmup(model, context)
            context["environment"] = environment_info()
            context["torch_interop_threads"] = torch.get_num_interop_threads()
    print(json.dumps({"ready": context}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("stop"):
            break
        try:
            with contextlib.redirect_stdout(sys.stderr), threadpool_limits(limits=1):
                result = predict_in_memory(model, context, Path(request["audio"]))
            print(json.dumps(result, allow_nan=False), flush=True)
        except Exception as error:
            print(json.dumps({"error": f"{type(error).__name__}: {error}"}), flush=True)


class ModelWorker:
    def __init__(self, args, log):
        command = [str(args.external_python), "-m", "chordrec.strum_timing", "worker",
                   "--source", str(args.source), "--checkpoint", str(args.checkpoint), "--device", args.device]
        start = time.perf_counter()
        self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, text=True, bufsize=1, env=os.environ.copy())
        try:
            self.context = self.receive()["ready"]
        except Exception:
            self.close()
            raise
        self.startup_seconds = time.perf_counter() - start

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("External worker stopped; see worker.log")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def predict(self, audio):
        self.process.stdin.write(json.dumps({"audio": str(audio)}) + "\n")
        self.process.stdin.flush()
        return self.receive()

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"stop": true}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate()
                self.process.wait(timeout=10)


def run_method(method, audio, config, model_worker):
    from .evaluate import prediction_intervals
    from .model import LABELS, decode
    from .projection import extract_projected_features
    from .strum_study import detect_onsets, segment_prediction
    from .strum_hybrid import event_prediction
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    worker_seconds = None
    if method == "joint_model":
        result = model_worker.predict(audio)
        return result["intervals"], result["compute_seconds"]
    features = extract_projected_features(audio, config)
    if method == "projection_viterbi":
        decoded = decode(features["harmonic"], features["rms"], {**config, "switch_penalty": 8.0})
        intervals = prediction_intervals(features["times"], decoded, features["duration"], LABELS)
    elif method in ("onset_segments", "hybrid_librosa_calibrated"):
        onsets = detect_onsets(audio, config["sample_rate"], config["hop_length"])
        if method == "onset_segments":
            intervals = segment_prediction(features["times"], features["harmonic"], features["rms"],
                                           onsets, features["duration"], config["silence_db"])
        else:
            features["chroma"] = features["harmonic"]
            intervals = event_prediction(features, onsets, config, penalty=8.0)
    else:
        result = model_worker.predict(audio)
        worker_seconds = result["compute_seconds"]
        features["chroma"] = features["harmonic"]
        intervals = event_prediction(features, result["times"], config, penalty=8.0)
    return intervals, worker_seconds


def expected_path(results, split, record_id, method):
    if method == "joint_model":
        return results / "external" / split / record_id / "prediction.csv"
    return results / split / "predictions" / record_id / f"{method}.csv"


def verify_freeze(freeze):
    document = json.loads(Path(freeze).read_text())
    for relative, digest in document["sources"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"Frozen source changed: {relative}")
    if (document["frame_penalty"] != 8 or document["joint_event_penalty"] != 8
            or document["librosa_event_penalty"] != 8
            or document["external_onset_threshold"] != 0.3):
        raise ValueError("Timing settings differ from the frozen methods")
    return file_hash(freeze)


def benchmark(args):
    from threadpoolctl import threadpool_limits
    from .run import read_intervals, save_csv, save_intervals
    from .strum_study import load_records
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    freeze_hash = verify_freeze(args.freeze) if args.freeze else None
    if args.split == "confirmation" and not freeze_hash:
        raise ValueError("Confirmation timing requires --freeze")
    baseline = json.loads((args.results / "baseline_selection.json").read_text())
    hybrid = json.loads((args.results / "hybrid_selection.json").read_text())
    if (baseline["penalty"] != 8 or hybrid["penalties"]["joint"] != 8
            or hybrid["penalties"]["librosa"] != 8
            or baseline["config"] != hybrid["config"]
            or baseline["manifest_sha256"] != file_hash(args.manifest)
            or hybrid["manifest_sha256"] != file_hash(args.manifest)):
        raise ValueError("Timing inputs differ from the selected methods")
    config = baseline["config"]
    records = load_records(args.manifest, args.split)
    if args.recording:
        records = [row for row in records if row["recording"] in args.recording]
    if not records:
        raise ValueError("No requested recordings")
    expected, input_hashes = {}, {}
    for record in records:
        input_hashes[str(record["audio"])] = file_hash(record["audio"])
        for method in METHODS:
            path = expected_path(args.results, args.split, record["id"], method)
            expected[record["id"], method] = read_intervals(path)
            input_hashes[str(path)] = file_hash(path)
    source_hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in sorted((ROOT / "chordrec").glob("*.py"))
                     if path.name in {"strum_timing.py", "strum_external.py", "strum_study.py", "strum_hybrid.py",
                                      "projection.py", "harmonic.py", "audio.py", "model.py", "evaluate.py", "run.py"}}
    jobs = [(row, method) for row in records for method in METHODS]
    random.Random(args.seed).shuffle(jobs)
    args.output.mkdir(parents=True)
    settings = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "split": args.split,
                "seed": args.seed, "rounds": 1, "config": config, "penalty": 8.0,
                "manifest_sha256": file_hash(args.manifest), "freeze_sha256": freeze_hash,
                "source_sha256": source_hashes, "input_sha256": input_hashes,
                "job_order": [[record["id"], method] for record, method in jobs],
                "includes": "Audio reading, resampling, feature construction, automatic onsets and final interval construction. Joint and hybrid include JSON process communication; hybrid runs both branches sequentially.",
                "excludes": "Process startup, imports, model loading, warm-up, input hashing, output checking, scoring and file writing.",
                "cache_policy": "No saved features or events are read during prediction. Library kernels, filesystem cache and the projection's in-memory note dictionary may remain warm.",
                "interpretation": "One descriptive runtime round on one host, using CPU signal processing and CUDA neural inference; not a streaming-latency or same-device algorithm benchmark."}
    rows = []
    with (args.output / "worker.log").open("w") as log, threadpool_limits(limits=1):
        model_worker = ModelWorker(args, log)
        try:
            settings["worker"] = model_worker.context
            settings["worker_startup_seconds"] = model_worker.startup_seconds
            # Warm every execution path before randomizing the measured calls.
            warmups = {}
            for method in METHODS:
                start = time.perf_counter()
                actual, _ = run_method(method, records[0]["audio"], config, model_worker)
                warmups[method] = time.perf_counter() - start
                compare_intervals(actual, expected[records[0]["id"], method])
            settings["pipeline_warmup_seconds"] = warmups
            settings["main_environment"] = environment_info()
            settings["cpu"] = subprocess.check_output(["lscpu"], text=True)
            write_json(args.output / "settings.json", settings)
            for index, (record, method) in enumerate(jobs):
                start = time.perf_counter()
                actual, worker_seconds = run_method(method, record["audio"], config, model_worker)
                elapsed = time.perf_counter() - start
                error = compare_intervals(actual, expected[record["id"], method])
                rows.append({"order": index, "recording": record["recording"], "channel": record["channel"],
                             "method": method, "audio_seconds": record["duration"], "wall_seconds": elapsed,
                             "worker_compute_seconds": worker_seconds, "rtf": elapsed / record["duration"],
                             "intervals": len(actual), "maximum_endpoint_difference_seconds": error,
                             "matches_saved_predictions": True})
                save_intervals(args.output / "predictions" / record["id"] / f"{method}.csv", actual)
                save_csv(args.output / "timing.csv", rows)
                print(f"{index + 1}/{len(jobs)} {record['id']} {method}: {elapsed:.4f} s", flush=True)
        except Exception as error:
            write_json(args.output / "failure.json", {"error": f"{type(error).__name__}: {error}", "completed": len(rows)})
            raise
        finally:
            model_worker.close()
    if args.freeze and verify_freeze(args.freeze) != freeze_hash:
        raise ValueError("Freeze record changed during timing")
    for relative, digest in source_hashes.items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"Source changed during timing: {relative}")
    for path, digest in input_hashes.items():
        if file_hash(path) != digest:
            raise ValueError(f"Input changed during timing: {path}")
    summary = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        wall = sum(row["wall_seconds"] for row in selected)
        duration = sum(row["audio_seconds"] for row in selected)
        summary.append({"method": method, "files": len(selected), "audio_seconds": duration,
                        "wall_seconds": wall, "rtf": wall / duration,
                        "all_predictions_match": all(row["matches_saved_predictions"] for row in selected)})
    save_csv(args.output / "summary.csv", summary)
    write_json(args.output / "timing.json", {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                              "settings_sha256": file_hash(args.output / "settings.json"),
                                              "summary": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("worker", "run"))
    parser.add_argument("--source", type=Path, default=ROOT.parent / "external/strumming-model")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT.parent / "external/strumming-model/checkpoints/wc/step=19000-f1=0.8225.ckpt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--external-python", type=Path, default=ROOT.parent / ".venv-strumming/bin/python")
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/datasets/klangio_gst/manifest.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results/strumming_comparison")
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    parser.add_argument("--recording", action="append")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    for key in THREAD_VARIABLES:
        os.environ[key] = "1"
    if args.stage == "worker":
        worker(args)
    else:
        if not args.output:
            parser.error("run requires --output")
        benchmark(args)


if __name__ == "__main__":
    main()
