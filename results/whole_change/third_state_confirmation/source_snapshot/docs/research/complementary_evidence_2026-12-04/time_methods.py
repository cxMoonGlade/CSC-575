"""Time fresh audio-to-interval predictions and check their saved outputs."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
THREAD_ENV = {name: "1" for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS")}
os.environ.update(THREAD_ENV)
METHODS = ("joint_model", "relative")


def predict_neural(model, context, audio, include_scores):
    """Recompute the official event path without reading saved predictions."""
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from klangio.modules.strumming_crnn.infer_utils import enframe, forward, deframe
    from klangio.modules.strumming_crnn.lit import get_binarized_output_from_regression, strum_detection_wc
    from chordrec.strum_external import _synchronize, event_intervals

    _synchronize(context["device"])
    begin = time.perf_counter()
    info = sf.info(audio)
    duration = info.frames / info.samplerate
    waveform, _ = librosa.load(audio, sr=context["sample_rate"], mono=True)
    loaded = time.perf_counter()
    segment_samples = int(context["sample_rate"] * context["segment_seconds"])
    padding = int(np.ceil(len(waveform) / segment_samples)) * segment_samples - len(waveform)
    padded = np.concatenate((waveform[None, :], np.zeros((1, padding))), axis=1)
    segments = enframe(padded, segment_samples)
    prepared = time.perf_counter()
    with torch.inference_mode():
        outputs = forward(model, segments, batch_size=1)
    _synchronize(context["device"])
    forwarded = time.perf_counter()
    raw = {key: deframe(values)[:len(waveform)] for key, values in outputs.items()}
    onset, shift = get_binarized_output_from_regression(
        raw["reg_strums_output"], threshold=0.3, neighbour=2)
    raw_times, _, raw_labels = strum_detection_wc(onset, shift, raw["chords_output"], context["fps"])
    order = sorted((i for i, t in enumerate(raw_times) if 0 <= t < duration),
                   key=lambda i: (raw_times[i], i))
    times = np.asarray([raw_times[i] for i in order], dtype=float)
    labels = [str(raw_labels[i]) for i in order]
    result = {"duration": duration, "intervals": event_intervals(times, labels, duration)}
    if include_scores:
        indices = np.rint(times * context["fps"]).astype(int)
        result.update(times=times.tolist(), scores=raw["chords_output"][indices].tolist())
    ended = time.perf_counter()
    result["timing"] = {
        "neural_audio_read_resample_seconds": loaded - begin,
        "neural_padding_enframe_seconds": prepared - loaded,
        "neural_network_spectrogram_seconds": forwarded - prepared,
        "neural_event_decode_seconds": ended - forwarded,
        "neural_compute_seconds": ended - begin,
    }
    return result


def worker(args):
    from threadpoolctl import threadpool_limits
    with contextlib.redirect_stdout(sys.stderr), threadpool_limits(limits=1):
        import torch
        from chordrec.strum_external import load_model, warmup
        from chordrec.strum_timing import environment_info
        torch.set_num_interop_threads(1)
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
                result = predict_neural(model, context, Path(request["audio"]), request["scores"])
            print(json.dumps(result, allow_nan=False), flush=True)
        except Exception as error:
            print(json.dumps({"error": f"{type(error).__name__}: {error}"}), flush=True)


class ModelWorker:
    def __init__(self, args, log):
        command = [str(args.external_python), str(SCRIPT), "worker", "--source", str(args.source),
                   "--checkpoint", str(args.checkpoint), "--device", args.device]
        began = time.perf_counter()
        self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, text=True, bufsize=1, env=os.environ.copy())
        try:
            self.context = self.receive()["ready"]
        except Exception:
            self.close()
            raise
        self.startup_seconds = time.perf_counter() - began

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("External worker stopped; see worker.log")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def predict(self, audio, include_scores):
        self.process.stdin.write(json.dumps({"audio": str(audio), "scores": include_scores}) + "\n")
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
    import numpy as np
    from chordrec.complement_decode import projection_cells, constrained_path, path_intervals
    from chordrec.projection import extract_projected_features
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    begin = time.perf_counter()
    neural = model_worker.predict(audio, method == "relative")
    neural_received = time.perf_counter()
    components = dict(neural["timing"], neural_worker_wall_seconds=neural_received - begin,
                      projection_audio_features_seconds=0.0, projection_cells_seconds=0.0,
                      constrained_path_seconds=0.0, path_intervals_seconds=0.0)
    if method == "joint_model":
        intervals = neural["intervals"]
    else:
        features = extract_projected_features(audio, config)
        features["chroma"] = features["harmonic"]
        extracted = time.perf_counter()
        onsets = np.asarray(neural["times"], dtype=float)
        scores = np.asarray(neural["scores"], dtype=float).reshape((-1, 24))
        projection = projection_cells(features, onsets)
        pooled = time.perf_counter()
        path = constrained_path(scores, projection, "relative")
        decoded = time.perf_counter()
        intervals = path_intervals(onsets, path, float(features["duration"]))
        ended = time.perf_counter()
        components.update(projection_audio_features_seconds=extracted - neural_received,
                          projection_cells_seconds=pooled - extracted,
                          constrained_path_seconds=decoded - pooled,
                          path_intervals_seconds=ended - decoded)
    components["wall_seconds"] = time.perf_counter() - begin
    return intervals, components


def verify_freeze(path, manifest):
    from chordrec.complement_study import check_freeze
    from chordrec.strum_study import file_hash
    if path.name != "freeze.json":
        raise ValueError("Use the study's freeze.json")
    document = check_freeze(path.parent)
    if document["confirmation_manifest_sha256"] != file_hash(manifest):
        raise ValueError("Timing manifest differs from the frozen confirmation manifest")
    return file_hash(path)


def benchmark(args):
    from threadpoolctl import threadpool_limits
    from chordrec.run import read_intervals, save_csv, save_intervals, save_json
    from chordrec.strum_study import file_hash, load_records
    from chordrec.strum_timing import compare_intervals, environment_info

    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    if args.split == "confirmation" and not args.freeze:
        raise ValueError("Confirmation timing requires a frozen method")
    freeze_hash = verify_freeze(args.freeze, args.manifest) if args.freeze else None
    if args.freeze:
        frozen = json.loads(args.freeze.read_text())
        if file_hash(args.checkpoint) != frozen["checkpoint_sha256"]:
            raise ValueError("Timing checkpoint differs from the frozen checkpoint")
        for name, digest in frozen["external_sources"].items():
            if file_hash(args.source / name) != digest:
                raise ValueError(f"Timing model source differs: {name}")
    config = json.loads(args.config.read_text())["config"]
    records = load_records(args.manifest, args.split)
    if args.recording:
        records = [row for row in records if row["recording"] in args.recording]
    records.sort(key=lambda row: (row["recording"], row["channel"]))
    if not records:
        raise ValueError("No requested recordings")
    prediction_root = args.prediction_root or args.study / args.split / "predictions"
    expected, input_hashes = {}, {}
    for record in records:
        input_hashes[str(record["audio"])] = file_hash(record["audio"])
        for method in METHODS:
            path = prediction_root / record["id"] / f"{method}.csv"
            expected[record["id"], method] = read_intervals(path)
            input_hashes[str(path)] = file_hash(path)
    for path in (args.manifest, args.config, args.checkpoint):
        input_hashes[str(path)] = file_hash(path)
    source_paths = [SCRIPT, *(ROOT / "chordrec" / f"{name}.py" for name in (
        "complement_decode", "projection", "harmonic", "audio", "model", "strum_external",
        "strum_study", "strum_timing", "run"))]
    source_hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in source_paths}
    jobs = [(record, method) for index, record in enumerate(records)
            for method in (METHODS if index % 2 == 0 else METHODS[::-1])]
    args.output.mkdir(parents=True)
    settings = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "split": args.split,
        "rounds": 1, "config": config, "freeze_sha256": freeze_hash,
        "source_sha256": source_hashes, "input_sha256": input_hashes,
        "job_order": [[row["id"], method] for row, method in jobs],
        "order_policy": "Sorted recording and channel IDs; reverse the two method calls on each successive audio file.",
        "includes": "Audio reads, resampling, neural spectrogram/inference/event decoding, process communication, and final intervals. Relative also computes projection features, onset-cell means and the constrained path. Both branches are recomputed on every relative call.",
        "excludes": "Process startup, imports, model loading, warm-up, hashing, output checks, scoring and file writing.",
        "cache_policy": "No saved features or onset arrays enter prediction. Filesystem caches, numerical kernels and the in-memory projection dictionary may remain warm. Simple onsets are not computed.",
        "interpretation": "One descriptive timing round with CPU feature processing and GPU neural inference; offline throughput, not streaming latency.",
    }
    rows = []
    with (args.output / "worker.log").open("w") as log, threadpool_limits(limits=1):
        model_worker = ModelWorker(args, log)
        try:
            settings["worker"] = model_worker.context
            settings["worker_startup_seconds"] = model_worker.startup_seconds
            warmups = {}
            for method in METHODS:
                actual, components = run_method(method, records[0]["audio"], config, model_worker)
                compare_intervals(actual, expected[records[0]["id"], method], tolerance=0.0)
                warmups[method] = components
            settings["pipeline_warmup"] = warmups
            settings["main_environment"] = environment_info()
            settings["cpu"] = subprocess.check_output(["lscpu"], text=True)
            save_json(args.output / "settings.json", settings)
            for index, (record, method) in enumerate(jobs):
                actual, components = run_method(method, record["audio"], config, model_worker)
                error = compare_intervals(actual, expected[record["id"], method], tolerance=0.0)
                rows.append({"order": index, "recording": record["recording"], "channel": record["channel"],
                             "method": method, "audio_seconds": record["duration"], **components,
                             "runtime_over_audio": components["wall_seconds"] / record["duration"],
                             "intervals": len(actual), "maximum_endpoint_difference_seconds": error,
                             "matches_saved_predictions": True})
                save_intervals(args.output / "predictions" / record["id"] / f"{method}.csv", actual)
                save_csv(args.output / "per_file.csv", rows)
                print(f"{index + 1}/{len(jobs)} {record['id']} {method}: {components['wall_seconds']:.4f} s",
                      flush=True)
        except Exception as error:
            save_json(args.output / "failure.json", {"error": f"{type(error).__name__}: {error}",
                                                     "completed": len(rows)})
            raise
        finally:
            model_worker.close()
    if args.freeze and verify_freeze(args.freeze, args.manifest) != freeze_hash:
        raise ValueError("Freeze changed during timing")
    for path, digest in {**source_hashes, **input_hashes}.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"Input or source changed during timing: {path}")
    summary = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        totals = {key: sum(row[key] for row in selected)
                  for key in rows[0] if key.endswith("_seconds") and key != "maximum_endpoint_difference_seconds"}
        summary.append({"method": method, "audio_files": len(selected), **totals,
                        "runtime_over_audio": totals["wall_seconds"] / totals["audio_seconds"],
                        "all_predictions_exact": True})
    save_csv(args.output / "summary.csv", summary)
    save_json(args.output / "verification.json", {"calls": len(rows), "all_predictions_exact": True,
                                                  "source_and_input_hashes_unchanged": True,
                                                  "freeze_sha256": freeze_hash})
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "worker"))
    parser.add_argument("--source", type=Path, default=ROOT.parent / "external/strumming-model")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--external-python", type=Path, default=ROOT.parent / ".venv-strumming/bin/python")
    parser.add_argument("--study", type=Path, default=ROOT / "results/complementary_evidence")
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/datasets/klangio_complementarity/manifest.json")
    parser.add_argument("--config", type=Path, default=ROOT / "results/strumming_comparison/baseline_selection.json")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--split", choices=("development", "confirmation"), default="confirmation")
    parser.add_argument("--prediction-root", type=Path)
    parser.add_argument("--recording", action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "results/complementary_evidence/timing")
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or args.source / "checkpoints/wc/step=19000-f1=0.8225.ckpt"
    worker(args) if args.command == "worker" else benchmark(args)


if __name__ == "__main__":
    main()
