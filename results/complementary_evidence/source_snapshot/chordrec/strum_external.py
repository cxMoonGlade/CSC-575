"""Run the released Klangio model and save event and frame predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np


COMMIT = "929e403f3256b055c1eea27064ae39f36905359e"
CHECKPOINT_SHA256 = "80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44"
ROOTS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
CHORD_LABELS = tuple(f"{root}:{quality}" for quality in ("maj", "min") for root in ROOTS)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def event_intervals(times, labels, duration):
    """Hold each event label until the next event, merging repeated labels."""
    times = np.asarray(times, dtype=float)
    labels = list(labels)
    if (not math.isfinite(duration) or duration <= 0 or times.ndim != 1
            or len(times) != len(labels) or not np.all(np.isfinite(times))):
        raise ValueError("Expected finite event times, matching labels and positive duration")
    if any(label not in CHORD_LABELS for label in labels):
        raise ValueError("Expected major/minor event labels")
    events = sorted((float(t), i, label) for i, (t, label) in enumerate(zip(times, labels))
                    if 0 <= t < duration)
    by_time = {}
    for timestamp, _, label in events:
        by_time[timestamp] = label
    changes = [(0.0, "N")]
    for timestamp, label in by_time.items():
        if timestamp == changes[-1][0]:
            changes[-1] = (timestamp, label)
        elif label != changes[-1][1]:
            changes.append((timestamp, label))
    return [(start, changes[i + 1][0] if i + 1 < len(changes) else float(duration), label)
            for i, (start, label) in enumerate(changes)]


def crop_frame_outputs(chord_scores, strum_scores, duration, fps):
    """Retain frame centres strictly before the end of the audio."""
    chord_scores, strum_scores = np.asarray(chord_scores), np.asarray(strum_scores)
    if (not math.isfinite(duration) or duration <= 0 or not math.isfinite(fps) or fps <= 0
            or chord_scores.ndim != 2 or chord_scores.shape[1] != 24
            or strum_scores.shape != (len(chord_scores), 3)
            or not np.all(np.isfinite(chord_scores)) or not np.all(np.isfinite(strum_scores))):
        raise ValueError("Expected finite 24-class chord and 3-class strum scores")
    times = np.arange(len(chord_scores), dtype=float) / fps
    valid = times < duration
    return times[valid], chord_scores[valid], strum_scores[valid]


def load_model(source, checkpoint, device="cuda", threads=1):
    """Load the pinned checkpoint in a separate inference environment."""
    if threads < 1:
        raise ValueError("threads must be positive")
    checkpoint, source = Path(checkpoint).resolve(), Path(source).resolve()
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint does not match the released LFS object")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(source))
    from klangio.modules.strumming_crnn.lit import LitRegressionWithChordsCRNN
    from klangio.modules.strumming_crnn.constants import IDX_TO_CHORD
    model_labels = tuple(IDX_TO_CHORD[i].replace("-major", ":maj").replace("-minor", ":min")
                         for i in range(24))
    if model_labels != CHORD_LABELS:
        raise ValueError("External label order differs from the adapter")
    start = time.perf_counter()
    model = LitRegressionWithChordsCRNN.load_from_checkpoint(
        str(checkpoint), map_location="cpu", weights_only=True).to(device).eval()
    _synchronize(device)
    elapsed = time.perf_counter() - start
    source_hashes = {str(p.relative_to(source)): file_hash(p)
                     for p in sorted((source / "klangio").rglob("*.py"))}
    context = {
        "source_commit": COMMIT, "source_path": str(source), "source_sha256": source_hashes,
        "checkpoint_path": str(checkpoint), "checkpoint_sha256": CHECKPOINT_SHA256,
        "torch_version": torch.__version__, "device": device,
        "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
        "cpu_threads": threads, "model_loading_seconds": elapsed,
        "adapter_sha256": file_hash(__file__), "chord_labels": CHORD_LABELS,
        "sample_rate": int(model.hparams.sample_rate),
        "fps": float(model.hparams.frames_per_second),
        "segment_seconds": float(model.hparams.segment_seconds),
        "score_type": "Independent sigmoid outputs; scores do not sum to one.",
        "training_note": "Released synthetic-pretrained, phone/pickup-finetuned checkpoint; public test split used for validation.",
    }
    return model, context


def _synchronize(device):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)


def warmup(model, context):
    """Initialize numerical kernels using ten seconds of zero audio."""
    import torch
    start = time.perf_counter()
    samples = int(context["sample_rate"] * context["segment_seconds"])
    with torch.inference_mode():
        model(torch.zeros((1, samples), device=context["device"]))
    _synchronize(context["device"])
    return time.perf_counter() - start


def predict_audio(model, context, audio, output, threshold=0.3):
    """Save official frame scores and automatically detected strum events."""
    import librosa
    import soundfile as sf
    import torch
    from klangio.modules.strumming_crnn.infer_utils import enframe, forward, deframe
    from klangio.modules.strumming_crnn.lit import (
        get_binarized_output_from_regression, strum_detection_wc,
    )
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("onset threshold must be between zero and one")
    audio, output = Path(audio).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    audio_sha256 = file_hash(audio)
    _synchronize(context["device"])
    start = time.perf_counter()
    info = sf.info(audio)
    duration = info.frames / info.samplerate
    waveform, _ = librosa.load(audio, sr=context["sample_rate"], mono=True)
    load_seconds = time.perf_counter() - start
    frame_start = time.perf_counter()
    segment_samples = int(context["sample_rate"] * context["segment_seconds"])
    padding = int(np.ceil(len(waveform) / segment_samples)) * segment_samples - len(waveform)
    padded = np.concatenate((waveform[None, :], np.zeros((1, padding))), axis=1)
    segments = enframe(padded, segment_samples)
    enframe_seconds = time.perf_counter() - frame_start
    network_start = time.perf_counter()
    with torch.inference_mode():
        segment_outputs = forward(model, segments, batch_size=1)
    _synchronize(context["device"])
    network_seconds = time.perf_counter() - network_start
    post_start = time.perf_counter()
    raw = {key: deframe(values)[:len(waveform)] for key, values in segment_outputs.items()}
    onset, shift = get_binarized_output_from_regression(
        raw["reg_strums_output"], threshold=threshold, neighbour=2)
    raw_times, raw_actions, raw_labels = strum_detection_wc(
        onset, shift, raw["chords_output"], context["fps"])
    order = sorted((i for i, t in enumerate(raw_times) if 0 <= t < duration),
                   key=lambda i: (raw_times[i], i))
    times = np.asarray([raw_times[i] for i in order], dtype=float)
    actions = np.asarray([raw_actions[i] for i in order])
    labels = np.asarray([raw_labels[i] for i in order])
    indices = np.rint(times * context["fps"]).astype(int)
    event_scores = raw["chords_output"][indices]
    intervals = event_intervals(times, labels, duration)
    frame_times, chord_scores, strum_scores = crop_frame_outputs(
        raw["chords_output"], raw["reg_strums_output"], duration, context["fps"])
    post_seconds = time.perf_counter() - post_start
    total_seconds = time.perf_counter() - start
    output.mkdir(parents=True)
    np.savez_compressed(output / "raw_outputs.npz", **raw,
                        event_times=np.asarray(raw_times), event_actions=np.asarray(raw_actions),
                        event_labels=np.asarray(raw_labels), fps=context["fps"])
    np.savez_compressed(output / "frames.npz", times=frame_times,
                        chord_scores=chord_scores, strum_scores=strum_scores,
                        chord_labels=np.asarray(CHORD_LABELS), fps=context["fps"], duration=duration)
    np.savez_compressed(output / "events.npz", times=times, actions=actions, labels=labels,
                        indices=indices, chord_scores=event_scores,
                        chord_labels=np.asarray(CHORD_LABELS))
    with (output / "events.csv").open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("time", "action", "label", "index"))
        writer.writerows(zip(times, actions, labels, indices))
    with (output / "prediction.csv").open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("start", "end", "label"))
        writer.writerows(intervals)
    metadata = dict(context, audio_path=str(audio), audio_sha256=audio_sha256,
                    original_sample_rate=info.samplerate, duration=duration,
                    onset_threshold=threshold, events=len(times),
                    excluded_padded_events=len(raw_times) - len(times),
                    raw_frames=len(raw["chords_output"]), retained_frames=len(frame_times),
                    audio_loading_resampling_seconds=load_seconds,
                    enframe_seconds=enframe_seconds, network_including_spectrogram_seconds=network_seconds,
                    postprocessing_seconds=post_seconds, audio_to_intervals_seconds=total_seconds,
                    runtime_excludes="Model loading, warm-up, hashing, scoring and output writing.",
                    interval_convention="N before the first event; hold each label until the next event or audio end.")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    stems = [p.stem for p in args.audio]
    if len(set(stems)) != len(stems):
        parser.error("Audio filenames must have distinct stems")
    if args.output.exists():
        parser.error("Use a new output directory")
    model, context = load_model(args.source, args.checkpoint, args.device, args.threads)
    context["warmup_seconds"] = warmup(model, context)
    for audio in args.audio:
        metadata = predict_audio(model, context, audio, args.output / audio.stem, args.threshold)
        print(json.dumps({"audio": audio.name, "events": metadata["events"],
                          "seconds": metadata["audio_to_intervals_seconds"]}), flush=True)
    (args.output / "run.json").write_text(json.dumps(dict(context, audio=[str(p) for p in args.audio]),
                                                     indent=2) + "\n")


if __name__ == "__main__":
    main()
