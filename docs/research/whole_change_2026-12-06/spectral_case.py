"""Inspect raw spectral content in one exposed, contradictory chord excursion."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import librosa
import numpy as np
from scipy.signal import find_peaks
import soundfile as sf
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
STUDY = ROOT / "results/complementary_evidence"
OUT = ROOT / "results/whole_change/spectral_case"
SR, FFT, HOP = 22050, 8192, 512
PCS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def intervals(path):
    with path.open() as stream:
        return [(float(r["start"]), float(r["end"]), r["label"]) for r in csv.DictReader(stream)]


def mean_cells(times, values, duration, start, end):
    edges = np.r_[0, (times[:-1] + times[1:]) / 2, duration]
    weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
    return values @ weights / weights.sum()


def load_existing_projection(audio_hash):
    cache = ROOT / "docs/datasets/klangio_complementarity/features"
    for metadata in sorted(cache.glob("*/metadata.json")):
        info = json.loads(metadata.read_text())
        if info["specification"]["audio_sha256"] == audio_hash:
            path = metadata.with_name("features.npz")
            if digest(path) != info["archive_sha256"]:
                raise ValueError("Projection cache differs from its metadata")
            with np.load(path, allow_pickle=False) as data:
                return {key: data[key].copy() for key in data.files}, path
    raise FileNotFoundError("Existing projection cache required; no feature recomputation is permitted")


def raw_peaks(spectrum, frequencies):
    candidates, _ = find_peaks(spectrum)
    candidates = [i for i in candidates if 65 <= frequencies[i] <= 2095]
    top = sorted(candidates, key=lambda i: (-spectrum[i], i))[:20]
    rows = []
    for i in top:
        log_values = np.log(np.maximum(spectrum[i - 1:i + 2], 1e-30))
        curvature = log_values[0] - 2 * log_values[1] + log_values[2]
        offset = 0.5 * (log_values[0] - log_values[2]) / curvature if curvature else 0.0
        hz = (i + np.clip(offset, -0.5, 0.5)) * SR / FFT
        midi_float = 69 + 12 * np.log2(hz / 440)
        midi = int(round(midi_float))
        rows.append({"frequency_hz": float(hz), "magnitude_relative_to_largest_peak": float(spectrum[i] / spectrum[top[0]]),
                     "nearest_equal_tempered_note": f"{PCS[midi % 12]}{midi // 12 - 1}",
                     "midi": midi, "cents_from_nearest_note": float(100 * (midi_float - midi))})
    return rows


def main():
    if OUT.exists():
        raise FileExistsError("Use a new diagnostic directory")
    reference_path = STUDY / "confirmation/predictions/recording_4028_phone/reference.csv"
    neural_path = STUDY / "confirmation/predictions/recording_4028_phone/joint_model.csv"
    reference, neural = intervals(reference_path), intervals(neural_path)
    middle = next(i for i, row in enumerate(neural) if abs(row[0] - 10.06527328491211) < 1e-9)
    runs = neural[middle - 1:middle + 2]
    if [row[2] for row in runs] != ["F:maj", "C:maj", "F:maj"]:
        raise ValueError("The saved illustrative episode changed")
    windows = []
    for name, (a, b, label) in zip(("left_anchor", "middle", "right_anchor"), runs):
        centre = (a + b) / 2
        if b - a <= 1 + FFT / SR:
            raise ValueError("A central second with full FFT support must fit inside each run")
        start, end = centre - 0.5, centre + 0.5
        windows.append({"name": name, "run_start": a, "run_end": b, "neural_run_label": label,
                        "start": start, "end": end,
                        "reference_overlap_seconds": {c: sum(max(0, min(end, y) - max(start, x))
                                                               for x, y, z in reference if z == c)
                                                      for c in sorted({r[2] for r in reference})}})
    OUT.mkdir(parents=True)
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in (reference_path, neural_path)}
    results, peak_rows, pc_rows = [], [], []
    for channel in ("phone", "line"):
        audio = ROOT / f"docs/datasets/klangio_complementarity/audio/recording_4028_{channel}.wav"
        events = STUDY / f"external/confirmation/recording_4028_{channel}/events.npz"
        audio_hash = digest(audio)
        projected, cache = load_existing_projection(audio_hash)
        for path in (audio, events, cache):
            inputs[str(path.relative_to(ROOT))] = digest(path)
        samples, sr = sf.read(audio, dtype="float32", always_2d=True)
        y = samples.mean(axis=1)
        duration = len(y) / sr
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        spec = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP, window="hann", center=True, pad_mode="constant"))
        times = np.arange(spec.shape[1]) * HOP / SR
        cqt = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(36),
                                n_bins=60, bins_per_octave=12, tuning=0.0, window="hann"))
        cqt_times = np.arange(cqt.shape[1]) * HOP / SR
        with np.load(events, allow_pickle=False) as data:
            event_times, event_labels = data["times"].copy(), data["labels"].copy()
        for window in windows:
            start, end = window["start"], window["end"]
            selected = (times >= start) & (times < end)
            mean_spectrum = np.mean(spec[:, selected], axis=1)
            cq = mean_cells(cqt_times, cqt, duration, start, end)
            cq_pcs = np.zeros(12)
            np.add.at(cq_pcs, np.arange(36, 96) % 12, cq)
            proj = mean_cells(projected["times"], projected["chroma"], duration, start, end)
            pc_projection = proj / proj.sum()
            pc_cqt = cq_pcs / cq_pcs.sum()
            peaks = raw_peaks(mean_spectrum, librosa.fft_frequencies(sr=SR, n_fft=FFT))
            event_subset = event_labels[(event_times >= start) & (event_times < end)]
            identity = {"channel": channel, "window": window["name"]}
            for rank, peak in enumerate(peaks, 1):
                peak_rows.append({**identity, "rank": rank, **peak})
            for pc in range(12):
                pc_rows.append({**identity, "pitch_class": PCS[pc],
                                "projection_l1_fraction": float(pc_projection[pc]),
                                "cqt_l1_fraction": float(pc_cqt[pc])})
            top_notes = sorted(range(60), key=lambda i: (-cq[i], i))[:12]
            results.append({**identity, **window,
                            "projection_C_minus_F": float((proj[4] + proj[7] - proj[5] - proj[9]) / np.sqrt(3)),
                            "projection_tuning_semitones": float(projected["tuning"]),
                            "raw_peaks": peaks,
                            "cqt_top_notes": [{"note": f"{PCS[(36+i) % 12]}{(36+i) // 12 - 1}",
                                               "relative_magnitude": float(cq[i] / cq.max())} for i in top_notes],
                            "neural_events_in_window": {str(label): int(np.sum(event_subset == label))
                                                        for label in sorted(set(event_subset))}})
            np.savez_compressed(OUT / f"{channel}_{window['name']}_spectra.npz",
                                frequency_hz=librosa.fft_frequencies(sr=SR, n_fft=FFT),
                                mean_stft_magnitude=mean_spectrum, mean_cqt_magnitude=cq,
                                mean_projection_chroma=proj)
    document = {"selection": "One previously identified harmful ABA example, selected after the failed diagnostic; not representative.",
                "window_policy": "One central second of each of the three original phone-model runs; identical times used for pickup. Fixed before spectral inspection. Each window plus FFT half-width lies inside its neural run.",
                "spectral_settings": {"sample_rate": SR, "n_fft": FFT, "hop_length": HOP,
                                      "window": "hann", "peak_range_hz": [65, 2095], "top_peaks": 20,
                                      "peak_interpolation": "Three-bin log-magnitude parabola, offset clipped to half a bin.",
                                      "cqt_midi_range": [36, 95], "cqt_bins_per_octave": 12,
                                      "cqt_tuning": 0.0},
                "interpretation": "FFT peaks and CQT magnitudes are spectral components, not verified note fundamentals or chord labels. Harmonics, mixed notes and annotation mismatch remain possible. Projection scores and neural event labels are saved-model evidence, not acoustic truth.",
                "new_neural_inference": False, "new_projection_extraction": False,
                "source_sha256": digest(__file__), "input_sha256": inputs,
                "versions": {"numpy": np.__version__, "librosa": librosa.__version__}, "windows": results}
    (OUT / "inspection.json").write_text(json.dumps(document, indent=2) + "\n")
    for name, rows in (("peaks.csv", peak_rows), ("pitch_classes.csv", pc_rows)):
        with (OUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    for row in results:
        print(row["channel"], row["window"], f"{row['start']:.3f}-{row['end']:.3f}",
              "projection C-F", round(row["projection_C_minus_F"], 4),
              "raw top", [(p["nearest_equal_tempered_note"], round(p["frequency_hz"], 2)) for p in row["raw_peaks"][:8]],
              "CQT top", [p["note"] for p in row["cqt_top_notes"][:8]])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
