"""Audit fixed central spectra and source labels in three exposed cases."""
from __future__ import annotations

import argparse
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
from chordrec.run import read_intervals, save_csv, save_json
from chordrec.strum_data import git_blob_sha, read_strums, reference_intervals

SR, WINDOW, FFT = 22050, 4096, 8192
PCS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
DATASETS = {"onset_confirmation_exposed": ("klangio_onset_mechanisms", "results/onset_mechanisms/external/confirmation"),
            "confirmation": ("klangio_complementarity", "results/complementary_evidence/external/confirmation")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peaks(spectrum):
    indices, _ = find_peaks(spectrum)
    indices = [int(i) for i in indices if 65 <= i * SR / FFT <= 2095]
    indices = sorted(indices, key=lambda i: (-spectrum[i], i))[:20]
    result = []
    for rank, i in enumerate(indices, 1):
        values = np.log(np.maximum(spectrum[i - 1:i + 2], 1e-30))
        curvature = values[0] - 2 * values[1] + values[2]
        offset = .5 * (values[0] - values[2]) / curvature if curvature else 0
        hz = (i + np.clip(offset, -.5, .5)) * SR / FFT
        midi_float = 69 + 12 * np.log2(hz / 440)
        midi = int(round(midi_float))
        result.append({"rank": rank, "frequency_hz": float(hz),
                       "relative_magnitude": float(spectrum[i] / spectrum[indices[0]]),
                       "nearest_note": f"{PCS[midi % 12]}{midi // 12 - 1}",
                       "cents_from_note": float(100 * (midi_float - midi))})
    for peak in result:
        alternatives = []
        for lower in result:
            if lower["frequency_hz"] >= peak["frequency_hz"]:
                continue
            for number in range(2, 9):
                expected = number * lower["frequency_hz"]
                residual = 1200 * np.log2(peak["frequency_hz"] / expected)
                alternatives.append((abs(residual), residual, number, lower))
        if alternatives:
            _, residual, number, lower = min(alternatives, key=lambda r: (r[0], r[2], r[3]["rank"]))
            peak.update(possible_parent_note=lower["nearest_note"], possible_parent_hz=lower["frequency_hz"],
                        possible_harmonic_number=number, harmonic_residual_cents=float(residual),
                        possible_parent_relative_magnitude=lower["relative_magnitude"])
        else:
            peak.update(possible_parent_note=None, possible_parent_hz=None, possible_harmonic_number=None,
                        harmonic_residual_cents=None, possible_parent_relative_magnitude=None)
    return result


def overlapping(reference, start, end):
    return {label: sum(max(0, min(end, b) - max(start, a)) for a, b, x in reference if x == label)
            for label in sorted({x for a, b, x in reference if b > start and a < end})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/diagnostic/anchor_spectral_audit")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh diagnostic output")
    row_path = ROOT / "results/whole_change/diagnostic/anchor_reliability/episode_rows.csv"
    with row_path.open() as stream:
        cases = [r for r in csv.DictReader(stream) if r["both_flank_candidate"] == "True"
                 and r["observable_anchor_agreement"] == "both_agree" and r["isolated_effect"] == "harms"]
    if len(cases) != 3:
        raise ValueError("Expected the three fixed cases")
    planned = []
    for case_index, row in enumerate(cases):
        windows = []
        for role in ("left", "middle", "right"):
            a, b = float(row[role + "_start"]), float(row[role + "_end"])
            centre = (a + b) / 2
            first_sample = int(round(centre * SR)) - WINDOW // 2
            start, end = first_sample / SR, (first_sample + WINDOW) / SR
            if not a < start < end < b:
                raise ValueError("Fixed central FFT support leaves a selected neural run")
            windows.append({"role": role, "run_start": a, "run_end": b, "start": start, "end": end,
                            "first_sample": first_sample, "original_run_label": row["b"] if role == "middle" else row["a"],
                            "saved_full_run_projection_top1": row[role + "_projection_top1"],
                            "saved_full_run_projection_a_minus_b": float(row[role + "_projection_a_minus_b"])})
        planned.append({"case_id": case_index + 1, "selected_channel": row["channel"], "recording": row["recording"],
                        "stratum": row["stratum"], "a": row["a"], "b": row["b"], "windows": windows})
    args.output.mkdir(parents=True)
    save_json(args.output / "fixed_windows.json", planned)
    inputs = {str(row_path.relative_to(ROOT)): digest(row_path)}
    results, peak_rows, source_checks = [], [], []
    for case in planned:
        dataset, external = DATASETS[case["stratum"]]
        manifest_path = ROOT / "docs/datasets" / dataset / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        record = next(r for r in manifest["records"] if r["recording"] == case["recording"])
        annotation_path = ROOT / record["annotation"]
        if digest(annotation_path) != record["annotation_sha256"]:
            raise ValueError("Original annotation hash differs")
        original_events = read_strums(annotation_path)
        for path in (manifest_path, annotation_path):
            inputs[str(path.relative_to(ROOT))] = digest(path)
        for channel in ("phone", "line"):
            audio = ROOT / record[f"{channel}_audio"]
            if git_blob_sha(audio.read_bytes()) != record["source_audio"][channel]["git_blob"]:
                raise ValueError("Audio differs from the fixed original source")
            raw, sample_rate = sf.read(audio, dtype="float32", always_2d=True)
            y = raw.mean(axis=1)
            duration = len(y) / sample_rate
            if sample_rate != SR:
                y = librosa.resample(y, orig_sr=sample_rate, target_sr=SR, res_type="soxr_hq")
            folder = ROOT / "results/complementary_evidence" / case["stratum"] / "predictions" / f"{case['recording']}_{channel}"
            ref_path, model_path = folder / "reference.csv", folder / "joint_model.csv"
            reference = read_intervals(ref_path)
            rebuilt = reference_intervals(original_events, duration=duration, max_gap=2.0)
            if rebuilt != reference:
                raise ValueError("Saved continuous references differ from the source reconstruction")
            neural_intervals = read_intervals(model_path)
            event_path = ROOT / external / f"{case['recording']}_{channel}" / "events.npz"
            with np.load(event_path, allow_pickle=False) as data:
                event_times, event_labels = data["times"].copy(), data["labels"].copy()
            for path in (audio, ref_path, model_path, event_path):
                inputs[str(path.relative_to(ROOT))] = digest(path)
            source_checks.append({"case_id": case["case_id"], "recording": case["recording"], "channel": channel,
                                  "audio_git_blob_matches": True, "annotation_sha256_matches": True,
                                  "reference_reconstruction_exact": True})
            for window in case["windows"]:
                start, end = window["start"], window["end"]
                segment = y[window["first_sample"]:window["first_sample"] + WINDOW]
                if len(segment) != WINDOW:
                    raise ValueError("Incomplete FFT window")
                spectrum = np.abs(np.fft.rfft(segment * np.hanning(WINDOW), n=FFT))
                peak = peaks(spectrum)
                identity = {"case_id": case["case_id"], "recording": case["recording"],
                            "selected_channel": case["selected_channel"], "channel": channel, "role": window["role"]}
                selected = (event_times >= start) & (event_times < end)
                nearby = [event for event in original_events if start - .5 <= event.time <= end + .5]
                row = {**identity, **window, "a": case["a"], "b": case["b"],
                       "reference_overlap_seconds": overlapping(reference, start, end),
                       "neural_interval_overlap_seconds": overlapping(neural_intervals, start, end),
                       "original_events_near_window": [{"time": e.time, "source_label": e.source_label,
                                                        "normalized_label": e.label, "direction": e.direction} for e in nearby],
                       "neural_events_in_window": [{"time": float(t), "label": str(label)}
                                                   for t, label in zip(event_times[selected], event_labels[selected])],
                       "raw_peaks": peak,
                       "projection_context_channel": case["selected_channel"]}
                results.append(row)
                peak_rows.extend({**identity, **p} for p in peak)
                np.savez_compressed(args.output / f"case{case['case_id']}_{channel}_{window['role']}.npz",
                                    frequency_hz=np.fft.rfftfreq(FFT, 1 / SR), spectrum=spectrum)
    save_csv(args.output / "peaks.csv", peak_rows)
    protocol = Path(__file__).with_name("anchor_spectral_protocol.json")
    save_json(args.output / "inspection.json", {
        "selection": "All three harmful both-anchor-agreement candidates, selected before spectral inspection.",
        "scope": "Post-diagnostic source consistency audit of exposed audio; no prediction or label changes.",
        "settings": {"sample_rate": SR, "window_samples": WINDOW, "fft_points": FFT, "window": "hann",
                     "window_seconds": WINDOW / SR, "native_bin_spacing_hz": SR / WINDOW,
                     "zero_padded_bin_spacing_hz": SR / FFT, "frequency_range_hz": [65, 2095], "peaks": 20},
        "harmonic_interpretation": "Nearest integer-ratio candidates are reported, not assigned as true fundamentals. Nearby notes and overlapping harmonics can affect each peak.",
        "support_caveat": "Raw FFT uses only the fixed central 4096 samples. Saved projection values use the entire original selected-channel run and pre-existing longer-window features.",
        "source_checks": source_checks, "windows": results, "input_sha256": inputs,
        "protocol_sha256": digest(protocol), "script_sha256": digest(Path(__file__)),
        "versions": {"numpy": np.__version__, "librosa": librosa.__version__, "soundfile": sf.__version__}})
    for row in results:
        print(row["case_id"], row["recording"], row["channel"], row["role"],
              f"{row['start']:.3f}-{row['end']:.3f}", "reference", row["reference_overlap_seconds"],
              "top", [(p["nearest_note"], round(p["frequency_hz"], 1), round(p["relative_magnitude"], 2)) for p in row["raw_peaks"][:8]])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
