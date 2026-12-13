"""Inspect fixed full-run spectra for all 13 reference-defined false excursions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.signal import find_peaks
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.run import read_intervals
from chordrec.strum_data import git_blob_sha, read_strums, reference_intervals

DATASETS = {"onset_confirmation_exposed": "klangio_onset_mechanisms", "confirmation": "klangio_complementarity"}
DIAGNOSTIC = ROOT / "results/whole_change/diagnostic"
PCS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def key(row):
    return tuple(row[k] for k in ("stratum", "recording", "channel", "run_index"))


def read_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def overlap(reference, start, end):
    totals = defaultdict(float)
    for a, b, label in reference:
        seconds = max(0.0, min(end, b) - max(start, a))
        if seconds:
            totals[label] += seconds
    return dict(totals)


def raw_peaks(magnitude, sample_rate, fft):
    indices, _ = find_peaks(magnitude)
    indices = [int(i) for i in indices if 65 <= i * sample_rate / fft <= 2095]
    indices = sorted(indices, key=lambda i: (-magnitude[i], i))[:20]
    result = []
    for rank, index in enumerate(indices, 1):
        logs = np.log(np.maximum(magnitude[index - 1:index + 2], 1e-30))
        curvature = logs[0] - 2 * logs[1] + logs[2]
        offset = .5 * (logs[0] - logs[2]) / curvature if curvature else 0.0
        hz = (index + float(np.clip(offset, -.5, .5))) * sample_rate / fft
        midi_float = 69 + 12 * np.log2(hz / 440)
        midi = int(round(midi_float))
        result.append({"rank": rank, "bin": index, "frequency_hz": float(hz),
                       "raw_magnitude": float(magnitude[index]),
                       "relative_magnitude": float(magnitude[index] / magnitude[indices[0]]),
                       "nearest_note": f"{PCS[midi % 12]}{midi // 12 - 1}",
                       "cents_from_note": float(100 * (midi_float - midi))})
    for peak in result:
        alternatives = []
        for lower in result:
            if lower["frequency_hz"] >= peak["frequency_hz"]:
                continue
            for harmonic in range(2, 9):
                residual = 1200 * np.log2(peak["frequency_hz"] / (harmonic * lower["frequency_hz"]))
                alternatives.append((abs(residual), harmonic, lower["rank"], residual, lower))
        if alternatives:
            _, harmonic, _, residual, lower = min(alternatives, key=lambda x: x[:3])
            peak["possible_harmonic"] = {"lower_note": lower["nearest_note"], "lower_hz": lower["frequency_hz"],
                                         "multiple": harmonic, "residual_cents": float(residual)}
        else:
            peak["possible_harmonic"] = None
    return result


def plan():
    paths = [DIAGNOSTIC / "run_rows.csv", DIAGNOSTIC / "anchor_reliability/episode_rows.csv",
             DIAGNOSTIC / "aba_contradiction/episode_rows.csv"]
    all_rows = read_rows(paths[0])
    selected = [r for r in all_rows if r["excursion_category"] == "false_excursion"]
    assert len(selected) == 13
    anchors = {key(r): r for r in read_rows(paths[1])}
    contradiction = {key(r): r for r in read_rows(paths[2])}
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    sources, cases, windows = {}, [], []
    for number, original in enumerate(selected, 1):
        anchor, effect = anchors[key(original)], contradiction[key(original)]
        manifest_path = ROOT / "docs/datasets" / DATASETS[original["stratum"]] / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        record = next(r for r in manifest["records"] if r["recording"] == original["recording"])
        annotation = ROOT / record["annotation"]
        assert digest(annotation) == record["annotation_sha256"]
        events = read_strums(annotation)
        for path in (manifest_path, annotation):
            inputs[str(path.relative_to(ROOT))] = digest(path)
        case = {"case_id": number, "identity": {k: original[k] for k in ("stratum", "recording", "channel", "run_index")},
                "original_observables": original, "saved_anchor_context": anchor, "saved_isolated_effect": effect,
                "containing_reference": None, "channel_context": {}}
        for channel in ("phone", "line"):
            identifier = f"{original['recording']}_{channel}"
            audio = ROOT / record[channel + "_audio"]
            assert git_blob_sha(audio.read_bytes()) == record["source_audio"][channel]["git_blob"]
            info = sf.info(audio)
            folder = ROOT / "results/complementary_evidence" / original["stratum"] / "predictions" / identifier
            reference_path, prediction_path = folder / "reference.csv", folder / "joint_model.csv"
            reference, neural = read_intervals(reference_path), read_intervals(prediction_path)
            assert reference_intervals(events, duration=info.frames / info.samplerate, max_gap=2.0) == reference
            sources[identifier] = {"id": identifier, "audio": str(audio.relative_to(ROOT)), "sample_rate": info.samplerate,
                                   "channels": info.channels, "samples": info.frames, "subtype": info.subtype,
                                   "audio_sha256": digest(audio), "annotation": str(annotation.relative_to(ROOT)),
                                   "annotation_sha256": digest(annotation), "source_git_blob_matches": True,
                                   "continuous_reference_reconstruction_exact": True}
            for path in (audio, reference_path, prediction_path):
                inputs[str(path.relative_to(ROOT))] = digest(path)
            start, end = float(original["start"]), float(original["end"])
            containing = [r for r in reference if r[0] + .1 < start and end < r[1] - .1 and r[2] == original["before"]]
            assert len(containing) == 1
            case["containing_reference"] = containing[0]
            case["channel_context"][channel] = {"reference_path": str(reference_path.relative_to(ROOT)),
                                                 "prediction_path": str(prediction_path.relative_to(ROOT)),
                                                 "middle_neural_overlap_seconds": overlap(neural, start, end)}
            for role in ("left", "middle", "right"):
                start, end = float(anchor[role + "_start"]), float(anchor[role + "_end"])
                first, stop = math.ceil(start * info.samplerate), math.ceil(end * info.samplerate)
                n = stop - first
                assert 2 < n and 0 <= first < stop <= info.frames
                fft = 1 << (2 * n - 1).bit_length()
                windows.append({"case_id": number, "recording": original["recording"], "selected_channel": original["channel"],
                                "channel": channel, "source_id": identifier, "role": role, "run_start": start, "run_end": end,
                                "sample_start": first, "sample_stop_exclusive": stop, "sample_count": n,
                                "sample_rate": info.samplerate, "sample_span_seconds": [first / info.samplerate, stop / info.samplerate],
                                "window_seconds": n / info.samplerate, "native_bin_spacing_hz": info.samplerate / n,
                                "fft_points": fft, "zero_padded_bin_spacing_hz": info.samplerate / fft,
                                "reference_overlap_seconds": overlap(reference, start, end),
                                "neural_overlap_seconds": overlap(neural, start, end),
                                "projection_context_channel": original["channel"],
                                "saved_projection_top1": anchor[role + "_projection_top1"],
                                "saved_projection_a_minus_b": float(anchor[role + "_projection_a_minus_b"])})
        cases.append(case)
    assert len(windows) == 78 and len(sources) == 10
    inputs[str(Path(__file__).relative_to(ROOT))] = digest(__file__)
    protocol = {
        "source_scope": "All 13 reference-defined false excursions among 397 ABA runs on the existing 40 exposed performances; paired channels are dependent observations.",
        "selection": "excursion_category == false_excursion in the saved run_rows.csv; no additional selection or exclusion",
        "windows": "All samples in each saved left, middle and right neural run, ceil(start*sr):ceil(end*sr), on both native channels; no resampling",
        "transform": "Arithmetic channel mean only if multichannel, float64, no normalization or filtering, np.hanning(N), real FFT zero-padded to the smallest power of two >=2N",
        "peaks": "Top20 local maxima from65to2095Hz, three-bin log-parabolic interpolation, sorted by raw magnitude then frequency",
        "harmonics": "For each peak report the closest integer multiple2..8 of a lower retained peak and the continuous cents residual; no fundamental identification",
        "support": "Hann weights attenuate run edges. Full-run spectra show weighted aggregate components and cannot establish temporal constancy within a run. Native sr/N resolutions differ across runs; zero padding adds interpolation, not information.",
        "interpretation": "Reference-defined errors are not independently adjudicated acoustic errors. No new chord predictions, selectors, thresholds, reference edits or unused recordings.",
        "cases": 13, "windows_expected": 78, "source_tracks": 10,
    }
    return protocol, inputs, sources, cases, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/false_excursion_source_audit")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol, inputs, sources, cases, windows = plan()
    args.output.mkdir(parents=True)
    # Persist every support interval and input hash before any audio FFT.
    for name, document in (("protocol", protocol), ("inputs", inputs), ("cases", cases), ("sources", list(sources.values())), ("windows", windows)):
        save(args.output / f"{name}.json", document)
    waveforms = {}
    for identifier, source in sources.items():
        values, rate = sf.read(ROOT / source["audio"], dtype="float64", always_2d=True)
        assert rate == source["sample_rate"] and len(values) == source["samples"]
        waveforms[identifier] = values.mean(axis=1)
    rows, peak_rows, artifacts = [], [], {}
    for window in windows:
        samples = waveforms[window["source_id"]][window["sample_start"]:window["sample_stop_exclusive"]]
        taper = np.hanning(window["sample_count"])
        magnitude = np.abs(np.fft.rfft(samples * taper, n=window["fft_points"]))
        peaks = raw_peaks(magnitude, window["sample_rate"], window["fft_points"])
        array_path = args.output / f"case{window['case_id']:02d}_{window['channel']}_{window['role']}.npz"
        np.savez_compressed(array_path, magnitude=magnitude, sample_rate=window["sample_rate"],
                            fft_points=window["fft_points"], window_samples=window["sample_count"])
        relative = str(array_path.relative_to(ROOT))
        artifacts[relative] = digest(array_path)
        rows.append({**window, "hann_sum": float(taper.sum()), "raw_rms": float(np.sqrt(np.mean(samples * samples))),
                     "array_path": relative, "array_sha256": artifacts[relative], "raw_peaks": peaks})
        peak_rows.extend({**{k: window[k] for k in ("case_id", "recording", "selected_channel", "channel", "role")},
                          **p} for p in peaks)
    for path, expected in inputs.items():
        assert digest(ROOT / path) == expected, path
    summary = {"case_count": len(cases), "spectra_count": len(rows), "source_tracks": len(sources),
               "recording_case_counts": dict(Counter(c["identity"]["recording"] for c in cases)),
               "selected_channel_counts": dict(Counter(c["identity"]["channel"] for c in cases)),
               "overlap_with_prior_flagged_recordings": sum(c["identity"]["recording"] in
                                                              ("recording_4005", "recording_4025", "recording_4013", "recording_4028") for c in cases),
               "reference_defined_middle_seconds": sum(float(c["original_observables"]["duration_seconds"]) for c in cases),
               "all_inputs_unchanged": True, "protocol_sha256": digest(args.output / "protocol.json"),
               "inputs_sha256": digest(args.output / "inputs.json"), "script_sha256": digest(__file__),
               "native_sample_rates": sorted({r["sample_rate"] for r in rows}),
               "native_bin_spacing_hz_min_max": [min(r["native_bin_spacing_hz"] for r in rows), max(r["native_bin_spacing_hz"] for r in rows)]}
    save(args.output / "inspection.json", {"summary": summary, "windows": rows})
    save(args.output / "peaks.json", peak_rows)
    save(args.output / "artifacts.json", artifacts)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
