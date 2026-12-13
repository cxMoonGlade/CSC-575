"""Describe spectral content in every reference interval of two exposed recordings."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import librosa
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from spectral_case import (ROOT, SR, FFT, HOP, PCS, digest, intervals,
                           load_existing_projection, mean_cells, raw_peaks)

sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS, chord_templates

OUT = ROOT / "results/whole_change/spectral_interval_audit"
RECORDINGS = ("recording_4013", "recording_4028")
METHODS = ("direct_fft", "cqt", "projection")


def l2(vector):
    return vector / max(np.linalg.norm(vector), 1e-15)


def merge_spans(spans):
    out = []
    for a, b in sorted(spans):
        if b < a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def offset_feasibility(rows, reference, method):
    feasible = None
    for row in rows:
        label = row[f"{method}_top_label"]
        alternatives = [(row["window_end"] - end, row["window_start"] - start)
                        for start, end, candidate in reference if label == candidate]
        alternatives = merge_spans(alternatives)
        if feasible is None:
            feasible = alternatives
        else:
            feasible = merge_spans([(max(a, c), min(b, d)) for a, b in feasible for c, d in alternatives])
    return feasible or []


def harmonic_families(peaks):
    families = []
    for candidate in peaks:
        f0 = candidate["frequency_hz"]
        if f0 > 350:
            continue
        matches = []
        for harmonic in range(2, 7):
            if harmonic * f0 > 2095:
                continue
            closest = min(peaks, key=lambda peak: abs(peak["frequency_hz"] - harmonic * f0))
            residual = closest["frequency_hz"] - harmonic * f0
            if abs(residual) <= SR / FFT:
                matches.append({"harmonic": harmonic, "observed_frequency_hz": closest["frequency_hz"],
                                "residual_hz": residual,
                                "relative_magnitude": closest["magnitude_relative_to_largest_peak"]})
        families.append({"candidate_frequency_hz": f0,
                         "candidate_note": candidate["nearest_equal_tempered_note"],
                         "relative_magnitude": candidate["magnitude_relative_to_largest_peak"],
                         "matching_higher_peaks": matches})
    return families


def main():
    if OUT.exists():
        raise FileExistsError("Use a new diagnostic directory")
    OUT.mkdir(parents=True)
    protocol = {
        "recordings": list(RECORDINGS), "channels": ["phone", "line"],
        "selection": "Both exposed recordings changed by the prior relative decoder; every reference interval retained. This follows a contradictory example, not a representative sample.",
        "window": "Centre min(1.0 s, reference duration) inside every reference interval. Flag whether full FFT support stays inside that interval.",
        "spectral_settings": {"sample_rate": SR, "fft": FFT, "hop": HOP, "window": "hann",
                              "peak_frequency_range_hz": [65, 2095], "top_peaks": 20,
                              "cqt_midi_range": [36, 95], "bins_per_octave": 12, "cqt_tuning": 0},
        "direct_fft_chroma": "Assign magnitude bins to nearest equal-tempered MIDI notes 36..95 and sum by pitch class; no note dictionary or chord fit.",
        "harmonic_families": "Each retained peak at or below350Hz is only a candidate fundamental. Report other top20peaks within one FFT bin of its2nd..6th multiples. Missing matches do not establish missing partials.",
        "template_description": "Equal triad templates rank directFFT/CQT/projection summaries descriptively; these ranks are not verified sounding chords or annotation corrections.",
        "hypotheses": "Report full root-offset histograms and reference-to-template-label contingency tables. Exact fixed-permutation and time-offset compatibility are conditional checks on descriptive template labels, not ground truth tests. No offset is chosen to improve an evaluation score.",
        "new_neural_inference": False, "new_projection_extraction": False,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    table, details, peak_table, family_table, inputs, hypotheses = [], [], [], [], {}, []
    templates = chord_templates()
    frequencies = librosa.fft_frequencies(sr=SR, n_fft=FFT)
    midi = np.full(len(frequencies), -1, dtype=int)
    positive = frequencies > 0
    midi[positive] = np.rint(librosa.hz_to_midi(frequencies[positive])).astype(int)
    selected_bins = (midi >= 36) & (midi <= 95)
    for recording in RECORDINGS:
        for channel in ("phone", "line"):
            identity = {"recording": recording, "channel": channel}
            folder = ROOT / f"results/complementary_evidence/confirmation/predictions/{recording}_{channel}"
            reference_path, prediction_path = folder / "reference.csv", folder / "joint_model.csv"
            reference, neural = intervals(reference_path), intervals(prediction_path)
            audio = ROOT / f"docs/datasets/klangio_complementarity/audio/{recording}_{channel}.wav"
            audio_hash = digest(audio)
            projected, cache = load_existing_projection(audio_hash)
            for path in (reference_path, prediction_path, audio, cache, cache.with_name("metadata.json")):
                inputs[str(path.relative_to(ROOT))] = digest(path)
            samples, sr = sf.read(audio, dtype="float32", always_2d=True)
            y = samples.mean(axis=1)
            duration = len(y) / sr
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
            spectrum = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP, window="hann", center=True, pad_mode="constant"))
            times = np.arange(spectrum.shape[1]) * HOP / SR
            cqt = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(36),
                                    n_bins=60, bins_per_octave=12, tuning=0.0, window="hann"))
            cqt_times = np.arange(cqt.shape[1]) * HOP / SR
            recording_rows, arrays = [], []
            for interval_index, (start, end, label) in enumerate(reference):
                width = min(1.0, end - start)
                a, b = (start + end - width) / 2, (start + end + width) / 2
                spec = mean_cells(times, spectrum, duration, a, b)
                cq = mean_cells(cqt_times, cqt, duration, a, b)
                raw_pc, cq_pc = np.zeros(12), np.zeros(12)
                np.add.at(raw_pc, midi[selected_bins] % 12, spec[selected_bins])
                np.add.at(cq_pc, np.arange(36, 96) % 12, cq)
                proj = mean_cells(projected["times"], projected["chroma"], duration, a, b)
                vectors = {"direct_fft": l2(raw_pc), "cqt": l2(cq_pc), "projection": proj}
                row = {**identity, "interval_index": interval_index, "reference_start": start,
                       "reference_end": end, "reference_label": label, "window_start": a, "window_end": b,
                       "fft_support_inside_reference": a - FFT / (2 * SR) >= start and b + FFT / (2 * SR) <= end}
                top = {}
                for method, vector in vectors.items():
                    scores = templates @ vector
                    order = np.argsort(-scores, kind="stable")
                    row[f"{method}_top_label"] = LABELS[order[0]]
                    row[f"{method}_C_minus_F"] = float(scores[0] - scores[5])
                    row[f"{method}_top_score"] = float(scores[order[0]])
                    row[f"{method}_top_two_margin"] = float(scores[order[0]] - scores[order[1]])
                    top[method] = [{"label": LABELS[i], "score": float(scores[i])} for i in order[:4]]
                peaks = raw_peaks(spec, frequencies)
                families = harmonic_families(peaks)
                for rank, peak in enumerate(peaks, 1):
                    peak_table.append({**identity, "interval_index": interval_index, "reference_label": label,
                                       "rank": rank, **peak})
                for family in families:
                    family_table.append({**identity, "interval_index": interval_index, "reference_label": label,
                                         **{k: v for k, v in family.items() if k != "matching_higher_peaks"},
                                         "matching_harmonics": ",".join(str(r["harmonic"]) for r in family["matching_higher_peaks"]),
                                         "higher_peak_count": len(family["matching_higher_peaks"])})
                details.append({**row, "template_top_four": top, "raw_peaks": peaks,
                                "candidate_harmonic_families": families,
                                "neural_prediction_overlap_seconds": {c: sum(max(0, min(b, y) - max(a, x))
                                                                            for x, y, z in neural if z == c)
                                                                      for c in sorted({r[2] for r in neural})}})
                recording_rows.append(row); table.append(row)
                arrays.append({"spectrum": spec, "cqt_notes": cq, **vectors})
            np.savez_compressed(OUT / f"{recording}_{channel}_arrays.npz", frequency_hz=frequencies,
                                **{key: np.asarray([r[key] for r in arrays]) for key in arrays[0]})
            for method in METHODS:
                contingency = defaultdict(Counter)
                offsets = Counter()
                for row in recording_rows:
                    reference_label, observed = row["reference_label"], row[f"{method}_top_label"]
                    contingency[reference_label][observed] += 1
                    offsets[(LABELS.index(observed) % 12 - LABELS.index(reference_label) % 12) % 12] += 1
                exact_map = {label: next(iter(counts)) for label, counts in contingency.items() if len(counts) == 1}
                is_function = len(exact_map) == len(contingency)
                hypotheses.append({**identity, "method": method,
                                   "root_offset_counts": {str(i): offsets[i] for i in range(12)},
                                   "reference_to_descriptive_label_counts": {k: dict(v) for k, v in contingency.items()},
                                   "one_exact_label_mapping_exists": is_function,
                                   "exact_mapping_is_one_to_one": is_function and len(set(exact_map.values())) == len(exact_map),
                                   "constant_time_offsets_compatible_with_all_windows_seconds": offset_feasibility(recording_rows, reference, method),
                                   "offset_sign": "Sounding time = reference time + offset. Compatibility assumes each descriptive label is true throughout its sampled window."})
            print(recording, channel, "intervals", len(recording_rows))
            print("reference", [r["reference_label"] for r in recording_rows])
            for method in METHODS:
                print(method, [r[f"{method}_top_label"] for r in recording_rows])
    document = {"protocol": protocol, "input_sha256": inputs,
                "array_layout": "cqt_notes has60frequency bins; cqt,direct_fft,projection each have12pitch classes.",
                "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (
                    Path(__file__), Path(__file__).with_name("spectral_case.py"), ROOT / "chordrec/model.py")},
                "intervals": details, "descriptive_hypothesis_checks": hypotheses,
                "interpretation": "No sounding-chord labels have been adjudicated and no annotations have been changed. Descriptive spectral ranks can be wrong; their inconsistency with a reference is not proof of an annotation error."}
    (OUT / "inspection.json").write_text(json.dumps(document, indent=2) + "\n")
    for name, rows in (("intervals.csv", table), ("peaks.csv", peak_table), ("harmonic_families.csv", family_table)):
        with (OUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
