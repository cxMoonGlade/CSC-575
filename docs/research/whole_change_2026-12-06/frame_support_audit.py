"""Audit nominal STFT support using existing real-recording caches only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS, chord_templates

PROTOCOL = HERE / "frame_support_protocol.json"
OUTPUT = ROOT / "results/whole_change/frame_support_real"
ROW_TABLE = ROOT / "results/whole_change/diagnostic/run_rows.csv"
STRATA = (
    ("original_development", "klangio_gst", "results/strumming_comparison/external/development"),
    ("original_confirmation_exposed", "klangio_gst", "results/strumming_comparison/external/confirmation"),
    ("onset_confirmation_exposed", "klangio_onset_mechanisms", "results/onset_mechanisms/external/confirmation"),
    ("confirmation", "klangio_complementarity", "results/complementary_evidence/external/confirmation"),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def save_csv(path, rows):
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze():
    baseline = ROOT / "results/strumming_comparison/baseline_selection.json"
    config = read(baseline)["config"]
    assert (config["sample_rate"], config["n_fft_long"], config["hop_length"]) == (22050, 8192, 512)
    dependencies = [Path(__file__), HERE / "frame_support_protocol.md", ROW_TABLE, baseline,
                    HERE / "episode_diagnostic.py", ROOT / "chordrec/complement_decode.py",
                    ROOT / "chordrec/model.py", ROOT / "chordrec/projection.py"]
    source_names = ("strum_study", "projection", "harmonic", "audio", "model", "evaluate")
    source_hashes = {n: digest(ROOT / "chordrec" / f"{n}.py") for n in source_names}
    dependencies += [ROOT / "chordrec" / f"{n}.py" for n in source_names]
    records = []
    for stratum, dataset, external in STRATA:
        table = ROOT / "results/complementary_evidence" / stratum / "per_recording.json"
        dependencies.append(table)
        for row in read(table):
            if row["method"] != "joint_model":
                continue
            metadata = ROOT / external / row["id"] / "metadata.json"
            specification = {"audio_sha256": read(metadata)["audio_sha256"], "config": config, "sources": source_hashes}
            key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
            cache = ROOT / "docs/datasets" / dataset / "features" / key
            cached_metadata = read(cache / "metadata.json")
            assert cached_metadata["specification"] == specification
            assert digest(cache / "features.npz") == cached_metadata["archive_sha256"]
            evidence = ROOT / "results/complementary_evidence" / stratum / "predictions" / row["id"] / "evidence.npz"
            dependencies += [metadata, evidence, cache / "metadata.json", cache / "features.npz"]
            records.append({"stratum": stratum, "id": row["id"], "recording": row["recording"],
                            "channel": row["channel"], "duration": row["duration_seconds"],
                            "evidence": str(evidence.relative_to(ROOT)),
                            "cache": str((cache / "features.npz").relative_to(ROOT))})
    assert len(records) == 80 and len({r["recording"] for r in records}) == 40
    save(PROTOCOL, {"date": "2026-12-06", "status": "Fixed before support calculation",
                    "audio_files": 80, "performances": 40, "expected_aba_episodes": 397,
                    "sample_rate": 22050, "n_fft": 8192, "hop": 512, "center": True,
                    "boundary_tolerance_seconds": 1e-12,
                    "scope": "Existing real-recording evidence only; no controls or unused recordings",
                    "records": records, "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(dependencies))}})


def support(times, duration, start, end, half_window):
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, duration]
    weights = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
    participating = weights > 0
    internal = participating & (times - half_window >= start - 1e-12) & (times + half_window <= end + 1e-12)
    assert abs(weights.sum() - (end - start)) < 1e-9
    return weights, {"participating_frames": int(participating.sum()),
                     "complete_internal_windows": int(internal.sum()),
                     "complete_internal_cell_seconds": float(weights[internal].sum()),
                     "total_cell_seconds": float(weights.sum()),
                     "complete_internal_weight_fraction": float(weights[internal].sum() / weights.sum()),
                     "no_complete_internal_window": not bool(internal.any())}


def verify(protocol):
    for path, expected in protocol["input_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")


def run():
    protocol = read(PROTOCOL)
    verify(protocol)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    # Two geometric cases: a central complete window and a run shorter than one window.
    _, test = support(np.arange(11) / 10, 1., .25, .75, .2)
    assert test["complete_internal_windows"] == 1 and abs(test["complete_internal_weight_fraction"] - .2) < 1e-12
    _, test = support(np.arange(11) / 10, 1., .45, .55, .2)
    assert test["no_complete_internal_window"]
    acoustic, maximum_mean_error = [], 0.0
    templates = chord_templates()
    half = protocol["n_fft"] / (2 * protocol["sample_rate"])
    for record in protocol["records"]:
        with np.load(ROOT / record["evidence"], allow_pickle=False) as data:
            times, path, cells = (data[k].copy() for k in ("times", "path_joint_model", "projection"))
        with np.load(ROOT / record["cache"], allow_pickle=False) as data:
            frame_times, chroma, duration = data["times"], data["chroma"], float(data["duration"])
        assert duration == record["duration"]
        assert np.array_equal(frame_times, np.arange(len(frame_times)) * protocol["hop"] / protocol["sample_rate"])
        frame_scores = (templates @ chroma).T
        boundaries = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
        event_ends = np.r_[times[1:], duration]
        runs = [(int(lo), int(hi), int(path[lo]), float(times[lo]), float(event_ends[hi - 1]))
                for lo, hi in zip(boundaries[:-1], boundaries[1:])]
        for index in range(1, len(runs) - 1):
            if runs[index - 1][2] != runs[index + 1][2]:
                continue
            a, b = runs[index - 1][2], runs[index][2]
            for position, run_index in (("left", index - 1), ("middle", index), ("right", index + 1)):
                lo, hi, state, start, end = runs[run_index]
                weights, geometry = support(frame_times, duration, start, end, half)
                mean = weights @ frame_scores / weights.sum()
                original = np.average(cells[lo:hi], axis=0, weights=(event_ends - times)[lo:hi])
                error = float(np.max(np.abs(mean - original)))
                maximum_mean_error = max(maximum_mean_error, error)
                assert error < 1e-9
                acoustic.append({"stratum": record["stratum"], "recording": record["recording"],
                                 "channel": record["channel"], "episode_run_index": index, "position": position,
                                 "run_index": run_index, "run_label": LABELS[state], "a": LABELS[a], "b": LABELS[b],
                                 "start": start, "end": end, "duration_seconds": end - start,
                                 "event_count": hi - lo, **geometry,
                                 "projection_b_minus_a": float(mean[b] - mean[a]),
                                 "maximum_24_score_error": error, "weighted_mean_scores": mean.tolist()})
    assert len(acoustic) == 397 * 3
    save(OUTPUT / "observables_before_categories.json", acoustic)
    # Attach the existing categories only after every acoustic/geometric row is saved.
    with ROW_TABLE.open() as stream:
        original = {(r["stratum"], r["recording"], r["channel"], int(r["run_index"])): r
                    for r in csv.DictReader(stream) if r["is_aba"] == "True"}
    assert len(original) == 397
    rows, maximum_margin_error = [], 0.0
    for observed in acoustic:
        key = (observed["stratum"], observed["recording"], observed["channel"], observed["episode_run_index"])
        source = original[key]
        field = "centre" if observed["position"] == "middle" else observed["position"]
        error = abs(observed["projection_b_minus_a"] - float(source[f"projection_{field}_margin"]))
        maximum_margin_error = max(maximum_margin_error, error)
        assert error < 1e-9
        rows.append({k: v for k, v in observed.items() if k != "weighted_mean_scores"} |
                    {"excursion_category": source["excursion_category"],
                     "transition_category": source["transition_category"], "original_margin_error": error})
    save_csv(OUTPUT / "run_support.csv", rows)
    summary = []
    for category in ("all", "true_excursion", "false_excursion", "other_excursion"):
        for position in ("left", "middle", "right"):
            group = [r for r in rows if r["position"] == position and (category == "all" or r["excursion_category"] == category)]
            summary.append({"category": category, "position": position, "run_instances": len(group),
                            "no_complete_internal_window": sum(r["no_complete_internal_window"] for r in group),
                            "median_duration_seconds": float(np.median([r["duration_seconds"] for r in group])),
                            "median_participating_frames": float(np.median([r["participating_frames"] for r in group])),
                            "median_complete_internal_windows": float(np.median([r["complete_internal_windows"] for r in group])),
                            "median_complete_internal_weight_fraction": float(np.median([r["complete_internal_weight_fraction"] for r in group])),
                            "pooled_complete_internal_weight_fraction": sum(r["complete_internal_cell_seconds"] for r in group) / sum(r["total_cell_seconds"] for r in group)})
    save_csv(OUTPUT / "summary.csv", summary)
    save(OUTPUT / "summary.json", summary)
    verify(protocol)
    save(OUTPUT / "audit.json", {"protocol_sha256": digest(PROTOCOL), "script_sha256": digest(__file__),
                                  "audio_files": 80, "performances": 40, "aba_episodes": 397, "run_instances": len(rows),
                                  "category_counts": dict(Counter(r["excursion_category"] for r in original.values())),
                                  "maximum_24_score_error": maximum_mean_error,
                                  "maximum_original_margin_error": maximum_margin_error,
                                  "observables_before_categories_sha256": digest(OUTPUT / "observables_before_categories.json"),
                                  "input_sha256": protocol["input_sha256"],
                                  "scope": "No feature extraction, model run, prediction edits, new audio or remaining-recording access",
                                  "interpretation": "Fractions describe frame-cell time weights only, not a linear chord-score or energy contribution"})
    print(json.dumps({"summary": summary, "maximum_mean_error": maximum_mean_error,
                      "maximum_margin_error": maximum_margin_error}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    (freeze if parser.parse_args().stage == "freeze" else run)()
