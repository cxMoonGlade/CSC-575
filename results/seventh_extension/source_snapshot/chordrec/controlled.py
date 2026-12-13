"""Run the predeclared third-strength and seventh-tone experiment in stages."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import time

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from .audio import extract_features
from .controlled_metrics import frame_statistics, transition_statistics
from .evaluate import prediction_intervals
from .harmonic import extract_harmonic_features
from .model import LABELS, decode
from .projection import extract_projected_features
from .run import ROOT, save_csv, save_intervals, save_json
from .synthetic import default_design, design_hash, ideal_frames, ideal_results, manifest, synthesize


SOURCE_FILES = [f"chordrec/{name}.py" for name in (
    "controlled", "controlled_metrics", "synthetic", "audio", "model", "harmonic",
    "projection", "evaluate", "data", "run")]
TOTALS = ("scoreable_seconds", "correct_seconds", "other_root_seconds",
          "same_root_wrong_quality_seconds", "chord_to_n_seconds", "root_error_seconds",
          "margin_sum", "positive_margin_seconds", "negative_margin_seconds",
          "quality_tie_seconds", "top_tie_seconds", "reference_in_maximizers_seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(output):
    """Freeze the design, source and configuration before collecting results."""
    if output.exists():
        raise FileExistsError("Choose a new experiment directory")
    design = default_design()
    config = read_json(ROOT / "configs/frozen.json")
    config.update(tuning=design["known_tuning_semitones"], harmonic_decay=0.0)
    output.mkdir(parents=True)
    save_json(output / "design.json", design)
    save_json(output / "configuration.json", config)
    records = manifest(design)
    save_json(output / "manifest.json", records)
    sources = {name: sha256(ROOT / name) for name in SOURCE_FILES}
    for name in SOURCE_FILES:
        target = output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    save_json(output / "protocol.json", {
        "frozen_at_utc": now(), "design_sha256": design_hash(design),
        "configuration_sha256": sha256(output / "configuration.json"),
        "manifest_sha256": sha256(output / "manifest.json"), "sources": sources,
        "sequences": len(records), "audio_seconds_per_sequence": 8.0,
        "development_sequences": sum(r["split"] == "development" for r in records),
        "confirmation_sequences": sum(r["split"] == "confirmation" for r in records),
        "ideal_control": "Piecewise-constant note strengths with unit RMS for silence gating; a separate algebraic reference, not predicted audio chroma.",
        "timing_scope": "Stage costs include generation, extraction, cache access, decoding and scoring. Cached costs are not full-inference benchmark timings.",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {p: importlib.metadata.version(p) for p in
                                     ("numpy", "scipy", "librosa", "soundfile")}},
    })
    save_csv(output / "ideal_vectors.csv", ideal_results(design))
    return {"sequences": len(records), "output": str(output)}


def verify(output):
    protocol = read_json(output / "protocol.json")
    design = read_json(output / "design.json")
    if design_hash(design) != protocol["design_sha256"]:
        raise ValueError("The frozen design changed")
    for name in ("configuration", "manifest"):
        if sha256(output / f"{name}.json") != protocol[f"{name}_sha256"]:
            raise ValueError(f"The frozen {name} changed")
    for name, expected in protocol["sources"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"The frozen implementation changed: {name}")
    return design, read_json(output / "configuration.json"), protocol


def cached_features(record, design, config, protocol, cache):
    """Cache complete feature arrays under the frozen protocol and audio hashes."""
    directory = cache / record["sequence"]
    directory.mkdir(parents=True, exist_ok=True)
    metadata_file = directory / "metadata.json"
    signature = {"design": protocol["design_sha256"], "sources": protocol["sources"],
                 "config": config, "record": record}
    if metadata_file.exists():
        metadata = read_json(metadata_file)
        if metadata["signature"] != signature:
            raise ValueError("Feature cache belongs to a different experiment")
        features = {}
        for method, expected in metadata["arrays"].items():
            path = directory / f"{method}.npz"
            if sha256(path) != expected:
                raise ValueError("Cached feature bytes changed")
            with np.load(path, allow_pickle=False) as arrays:
                features[method] = {k: arrays[k] for k in arrays.files}
        return features, metadata["reference"], {"cache_hit": True, "stage_seconds": {}}
    started = time.perf_counter()
    y, reference, events = synthesize(record, design)
    generation_seconds = time.perf_counter() - started
    audio = directory / "audio.wav"
    sf.write(audio, y, design["sample_rate"], subtype="FLOAT")
    audio_hash = sha256(audio)
    features, costs, hashes = {}, {"generation": generation_seconds}, {}
    for method in design["methods"]:
        started = time.perf_counter()
        if method == "ideal":
            times = np.arange(1 + len(y) // config["hop_length"]) * config["hop_length"] / config["sample_rate"]
            feature = dict(times=times, chroma=ideal_frames(record, design, times),
                           rms=np.ones(len(times)), duration=len(y) / config["sample_rate"])
        else:
            if method == "long":
                extracted = extract_features(audio, config, required=("long",))
                chroma = extracted["long"]
            elif method == "projection":
                extracted = extract_projected_features(audio, config)
                chroma = extracted["harmonic"]
            else:
                extracted = extract_harmonic_features(audio, config, 0.0)
                chroma = extracted["harmonic"]
            feature = {key: extracted[key] for key in ("times", "rms", "duration")}
            feature["chroma"] = chroma
        costs[method] = time.perf_counter() - started
        features[method] = feature
        archive = directory / f"{method}.npz"
        np.savez_compressed(archive, **feature)
        hashes[method] = sha256(archive)
    metadata = dict(signature=signature, arrays=hashes, audio_sha256=audio_hash,
                    audio_peak=float(np.max(np.abs(y))), reference=reference, events=events,
                    stage_seconds=costs)
    save_json(metadata_file, metadata)
    audio.unlink()
    return features, reference, {"cache_hit": False, "stage_seconds": costs}


def label_weights(reference, times, duration):
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, duration]
    weights = np.zeros((len(times), 25))
    for start, end, label in reference:
        weights[:, LABELS.index(label)] += np.maximum(
            0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
    return weights


def select_penalty(rows, tolerance=1e-12):
    """Select by pooled accuracy, retaining the smaller penalty in a near tie."""
    best = max(row["correct_seconds"] / row["scoreable_seconds"] for row in rows)
    return min(row["penalty"] for row in rows
               if best - row["correct_seconds"] / row["scoreable_seconds"] <= tolerance)


def development(output, cache):
    design, config, protocol = verify(output)
    if (output / "selection.json").exists():
        raise FileExistsError("Development selection is already frozen")
    records = [r for r in read_json(output / "manifest.json") if r["split"] == "development"]
    random.Random(design["seed"]).shuffle(records)
    rows, costs = [], []
    started = time.perf_counter()
    for index, record in enumerate(records, 1):
        features, reference, cost = cached_features(record, design, config, protocol, cache)
        costs.append(dict(sequence=record["sequence"], **cost))
        for method, feature in features.items():
            times, chroma, rms = feature["times"], feature["chroma"], feature["rms"]
            duration = float(feature["duration"])
            weights = label_weights(reference, times, duration)
            for penalty in design["penalties"]:
                prediction = decode(chroma, rms, dict(config, switch_penalty=penalty))
                rows.append(dict(sequence=record["sequence"], bank=record["bank"], method=method,
                                 penalty=penalty, correct_seconds=float(weights[np.arange(len(times)), prediction].sum()),
                                 scoreable_seconds=float(weights.sum())))
        if index % 50 == 0 or index == len(records):
            print(f"development {index}/{len(records)}", flush=True)
    aggregates = []
    for method in design["methods"]:
        for penalty in design["penalties"]:
            group = [r for r in rows if r["method"] == method and r["penalty"] == penalty]
            correct, scored = sum(r["correct_seconds"] for r in group), sum(r["scoreable_seconds"] for r in group)
            aggregates.append(dict(method=method, penalty=penalty, correct_seconds=correct,
                                   scoreable_seconds=scored, duration_accuracy=correct / scored))
    verify(output)
    save_csv(output / "development_candidates.csv", aggregates)
    save_csv(output / "development_per_sequence.csv", rows)
    selections = {method: select_penalty([r for r in aggregates if r["method"] == method],
                                        design["tie_tolerance"]) for method in design["methods"]}
    save_json(output / "development_costs.json", dict(wall_seconds=time.perf_counter() - started,
                                                      sequences=costs))
    save_json(output / "selection.json", dict(
        frozen_at_utc=now(), penalties=selections, protocol_sha256=sha256(output / "protocol.json"),
        candidate_results_sha256=sha256(output / "development_candidates.csv"),
        per_sequence_results_sha256=sha256(output / "development_per_sequence.csv"),
        development_banks=sorted({r["bank"] for r in records}),
        objective=design["selection"]))
    return selections


def add_rates(row):
    scored = row["scoreable_seconds"]
    row.update(mean_margin=row["margin_sum"] / scored if scored else None,
               chord_error_rate=1 - row["correct_seconds"] / scored if scored else None,
               root_error_rate=row["root_error_seconds"] / scored if scored else None,
               quality_error_rate=row["same_root_wrong_quality_seconds"] / scored if scored else None,
               top_tie_rate=row["top_tie_seconds"] / scored if scored else None)
    return row


def aggregate(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in groups:
            groups[key] = {**dict(zip(keys, key)), **dict.fromkeys(TOTALS, 0.0), "sequences": 0}
        target = groups[key]
        target["sequences"] += 1
        for name in TOTALS:
            target[name] += row[name]
    return [add_rates(row) for _, row in sorted(groups.items())]


def paired_results(rows):
    keys = ("bank", "tonic", "register", "timbre", "third", "method", "decoder", "reference_quality", "region")
    pairs = defaultdict(dict)
    for row in rows:
        pairs[tuple(row[k] for k in keys)][row["seventh"]] = row
    result = []
    for key, pair in sorted(pairs.items()):
        if set(pair) != {0.0, 1.0}:
            raise ValueError("Every seventh-tone condition needs its paired triad")
        result.append({**dict(zip(keys, key)), **{
            "delta_" + name: pair[1.0][name] - pair[0.0][name]
            for name in ("mean_margin", "chord_error_rate", "root_error_rate", "quality_error_rate")}})
    return result


def verify_selection(output, design):
    """Check the frozen choices against the original development objective."""
    selection = read_json(output / "selection.json")
    if selection["protocol_sha256"] != sha256(output / "protocol.json"):
        raise ValueError("The selection belongs to a different protocol")
    for name, key in (("development_candidates.csv", "candidate_results_sha256"),
                      ("development_per_sequence.csv", "per_sequence_results_sha256")):
        if sha256(output / name) != selection[key]:
            raise ValueError("Development evidence changed after selection")
    with (output / "development_candidates.csv").open() as stream:
        candidates = [{**row, **{key: float(row[key]) for key in
                      ("penalty", "correct_seconds", "scoreable_seconds")}}
                      for row in csv.DictReader(stream)]
    expected = {}
    for method in design["methods"]:
        rows = [row for row in candidates if row["method"] == method]
        if len(rows) != len(design["penalties"]) or {r["penalty"] for r in rows} != set(design["penalties"]):
            raise ValueError("Development candidates differ from the fixed grid")
        expected[method] = select_penalty(rows, design["tie_tolerance"])
    if selection["penalties"] != expected:
        raise ValueError("Selected penalties differ from the development optimum")
    development_banks = sorted(b["bank"] for b in design["banks"] if b["split"] == "development")
    if selection["development_banks"] != development_banks:
        raise ValueError("The recorded development banks changed")
    return selection


def confirmation(output, cache):
    design, config, protocol = verify(output)
    selection = verify_selection(output, design)
    if (output / "completed.json").exists():
        raise FileExistsError("Confirmation results already exist")
    records = [r for r in read_json(output / "manifest.json") if r["split"] == "confirmation"]
    if set(selection["development_banks"]) & {r["bank"] for r in records}:
        raise ValueError("A source bank occurs in both splits")
    random.Random(design["seed"] + 1).shuffle(records)
    rows, transitions, costs = [], [], []
    started = time.perf_counter()
    started_record = output / "confirmation_started.json"
    selection_hash = sha256(output / "selection.json")
    if started_record.exists():
        if read_json(started_record)["selection_sha256"] != selection_hash:
            raise ValueError("The selection changed after confirmation began")
    else:
        save_json(started_record, dict(started_at_utc=now(), selection_sha256=selection_hash))
    for index, record in enumerate(records, 1):
        features, reference, cost = cached_features(record, design, config, protocol, cache)
        costs.append(dict(sequence=record["sequence"], **cost))
        for method, feature in features.items():
            times, chroma, rms = feature["times"], feature["chroma"], feature["rms"]
            duration = float(feature["duration"])
            predictions = {
                "raw": decode(chroma, rms, config, smooth=False),
                "shared": decode(chroma, rms, dict(config, switch_penalty=design["shared_penalty"])),
                "calibrated": decode(chroma, rms, dict(config, switch_penalty=selection["penalties"][method])),
            }
            stats = frame_statistics(times, chroma, predictions, reference, duration,
                                     interior_margin=design["interior_margin_seconds"],
                                     tie_tolerance=design["tie_tolerance"])
            rows.extend(add_rates({**record, "method": method, **stat}) for stat in stats)
            for decoder, prediction in predictions.items():
                event = transition_statistics(times, prediction, reference, duration,
                                              tolerance=design["transition_tolerance_seconds"])
                transitions.append({**record, "method": method, "decoder": decoder,
                                    "audio_seconds": duration, **event})
            if record["bank"] == 2 and record["tonic"] == 0 and record["register"] == 48:
                folder = output / "example_tracks" / record["sequence"] / method
                save_intervals(folder / "reference.csv", reference)
                for decoder, prediction in predictions.items():
                    save_intervals(folder / f"{decoder}.csv", prediction_intervals(times, prediction, duration, LABELS))
        if index % 50 == 0 or index == len(records):
            print(f"confirmation {index}/{len(records)}", flush=True)
    verify(output)
    if sha256(output / "selection.json") != selection_hash:
        raise ValueError("The selection changed during confirmation")
    save_csv(output / "confirmation_per_sequence.csv", rows)
    main_keys = ("method", "decoder", "reference_quality", "region", "timbre", "third", "seventh")
    save_csv(output / "confirmation_summary.csv", aggregate(rows, main_keys))
    save_csv(output / "confirmation_by_register.csv", aggregate(rows, (*main_keys, "register")))
    save_csv(output / "confirmation_by_bank.csv", aggregate(rows, (*main_keys, "bank")))
    save_csv(output / "paired_contrasts.csv", paired_results(rows))
    save_csv(output / "transitions.csv", transitions)
    save_json(output / "confirmation_costs.json", dict(wall_seconds=time.perf_counter() - started,
                                                       sequences=costs))
    save_json(output / "completed.json", dict(completed_at_utc=now(), sequences=len(records),
              selection_sha256=sha256(output / "selection.json"),
              result_sha256=sha256(output / "confirmation_per_sequence.csv"),
              protocol_sha256=sha256(output / "protocol.json")))
    return {"sequences": len(records), "rows": len(rows), "output": str(output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "confirmation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/csc575-controlled-cache"))
    args = parser.parse_args(argv)
    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            result = prepare(args.output)
        elif args.stage == "development":
            result = development(args.output, args.cache)
        else:
            result = confirmation(args.output, args.cache)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
