"""Compare triad and seventh templates on frozen development and fresh audio."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from . import controlled
from .controlled_metrics import transition_statistics
from .model import LABELS
from .projection import extract_projected_features
from .run import ROOT, save_csv, save_json, save_intervals
from .evaluate import prediction_intervals
from .seventh_templates import decode, pooled_scores
from .synthetic import event_specification, note_wave

MODES = ("triad", "pooled")
FIELDS = ("scoreable_seconds", "correct_seconds", "root_error_seconds",
          "quality_error_seconds", "chord_to_n_seconds", "quality_margin_sum",
          "competitor_margin_sum", "negative_quality_margin_seconds",
          "top_tie_seconds", "reference_in_maximizers_seconds")
SOURCES = controlled.SOURCE_FILES + ["chordrec/seventh_templates.py", "chordrec/seventh_study.py"]


def new_manifest():
    """Keep every derived condition of each new source bank together."""
    rows = []
    for dataset, banks, thirds, extensions, voicings in (
            ("primary", range(6, 10), (1., .5, .25), (0., 1.), ("root",)),
            ("stress", range(10, 12), (.125, .75), (.5, 1.5), ("root", "raised_root")),
            ("sixth", range(10, 12), (1.,), (1.,), ("root", "raised_root"))):
        for bank, tonic, register, timbre, third, extension, voicing in itertools.product(
                banks, range(12), (36, 48, 60), ("sine", "harmonic"), thirds, extensions, voicings):
            name = f"{dataset}_b{bank}_r{tonic:02d}_o{register}_{timbre}_a{third:g}_e{extension:g}_{voicing}"
            rows.append(dict(sequence=name, dataset=dataset, bank=bank, seed=2026120304 + bank,
                             tonic=tonic, register=register, timbre=timbre, third=third,
                             seventh=extension, voicing=voicing, split="confirmation"))
    return rows


def render(record, design):
    """Render the fixed sequence, including raised roots and major-sixth foils."""
    events = event_specification(record, design)
    pieces, reference = [], []
    for event in events:
        root = event["root_midi"]
        quality = "maj" if record["dataset"] == "sixth" else event["quality"]
        extension = 9 if record["dataset"] == "sixth" else 10
        pitches = [root + (12 if record["voicing"] == "raised_root" else 0),
                   root + (4 if quality == "maj" else 3), root + 7, root + extension]
        waves = np.stack([note_wave(midi, event["end"] - event["start"], record["seed"],
                                  event["event"], record["timbre"], design) for midi in pitches])
        weights = np.array([1., record["third"], 1., record["seventh"]])
        pieces.append(design["global_gain"] * (weights @ waves))
        reference.append((event["start"], event["end"], LABELS[root % 12 + (12 if quality == "min" else 0)]))
    y = np.concatenate(pieces).astype(np.float32)
    if not np.isfinite(y).all() or np.max(np.abs(y)) >= 1:
        raise ValueError("The fixed gain must avoid clipping")
    return y, reference


def statistics(feature, reference, predictions, scores, guard):
    """Measure each method using its own 24 output-label emissions."""
    times, duration = feature["times"], float(feature["duration"])
    maximizers = np.max(scores, axis=0)[None, :] - scores <= 1e-12
    top_tie = maximizers.sum(axis=0) > 1
    margin = scores - scores[(np.arange(24) + 12) % 24]
    competitors = np.stack([scores[k] - np.max(np.delete(scores, k, axis=0), axis=0) for k in range(24)])
    rows = []
    for region, trim in (("all", 0.), ("interior", guard)):
        intervals = [(a + trim, b - trim, label) for a, b, label in reference if b - a > 2 * trim]
        weights = controlled.label_weights(intervals, times, duration)[:, :24].T
        for quality, first in (("maj", 0), ("min", 12)):
            w = weights.copy()
            w[:first] = 0
            w[first + 12:] = 0
            total = float(w.sum())
            if not total:
                continue
            shared = dict(scoreable_seconds=total, quality_margin_sum=float((w * margin).sum()),
                          competitor_margin_sum=float((w * competitors).sum()),
                          negative_quality_margin_seconds=float((w * (margin < -1e-12)).sum()),
                          top_tie_seconds=float((w * top_tie).sum()),
                          reference_in_maximizers_seconds=float((w * maximizers).sum()))
            for decoder, pred in predictions.items():
                correct = np.arange(24)[:, None] == pred
                same_root = (np.arange(24)[:, None] % 12 == pred % 12) & (pred < 24)
                rows.append(dict(decoder=decoder, reference_quality=quality, region=region, **shared,
                                 correct_seconds=float((w * correct).sum()),
                                 root_error_seconds=float((w * ~same_root).sum()),
                                 quality_error_seconds=float((w * (same_root & ~correct)).sum()),
                                 chord_to_n_seconds=float((w * (pred == 24)).sum())))
    return rows


def summarize(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        dest = groups.setdefault(key, {**dict(zip(keys, key)), **dict.fromkeys(FIELDS, 0.)})
        for field in FIELDS:
            dest[field] += row[field]
    result = []
    for key in sorted(groups):
        row = groups[key]
        duration = row["scoreable_seconds"]
        row.update(chord_accuracy=row["correct_seconds"] / duration,
                   root_error_rate=row["root_error_seconds"] / duration,
                   quality_error_rate=row["quality_error_seconds"] / duration,
                   mean_quality_margin=row["quality_margin_sum"] / duration,
                   mean_competitor_margin=row["competitor_margin_sum"] / duration)
        result.append(row)
    return result


def prepare(output):
    if output.exists():
        raise FileExistsError("Use a new study directory")
    design, config, old_protocol = controlled.verify(ROOT / "results/controlled_study")
    output.mkdir(parents=True)
    manifest = new_manifest()
    save_json(output / "design.json", design)
    save_json(output / "configuration.json", config)
    save_json(output / "manifest.json", manifest)
    sources = {path: controlled.sha256(ROOT / path) for path in SOURCES}
    for path in SOURCES:
        target = output / "source_snapshot" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target)
    save_json(output / "protocol.json", dict(
        frozen_at_utc=controlled.now(), sources=sources,
        inputs={name: controlled.sha256(output / name) for name in ("design.json", "configuration.json", "manifest.json")},
        original_protocol_sha256=controlled.sha256(ROOT / "results/controlled_study/protocol.json"),
        development_banks=[0, 1], prior_confirmation_banks_excluded=[2, 3, 4, 5],
        models="Fixed triads versus max-pooled triad/dominant7/minor7 templates; projection front end unchanged.",
        selection="Each mode selects the original fixed penalty grid by pooled accuracy on the old 864 development sequences; near ties choose smaller lambda.",
        acceptance="Primary calibrated full-duration accuracy increases and seventh-present interior root error decreases; triad-only interior root error and overall interior quality error each regress by at most 0.5 percentage points.",
        stress="Separate report-only strength/voicing stress and major-sixth foils; no parameter revision after either confirmation stage.",
        scope="A bounded template ablation. New phases and envelopes confirm this synthesis family, not real-guitar generalization. Existing default remains unchanged.",
        counts={name: sum(r["dataset"] == name for r in manifest) for name in ("primary", "stress", "sixth")}))


def verify(output):
    protocol = controlled.read_json(output / "protocol.json")
    for path, expected in protocol["sources"].items():
        if controlled.sha256(ROOT / path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    for path, expected in protocol["inputs"].items():
        if controlled.sha256(output / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    if controlled.sha256(ROOT / "results/controlled_study/protocol.json") != protocol["original_protocol_sha256"]:
        raise ValueError("Original study provenance changed")
    return controlled.read_json(output / "design.json"), controlled.read_json(output / "configuration.json"), protocol


def development(output, cache):
    design, config, protocol = verify(output)
    if (output / "selection.json").exists():
        raise FileExistsError("Development choices are already frozen")
    old = ROOT / "results/controlled_study"
    old_design, old_config, old_protocol = controlled.verify(old)
    records = [r for r in controlled.read_json(old / "manifest.json") if r["bank"] in (0, 1)]
    rows = []
    started = time.perf_counter()
    for index, record in enumerate(records, 1):
        all_features, reference, _ = controlled.cached_features(record, old_design, old_config, old_protocol, cache)
        feature = all_features["projection"]
        weights = controlled.label_weights(reference, feature["times"], float(feature["duration"]))
        for mode, penalty in itertools.product(MODES, design["penalties"]):
            pred = decode(feature["chroma"], feature["rms"], dict(config, switch_penalty=penalty), mode=mode)
            rows.append(dict(sequence=record["sequence"], mode=mode, penalty=penalty,
                             correct_seconds=float(weights[np.arange(len(pred)), pred].sum()), scoreable_seconds=8.))
        if index % 100 == 0 or index == len(records):
            print(f"development {index}/{len(records)}", flush=True)
    candidates = []
    for mode, penalty in itertools.product(MODES, design["penalties"]):
        part = [r for r in rows if r["mode"] == mode and r["penalty"] == penalty]
        candidates.append(dict(mode=mode, penalty=penalty, correct_seconds=sum(r["correct_seconds"] for r in part),
                               scoreable_seconds=sum(r["scoreable_seconds"] for r in part)))
    choices = {mode: controlled.select_penalty([r for r in candidates if r["mode"] == mode]) for mode in MODES}
    verify(output)
    save_csv(output / "development_per_sequence.csv", rows)
    save_csv(output / "development_candidates.csv", candidates)
    save_json(output / "selection.json", dict(frozen_at_utc=controlled.now(), penalties=choices,
              protocol_sha256=controlled.sha256(output / "protocol.json"),
              candidates=candidates, development_seconds=time.perf_counter() - started,
              inputs={name: controlled.sha256(output / name) for name in ("development_per_sequence.csv", "development_candidates.csv")}))
    return choices


def verified_selection(output, design):
    """Recompute frozen choices from the protected development table."""
    selection = controlled.read_json(output / "selection.json")
    if selection["protocol_sha256"] != controlled.sha256(output / "protocol.json"):
        raise ValueError("Selection belongs to another protocol")
    if set(selection["inputs"]) != {"development_per_sequence.csv", "development_candidates.csv"}:
        raise ValueError("Selection must protect both development tables")
    for name, expected in selection["inputs"].items():
        if controlled.sha256(output / name) != expected:
            raise ValueError("Development evidence changed")
    with (output / "development_candidates.csv").open(newline="") as stream:
        candidates = [{**r, **{k: float(r[k]) for k in
                      ("penalty", "correct_seconds", "scoreable_seconds")}}
                      for r in csv.DictReader(stream)]
    expected_grid = set(itertools.product(MODES, design["penalties"]))
    actual_grid = [(r["mode"], r["penalty"]) for r in candidates]
    if len(actual_grid) != len(expected_grid) or set(actual_grid) != expected_grid:
        raise ValueError("Development table does not contain the complete fixed grid")
    for row in candidates:
        correct, duration = row["correct_seconds"], row["scoreable_seconds"]
        if not np.isfinite([correct, duration]).all() or not 0 <= correct <= duration or duration <= 0:
            raise ValueError("Invalid development durations")
    for mode in MODES:
        expected = controlled.select_penalty([r for r in candidates if r["mode"] == mode])
        if selection["penalties"][mode] != expected:
            raise ValueError("Selection differs from the development optimum")
    return selection


def confirmation(output, cache):
    design, config, protocol = verify(output)
    selection = verified_selection(output, design)
    if (output / "confirmation_started.json").exists():
        raise FileExistsError("Use the recorded run; confirmation already started")
    selection_hash = controlled.sha256(output / "selection.json")
    save_json(output / "confirmation_started.json", dict(started_at_utc=controlled.now(), selection_sha256=selection_hash))
    records = controlled.read_json(output / "manifest.json")
    random.Random(202612031).shuffle(records)
    cache.mkdir(parents=True, exist_ok=True)
    rows, transitions, costs = [], [], []
    started = time.perf_counter()
    for index, record in enumerate(records, 1):
        before = time.perf_counter()
        y, reference = render(record, design)
        generation = time.perf_counter() - before
        wave = cache / "current.wav"
        sf.write(wave, y, design["sample_rate"], subtype="FLOAT")
        audio_hash = controlled.sha256(wave)
        before = time.perf_counter()
        feature = extract_projected_features(wave, config)
        feature["chroma"] = feature.pop("harmonic")
        extraction = time.perf_counter() - before
        archive = cache / f"{record['sequence']}.npz"
        np.savez_compressed(archive, **{k: feature[k] for k in ("chroma", "times", "rms", "duration")})
        costs.append(dict(sequence=record["sequence"], audio_sha256=audio_hash, features_sha256=controlled.sha256(archive),
                          generation_seconds=generation, extraction_seconds=extraction))
        for mode in MODES:
            scores = pooled_scores(feature["chroma"], mode=mode)
            predictions = {"raw": decode(feature["chroma"], feature["rms"], config, False, mode),
                           "shared": decode(feature["chroma"], feature["rms"], dict(config, switch_penalty=4), mode=mode),
                           "calibrated": decode(feature["chroma"], feature["rms"], dict(config, switch_penalty=selection["penalties"][mode]), mode=mode)}
            rows.extend({**record, "mode": mode, **stat} for stat in statistics(
                feature, reference, predictions, scores, design["interior_margin_seconds"]))
            for decoder, pred in predictions.items():
                transitions.append({**record, "mode": mode, "decoder": decoder, **transition_statistics(
                    feature["times"], pred, reference, float(feature["duration"]))})
                if record["bank"] in (6, 10) and record["tonic"] == 0 and record["register"] == 48 and record["timbre"] == "harmonic":
                    folder = output / "examples" / record["sequence"]
                    save_intervals(folder / "reference.csv", reference)
                    save_intervals(folder / f"{mode}_{decoder}.csv", prediction_intervals(feature["times"], pred, 8., LABELS))
        if index % 200 == 0 or index == len(records):
            print(f"confirmation {index}/{len(records)}", flush=True)
    wave.unlink()
    verify(output)
    if controlled.sha256(output / "selection.json") != selection_hash:
        raise ValueError("Selection changed during confirmation")
    save_csv(output / "per_sequence.csv", rows)
    keys = ("dataset", "mode", "decoder", "region")
    save_csv(output / "summary.csv", summarize(rows, keys))
    save_csv(output / "by_condition.csv", summarize(rows, (*keys, "reference_quality", "timbre", "third", "seventh", "voicing")))
    save_csv(output / "by_bank.csv", summarize(rows, (*keys, "bank")))
    save_csv(output / "transitions.csv", transitions)
    save_json(output / "costs.json", dict(wall_seconds=time.perf_counter() - started, sequences=costs))
    save_json(output / "completed.json", dict(completed_at_utc=controlled.now(), records=len(records), rows=len(rows),
              selection_sha256=selection_hash, protocol_sha256=controlled.sha256(output / "protocol.json"),
              results_sha256=controlled.sha256(output / "per_sequence.csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "confirmation"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/seventh_extension")
    parser.add_argument("--development-cache", type=Path, default=Path("/tmp/csc575-controlled-cache"))
    parser.add_argument("--confirmation-cache", type=Path, default=Path("/tmp/csc575-seventh-cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            prepare(args.output)
        elif args.stage == "development":
            print(development(args.output, args.development_cache))
        else:
            confirmation(args.output, args.confirmation_cache)


if __name__ == "__main__":
    main()
