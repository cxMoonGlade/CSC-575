"""Evaluate the fixed relative-evidence method and its controls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .complement_decode import constrained_path, path_intervals, projection_cells
from .evaluate import prediction_intervals
from .model import LABELS, decode
from .run import read_intervals, save_csv, save_intervals, save_json
from .strum_hybrid import event_prediction
from .strum_metrics import evaluate_intervals
from .strum_study import ROOT, cached_features, file_hash, load_records, pooled_metrics

DEFAULT = ROOT / "results/complementary_evidence"
MANIFEST = ROOT / "docs/datasets/klangio_complementarity/manifest.json"
PROTOCOL = ROOT / "docs/research/complementary_evidence_2026-12-04/protocol.md"
EXPOSED = (
    ("original_development", "docs/datasets/klangio_gst/manifest.json", "development",
     "results/strumming_comparison/external/development", "klangio_gst"),
    ("original_confirmation_exposed", "docs/datasets/klangio_gst/manifest.json", "confirmation",
     "results/strumming_comparison/external/confirmation", "klangio_gst"),
    ("onset_confirmation_exposed", "docs/datasets/klangio_onset_mechanisms/manifest.json", "confirmation",
     "results/onset_mechanisms/external/confirmation", "klangio_onset_mechanisms"),
)


def predict_methods(features, times, scores, config):
    """Predict from one channel's acoustic evidence, without reference inputs."""
    projection = projection_cells(features, times)
    predictions, paths, seconds = {}, {}, {}
    for name, mode in (("joint_model", "unrestricted"), ("relative", "relative"),
                       ("absolute", "absolute"), ("rolled", "rolled"), ("neural_check", "neural")):
        start = time.perf_counter()
        paths[name] = constrained_path(scores, projection, mode)
        predictions[name] = path_intervals(times, paths[name], features["duration"])
        seconds[name] = time.perf_counter() - start
    if not np.array_equal(paths["joint_model"], paths["neural_check"]):
        raise AssertionError("Neural-only identity differs; inspect ties before proceeding")
    del predictions["neural_check"]
    predictions["projection_viterbi"] = prediction_intervals(
        features["times"], decode(features["chroma"], features["rms"],
                                 {**config, "switch_penalty": 8.0}), features["duration"], LABELS)
    predictions["simple_viterbi"] = event_prediction(features, features["onsets"], config, 8.0)
    predictions["learned_projection"] = event_prediction(features, times, config, 8.0)
    return predictions, paths, projection, seconds


def run_split(name, manifest, split, external, cache, output):
    directory = output / name
    if directory.exists():
        raise FileExistsError(f"Use a new output directory: {directory}")
    baseline = ROOT / "results/strumming_comparison/baseline_selection.json"
    config = json.loads(baseline.read_text())["config"]
    expected_external = json.loads((ROOT / "results/strumming_comparison/external/development/run.json").read_text())
    rows, checks = [], []
    inputs = {str(manifest.relative_to(ROOT)): file_hash(manifest),
              str(baseline.relative_to(ROOT)): file_hash(baseline)}
    for record in load_records(manifest, split):
        features, _ = cached_features(record["audio"], cache, config)
        source = external / record["id"]
        with np.load(source / "events.npz", allow_pickle=False) as arrays:
            times, scores = arrays["times"].copy(), arrays["chord_scores"].copy()
            if list(arrays["chord_labels"]) != list(LABELS[:24]):
                raise ValueError("External label order differs")
            if list(arrays["labels"]) != list(np.asarray(LABELS[:24])[scores.argmax(axis=1)]):
                raise ValueError("External labels differ from event argmax")
        metadata = json.loads((source / "metadata.json").read_text())
        if metadata["audio_sha256"] != file_hash(record["audio"]):
            raise ValueError("External prediction uses a different recording")
        for key in ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels",
                    "sample_rate", "fps", "segment_seconds"):
            if metadata[key] != expected_external[key]:
                raise ValueError(f"External inference configuration differs: {key}")
        if metadata["onset_threshold"] != 0.3:
            raise ValueError("External onset threshold differs")
        predictions, paths, projection, seconds = predict_methods(features, times, scores, config)
        if predictions["joint_model"] != read_intervals(source / "prediction.csv"):
            raise AssertionError("Unrestricted output differs from the released model")
        folder = directory / "predictions" / record["id"]
        save_intervals(folder / "reference.csv", record["reference"])
        np.savez_compressed(folder / "evidence.npz", times=times, neural=scores,
                            projection=projection, **{f"path_{k}": v for k, v in paths.items()})
        for method, prediction in predictions.items():
            save_intervals(folder / f"{method}.csv", prediction)
            metrics = evaluate_intervals(record["reference"], prediction, record["duration"])
            rows.append({"recording": record["recording"], "channel": record["channel"],
                         "id": record["id"], "method": method, **metrics})
        checks.append({"id": record["id"], "event_count": len(times),
                       "unrestricted_equals_released": True, "neural_identity": True,
                       "cached_decode_seconds": seconds})
        for filename in ("events.npz", "prediction.csv", "metadata.json"):
            path = source / filename
            inputs[str(path.relative_to(ROOT))] = file_hash(path)
        print(f"{name}: {record['id']}", flush=True)
    summary = []
    for method in sorted({r["method"] for r in rows}):
        for channel in ("pooled", "phone", "line"):
            selected = [r for r in rows if r["method"] == method
                        and (channel == "pooled" or r["channel"] == channel)]
            summary.append({"method": method, "channel": channel, **pooled_metrics(selected)})
    save_json(directory / "per_recording.json", rows)
    save_csv(directory / "summary.csv", summary)
    save_json(directory / "checks.json", checks)
    save_json(directory / "inputs.json", inputs)
    return summary


def freeze(output):
    target = output / "freeze.json"
    if target.exists():
        raise FileExistsError(target)
    files = list((ROOT / "chordrec").glob("*.py"))
    files += list((ROOT / "tests").glob("test_complement*.py"))
    files += list(PROTOCOL.parent.glob("*.py")) + [PROTOCOL]
    files += [ROOT / "results/strumming_comparison/baseline_selection.json",
              ROOT / "results/strumming_comparison/external/development/run.json",
              ROOT / "configs/note_projection.json", MANIFEST,
              output / "diagnostic/summary.csv", output / "diagnostic/provenance.json"]
    for name, *_ in EXPOSED:
        files += [output / name / filename for filename in ("summary.csv", "checks.json", "inputs.json")]
    sources = {str(path.relative_to(ROOT)): file_hash(path) for path in files}
    for name in sources:
        destination = output / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    source = ROOT.parent / "external/strumming-model"
    context = json.loads((ROOT / "results/strumming_comparison/external/development/run.json").read_text())
    external_sources = {name: file_hash(source / name) for name in context["source_sha256"]}
    if external_sources != context["source_sha256"]:
        raise ValueError("External implementation changed")
    checkpoint = source / "checkpoints/wc/step=19000-f1=0.8225.ckpt"
    checkpoint_hash = file_hash(checkpoint)
    previous = json.loads((ROOT / "results/strumming_comparison/confirmation_freeze.json").read_text())
    if checkpoint_hash != previous["checkpoint_sha256"]:
        raise ValueError("External checkpoint changed")
    save_json(target, {"created_utc": datetime.now(timezone.utc).isoformat(),
                       "sources": sources, "confirmation_manifest_sha256": file_hash(MANIFEST),
                       "external_root": str(source), "external_sources": external_sources,
                       "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                       "selection": "One fixed relative-evidence candidate, no parameter search.",
                       "primary_criterion": "Fewer stable switches, no lower labelled-change recall or duration accuracy than joint_model."})
    print(f"Frozen {len(sources)} local sources and inputs", flush=True)


def check_freeze(output):
    document = json.loads((output / "freeze.json").read_text())
    for name, expected in document["sources"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    for name, expected in document["external_sources"].items():
        if file_hash(Path(document["external_root"]) / name) != expected:
            raise ValueError(f"External source changed: {name}")
    if file_hash(document["checkpoint"]) != document["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")
    if file_hash(MANIFEST) != document["confirmation_manifest_sha256"]:
        raise ValueError("Confirmation manifest changed")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("exposed", "freeze", "check", "confirmation"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.stage == "exposed":
        for name, manifest, split, external, dataset in EXPOSED:
            run_split(name, ROOT / manifest, split, ROOT / external,
                      ROOT / "docs/datasets" / dataset / "features", args.output)
    elif args.stage == "freeze":
        freeze(args.output)
    else:
        check_freeze(args.output)
        if args.stage == "confirmation":
            run_split("confirmation", MANIFEST, "confirmation", args.output / "external/confirmation",
                      ROOT / "docs/datasets/klangio_complementarity/features", args.output)
            check_freeze(args.output)
        else:
            print("Frozen inputs match")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
