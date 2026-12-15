"""Run Stage 1 on the recordings used for grouped sequence fitting."""

import argparse
import csv
import hashlib
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results/whole_change/structured_sequence"
sys.path.insert(0, str(ROOT))
from chordrec.strum_metrics import evaluate_intervals
from chordrec.strum_study import pooled_metrics


def load_main(main):
    spec = importlib.util.spec_from_file_location("walkthrough", main / "chordrec/__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    from walkthrough import note_predict
    return note_predict


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audio_index(root):
    directories = ["IDMT-SMT-Guitar", "IDMT-SMT-Guitar-fast", "klangio_gst/audio",
                   "klangio_onset_mechanisms/audio", "klangio_complementarity/audio",
                   "whole_change_confirmation/audio"]
    return {hashlib.sha256(path.read_bytes()).hexdigest(): path
            for folder in directories for path in (root / folder).rglob("*.wav")}


def score(main, record, prediction):
    ref = json.loads((main / record["reference"]).read_text())
    if ref["id"] != record["id"]:
        raise ValueError(record["id"])
    metric = evaluate_intervals(ref["reference"], prediction, record["duration"],
                                tolerance=0.1, stable_margin=0.1)
    np.testing.assert_allclose(metric["scoreable_seconds"], record["full_support_seconds"],
                               rtol=0, atol=1e-7)
    return metric


def identifiers(record):
    return {k: record[k] for k in ("id", "dataset", "fit_group", "fold")}


def summary(dataset, method, records, metrics):
    rows = [metrics[r["id"]] for r in records if r["dataset"] == dataset]
    result = pooled_metrics(rows)
    for key in ("boundary_matches", "boundary_reference_count"):
        result[key] = sum(row[key] for row in rows)
    result["zero_support_records"] = sum(row["scoreable_seconds"] == 0 for row in rows)
    return dict(dataset=dataset, method=method, **result)


def verify(row, baseline):
    archived = json.loads((STUDY / "full_output/summary.json").read_text())["rows"]
    old, = [x for x in archived if x["level"] == "dataset" and x["name"] == row["dataset"]
            and x["method"] == baseline]
    keys = ["scoreable_seconds", "stable_seconds", "change_reference_count",
            "boundary_reference_count", "zero_support_records"]
    if row["method"] == baseline:
        keys += ["correct_seconds", "stable_switches", "change_matches", "boundary_matches"]
    for key in keys:
        np.testing.assert_allclose(row[key], old[key], rtol=0, atol=1e-6, err_msg=key)


def initialize(main):
    global model
    model = load_main(main)


def extract(task):
    main, output, record, path = task
    key = record["id"]
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    edges, chroma = model.features(samples.mean(axis=1), rate)
    np.testing.assert_allclose(edges[[0, -1]], [0, record["duration"]], atol=1e-7, rtol=0)
    if not (np.all(np.diff(edges) > 0) and np.isfinite(chroma).all()
            and chroma.shape == (len(edges) - 1, 12)):
        raise ValueError(key)
    prediction = model.intervals(edges[:-1], model.decode(chroma), edges[-1])
    np.savez_compressed(output / "features" / f"{key}.npz", edges=edges, chroma=chroma)
    write_csv(output / "predictions" / f"{key}.csv",
              [dict(start=a, end=b, label=c) for a, b, c in prediction])
    return score(main, record, prediction)


def run(main, output, workers):
    records = json.loads((STUDY / "manifest.json").read_text())["records"]
    paths = audio_index(main / "docs/datasets")
    tasks = [(main, output, r, paths[r["audio_sha256"]]) for r in records]
    for folder in ("features", "predictions"):
        (output / folder).mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(main,)) as pool:
        metrics = {r["id"]: m for r, m in zip(records, pool.map(extract, tasks), strict=True)}
    rows = []
    for _, _, record, path in tasks:
        metric = metrics[record["id"]]
        rows.append(dict(**identifiers(record), audio=path.relative_to(main),
                         audio_sha256=record["audio_sha256"],
                         **{k: v for k, v in metric.items() if not isinstance(v, (list, dict))}))
    write_csv(output / "per_recording.csv", rows)
    totals = [summary(d, "stage1", records, metrics) for d in ("idmt", "klangio")]
    for row in totals:
        verify(row, "joint_model")
        print(row)
    write_csv(output / "summary.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.main.resolve(), args.output.resolve(), args.workers)
