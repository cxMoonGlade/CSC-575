"""Run main's framewise recognizer on the five previously exposed recording sets."""

import argparse
import csv
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/datasets"
RESULTS = ROOT / "results"
ARCHIVES = {
    "guitarset_dev": RESULTS / "decoder_calibration/development",
    "idmt_fast": RESULTS / "decoder_calibration/idmt_fast",
    "idmt_slow": RESULTS / "optimization_v2/external",
    "klangio_dev": RESULTS / "strumming_comparison/development",
    "klangio_confirmation": RESULTS / "strumming_comparison/confirmation",
}
FIELDS = """audio_seconds correct_seconds scoreable_seconds duration_accuracy root_accuracy
boundary_f1 stable_seconds stable_switches stable_switches_per_minute change_matches
change_reference_count change_predicted_count change_precision change_recall change_f1
runtime_seconds""".split()

sys.path.insert(0, str(ROOT))
import soundfile as sf
from threadpoolctl import threadpool_limits

from chordrec.calibrate import development_records, sha256, verify_hashes
from chordrec.idmt import load_chords
from chordrec.run import read_intervals, save_csv, save_intervals, save_json
from chordrec.strum_metrics import evaluate_intervals
from chordrec.strum_study import load_records, pooled_metrics
from experiments.root_validation.compare import aggregate, prepare, score_prediction


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def recognizer(main):
    # Keep the developer branch's scorers and the main branch's predictor separate.
    spec = importlib.util.spec_from_file_location("stage1_main", main / "chordrec/__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return importlib.import_module("stage1_main.note_predict").recognize


def slow_records():
    folder = DATA / "IDMT-SMT-Guitar"
    archive = ARCHIVES["idmt_slow"]
    sources = (read_json(folder / "audio_sources.json")["recordings"]
               + read_json(folder / "metadata_sources.json")["files"])
    hashes = {r["archive_path"]: r["sha256"] for r in sources}
    records = []
    for entry in read_json(archive / "input_validation.json")["recordings"]:
        verify_hashes(folder, {entry[k]: hashes[entry[k]] for k in ("audio", "annotation")})
        piece = entry["piece_id"]
        audio = folder / entry["audio"]
        ref, _ = load_chords(folder / entry["annotation"])
        old_ref = read_intervals(archive / "predictions" / piece / "reference.csv")
        if ref != old_ref or sf.info(audio).duration != entry["audio_seconds"]:
            raise ValueError(f"IDMT slow input changed for {piece}")
        records.append(dict(recording=piece, audio=audio, reference=ref))
    return records


def recording_sets():
    dev = development_records(ROOT)  # Only progressions 1 and 2.
    protocol = read_json(RESULTS / "decoder_calibration/protocol.json")
    paths = [str(r[k].relative_to(ROOT)) for r in dev for k in ("audio", "annotation")]
    verify_hashes(ROOT, {key: protocol["inputs"][key] for key in paths})
    _, _, fast, _ = prepare(SimpleNamespace(
        data_root=DATA / "IDMT-SMT-Guitar-fast",
        previous_selection=RESULTS / "root_optimization/fast/previous_selection.json",
    ))
    slow = slow_records()
    if sorted(r["recording"] for r in slow) != sorted(r["recording"] for r in fast):
        raise ValueError("IDMT fast and slow piece IDs differ")
    manifest = DATA / "klangio_gst/manifest.json"
    baseline = read_json(RESULTS / "strumming_comparison/baseline_selection.json")
    if sha256(manifest) != baseline["manifest_sha256"] or baseline["penalty"] != 8:
        raise ValueError("Unexpected Klangio split or archived penalty")
    return dict(guitarset_dev=dev, idmt_fast=fast, idmt_slow=slow,
                klangio_dev=load_records(manifest, "development"),
                klangio_confirmation=load_records(manifest, "confirmation"))


def archive_rows(dataset):
    """Read raw and decoded controls and the original per-file scoring support."""
    folder = ARCHIVES[dataset]
    summary = read_csv(folder / "summary.csv")
    if dataset.startswith("klangio"):
        rows = read_json(folder / "per_recording.json")
        support = {f"{r['recording']}_{r['channel']}": r for r in rows if r["method"] == "projection_raw"}
        controls = [(r["method"], 8 if r["method"] == "projection_viterbi" else None, r)
                    for r in summary if r["channel"] == "pooled" and r["method"].startswith("projection_")]
    else:
        rows = read_csv(folder / "per_recording.csv")
        support = {r["recording"]: r for r in rows if r["method"] == "long" and r["decoder"] == "raw"}
        controls = []
        for r in summary:
            if r["method"] not in ("long", "projection") or r["decoder"] not in ("raw", "shared", "viterbi"):
                continue
            decoded = r["decoder"] != "raw"
            if dataset == "idmt_slow":
                # The slow archive reports totals in its per-recording table.
                subset = [x for x in rows if x["method"] == r["method"] and x["decoder"] == r["decoder"]]
                for key in ("correct_seconds", "scoreable_seconds", "audio_seconds"):
                    r[key] = sum(float(x[key]) for x in subset)
                r["penalty"] = read_json(folder / "configurations.json")["long"]["switch_penalty"]
            method = r["method"] + ("_viterbi" if decoded else "_raw")
            controls.append((method, float(r["penalty"]) if decoded else None, r))
    return support, controls


def summarize(dataset, method, penalty, source, metrics, valid):
    return dict(dataset=dataset, method=method, penalty=penalty, source=source,
                audio_files=metrics.get("audio_files", metrics.get("recordings")),
                scoreable_recordings=valid, **{key: metrics.get(key) for key in FIELDS})


def run_dataset(dataset, records, recognize, output):
    support, controls = archive_rows(dataset)
    strums = dataset.startswith("klangio")
    if len(records) != len(support) or {r.get("id", r["recording"]) for r in records} != set(support):
        raise ValueError(f"Input IDs differ from the {dataset} archive")
    rows, details = [], []
    for record in records:
        name = record.get("id", record["recording"])
        duration = sf.info(record["audio"]).duration
        start = time.perf_counter()
        prediction = recognize(record["audio"])
        runtime = time.perf_counter() - start
        if prediction[0][0] != 0 or prediction[-1][1] != duration:
            raise ValueError(f"Incomplete output for {name}")
        score = evaluate_intervals if strums else score_prediction
        row = score(record["reference"], prediction, duration)
        row.update(audio_seconds=duration, runtime_seconds=runtime)
        for key in (("scoreable_seconds", "stable_seconds", "change_reference_count") if strums
                    else ("scoreable_seconds", "reference_boundaries")):
            if abs(row[key] - float(support[name][key])) > 1e-6:
                raise ValueError(f"Changed {key} for {dataset}/{name}")
        rows.append(row)
        details.append(dict(dataset=dataset, recording=name, channel=record.get("channel"),
                            method="fmp", **{key: row.get(key) for key in FIELDS}))
        save_intervals(output / "predictions" / dataset / f"{name}.csv", prediction)

    valid = sum(r["scoreable_seconds"] > 0 for r in rows)
    totals = pooled_metrics(rows) if strums else aggregate(rows)
    totals.update(audio_seconds=sum(r["audio_seconds"] for r in rows),
                  runtime_seconds=sum(r["runtime_seconds"] for r in rows))
    summaries = [summarize(dataset, "fmp", None, "main/chordrec/note_predict.py", totals, valid)]
    source = str((ARCHIVES[dataset] / "summary.csv").relative_to(ROOT))
    for method, penalty, old in controls:
        for key in (("scoreable_seconds", "stable_seconds", "change_reference_count") if strums
                    else ("scoreable_seconds",)):
            if abs(float(old[key]) - totals[key]) > 1e-6:
                raise ValueError(f"Archive and rerun disagree on {dataset}/{method}/{key}")
        summaries.append(summarize(dataset, method, penalty, source, old, valid))
    print(f"{dataset}  {valid}/{len(records)} scoreable  {totals['duration_accuracy']:.3%}", flush=True)
    return summaries, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    recognize = recognizer(args.main)
    groups = recording_sets()
    summaries, details = [], []
    with threadpool_limits(limits=1):
        recognize(groups["guitarset_dev"][0]["audio"])
        for dataset, records in groups.items():
            summary, rows = run_dataset(dataset, records, recognize, args.output)
            summaries.extend(summary)
            details.extend(rows)
    save_csv(args.output / "summary.csv", summaries)
    save_csv(args.output / "per_recording.csv", details)
    save_json(args.output / "metadata.json", dict(
        main_commit=subprocess.check_output(["git", "-C", args.main, "rev-parse", "HEAD"], text=True).strip(),
        main_sha256={p.name: sha256(p) for p in sorted((args.main / "chordrec").glob("*.py"))},
        driver_sha256=sha256(Path(__file__)),
        archive_sha256={key: sha256(path / "summary.csv") for key, path in ARCHIVES.items()},
        inference="Stage 1 recognize(audio) with default arguments. No training, tuning or decoding penalty.",
        runtime="Seconds per call including audio read, after one warmup. Serial with one BLAS thread.",
        scoring="Pooled duration accuracy. The GuitarSet development split uses progressions 1 and 2. "
                "GuitarSet and IDMT include reference N. Their root scores exclude N. "
                "Klangio excludes N, gaps and unsupported labels. Each performance has two channels. "
                "Labelled changes have 100 ms tolerance and stable interiors have 100 ms margins.",
        archive="The controls are prior results. Blank fields indicate unreported or inapplicable metrics. "
                "Klangio confirmation is the previously evaluated split.",
    ))


if __name__ == "__main__":
    main()
