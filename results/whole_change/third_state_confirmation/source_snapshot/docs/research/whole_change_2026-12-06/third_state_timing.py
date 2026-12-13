"""Measure complete joint and third-state pipelines on frozen confirmation audio.

The confirmation runner and its complete source/input freeze are prerequisites.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
LEGACY = ROOT / "docs/research/complementary_evidence_2026-12-04/time_methods.py"
spec = importlib.util.spec_from_file_location("frozen_relative_timing", LEGACY)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
METHODS = ("joint_model", "full_state_relabel")


def run_method(method, audio, config, worker):
    """Recompute all acoustic inputs; saved output is used only by the caller."""
    import numpy as np
    from chordrec.complement_decode import path_intervals, projection_cells
    from chordrec.projection import extract_projected_features
    from chordrec.whole_relabel import full_state_excursion_path
    if method not in METHODS:
        raise ValueError(method)
    started = time.perf_counter()
    neural = worker.predict(audio, method == "full_state_relabel")
    received = time.perf_counter()
    components = dict(neural["timing"], neural_worker_wall_seconds=received - started,
                      projection_audio_features_seconds=0.0, projection_cells_seconds=0.0,
                      excursion_decode_seconds=0.0, path_intervals_seconds=0.0)
    if method == "joint_model":
        prediction = neural["intervals"]
    else:
        features = extract_projected_features(audio, config)
        features["chroma"] = features["harmonic"]
        extracted = time.perf_counter()
        onsets = np.asarray(neural["times"], dtype=float)
        scores = np.asarray(neural["scores"], dtype=float).reshape((-1, 24))
        projection = projection_cells(features, onsets)
        pooled = time.perf_counter()
        path, _ = full_state_excursion_path(onsets, scores, projection, float(features["duration"]), action="relabel")
        decoded = time.perf_counter()
        prediction = path_intervals(onsets, path, float(features["duration"]))
        ended = time.perf_counter()
        components.update(projection_audio_features_seconds=extracted - received,
                          projection_cells_seconds=pooled - extracted,
                          excursion_decode_seconds=decoded - pooled,
                          path_intervals_seconds=ended - decoded)
    components["wall_seconds"] = time.perf_counter() - started
    return prediction, components


def benchmark(study):
    command_start = time.perf_counter()
    from threadpoolctl import threadpool_limits
    from third_state_confirmation import check
    from anchored_study import digest, save
    from chordrec.run import read_intervals, save_csv, save_intervals
    from chordrec.strum_timing import compare_intervals, environment_info
    manifest, frozen = check(study)
    output = study / "timing"
    if output.exists():
        raise FileExistsError(output)
    records = sorted(manifest["records"], key=lambda row: (row["recording"], row["channel"]))
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Repeated audio ID")
    expected, hashes = {}, {}
    for record in records:
        for method in METHODS:
            path = study / "evaluation/predictions" / record["id"] / f"{method}.csv"
            expected[record["id"], method] = read_intervals(path)
            hashes[str(path.relative_to(ROOT))] = digest(path)
    recording_index = {name: i for i, name in enumerate(sorted({r["recording"] for r in records}))}
    channel_index = {name: i for i, name in enumerate(sorted({r["channel"] for r in records}))}
    jobs = [(row, method) for row in records
            for method in (METHODS if (recording_index[row["recording"]] + channel_index[row["channel"]]) % 2 == 0
                           else METHODS[::-1])]
    output.mkdir(parents=True)
    settings = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "rounds": 1,
        "execution_freeze_sha256": digest(study / "execution_freeze.json"),
        "manifest_sha256": digest(study / "manifest.json"),
        "expected_output_sha256": hashes,
        "job_order": [[r["id"], m] for r, m in jobs],
        "order_policy": "Sorted recording/channel IDs; reverse method order with both recording and channel index, balancing paired channels across successive recordings.",
        "includes": "Each call rereads audio, resamples, performs neural inference and event decoding, and returns intervals. The excursion call additionally recomputes projection features, onset-cell means and the complete excursion decision. Process communication is included.",
        "excludes": "Per-call wall excludes startup, imports, model loading, warmup, hashing, output comparison and file writing. Worker startup and warmup are recorded separately. Internal command wall includes these operations after benchmark entry; main Python startup and top-level imports require the external process timer. No reference scoring is performed here.",
        "cache_policy": "No saved acoustic features, onset arrays or predictions enter timed prediction. OS file caches, kernels and in-memory projection dictionary may be warm.",
        "interpretation": "One descriptive timing round; offline throughput, not streaming latency. Nested component timers must not be added to their containing wall timers.",
    }
    args = SimpleNamespace(external_python=ROOT.parent / ".venv-strumming/bin/python",
                           source=Path(frozen["external_root"]),
                           checkpoint=Path(frozen["checkpoint"]), device="cuda")
    rows = []
    with (output / "worker.log").open("x") as log, threadpool_limits(limits=1):
        worker = legacy.ModelWorker(args, log)
        try:
            settings["worker"] = worker.context
            settings["worker_startup_seconds"] = worker.startup_seconds
            for key in ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels",
                        "sample_rate", "fps", "segment_seconds", "device", "cpu_threads"):
                if worker.context[key] != manifest["external_context"][key]:
                    raise ValueError(f"Timing context differs: {key}")
            if manifest["threshold"] != 0.3:
                raise ValueError("Legacy timing worker has a fixed onset threshold of 0.3")
            warmups = {}
            for method in METHODS:
                actual, cost = run_method(method, ROOT / records[0]["audio"], manifest["config"], worker)
                compare_intervals(actual, expected[records[0]["id"], method], tolerance=0.0)
                warmups[method] = cost
            settings["pipeline_warmup"] = warmups
            settings["main_environment"] = environment_info()
            settings["cpu"] = subprocess.check_output(["lscpu"], text=True)
            save(output / "settings.json", settings)
            for index, (record, method) in enumerate(jobs):
                actual, cost = run_method(method, ROOT / record["audio"], manifest["config"], worker)
                error = compare_intervals(actual, expected[record["id"], method], tolerance=0.0)
                rows.append({key: record[key] for key in ("id", "recording", "channel", "cohort")} | {
                    "order": index, "method": method, "audio_seconds": record["duration_seconds"], **cost,
                    "runtime_over_audio": cost["wall_seconds"] / record["duration_seconds"],
                    "maximum_endpoint_difference_seconds": error, "matches_saved_predictions": True})
                save_intervals(output / "predictions" / record["id"] / f"{method}.csv", actual)
                save_csv(output / "per_file.csv", rows)
                print(f"[{index + 1}/{len(jobs)}] {record['id']} {method}", flush=True)
        except Exception as error:
            save(output / "failure.json", {"error": repr(error), "completed": len(rows)})
            raise
        finally:
            worker.close()
    check(study)
    for path, expected_hash in hashes.items():
        if digest(ROOT / path) != expected_hash:
            raise ValueError(f"Saved comparison output changed: {path}")
    summary = []
    for cohort in ("all", *sorted({r["cohort"] for r in rows})):
        for method in METHODS:
            selected = [r for r in rows if r["method"] == method and (cohort == "all" or r["cohort"] == cohort)]
            totals = {key: sum(r[key] for r in selected) for key in rows[0]
                      if key.endswith("_seconds") and key != "maximum_endpoint_difference_seconds"}
            summary.append({"cohort": cohort, "method": method, "audio_files": len(selected), **totals,
                            "runtime_over_audio": totals["wall_seconds"] / totals["audio_seconds"],
                            "all_predictions_exact": True})
    save(output / "per_file.json", rows)
    save(output / "summary.json", summary)
    save_csv(output / "summary.csv", summary)
    artifacts = {str(p.relative_to(ROOT)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    save(output / "artifacts.json", artifacts)
    save(output / "run.json", {"calls": len(rows), "all_predictions_exact": True,
                              "source_and_input_hashes_unchanged": True,
                              "execution_freeze_sha256": digest(study / "execution_freeze.json"),
                              "command_internal_wall_before_run_write_seconds": time.perf_counter() - command_start,
                              "cost_scope": "Command wall excludes Python and top-level module startup and final run.json write; includes validation, warmups, all calls, output checks/writes, worker shutdown and artifact hashing."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/whole_change/third_state_confirmation")
    benchmark(parser.parse_args().study)
