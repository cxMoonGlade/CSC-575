"""Reconstruct one fixed excursion candidate on already exposed evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec.complement_decode import path_intervals
from chordrec.complement_analysis import primary_criterion
from chordrec.complement_study import EXPOSED, check_freeze
from chordrec.run import read_intervals, save_csv, save_intervals, save_json
from chordrec.strum_metrics import evaluate_intervals
from chordrec.whole_decode import anchored_excursion_path

OUTPUT = ROOT / "results/whole_change/anchored_exposed"
FREEZE = HERE / "anchored_exposed_freeze.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records():
    result = []
    study = ROOT / "results/complementary_evidence"
    for name in [r[0] for r in EXPOSED] + ["confirmation"]:
        for row in json.loads((study / name / "per_recording.json").read_text()):
            if row["method"] != "joint_model":
                continue
            folder = study / name / "predictions" / row["id"]
            result.append({"id": row["id"], "population": name, "recording": row["recording"],
                           "channel": row["channel"], "duration": row["duration_seconds"],
                           "folder": str(folder.relative_to(ROOT)), "original_metrics": row})
    controls = ROOT / "results/whole_change/controlled/evaluation"
    for row in json.loads((controls / "per_clip.json").read_text()):
        if row["method"] == "joint_model":
            result.append({"id": row["id"], "population": "constructed_exposed",
                           "recording": row["pair_id"], "channel": "constructed",
                           "duration": row["duration_seconds"],
                           "folder": str((controls / "predictions" / row["id"]).relative_to(ROOT)),
                           "original_metrics": row})
    if len(result) != 784:
        raise ValueError("Expected all 80 real channel files and 704 constructed clips")
    return result


def freeze():
    verify_inherited()
    if FREEZE.exists() or OUTPUT.exists():
        raise FileExistsError("Use the existing freeze or a separately declared revision")
    rows = records()
    paths = [Path(__file__), HERE / "anchored_excursion_protocol.md",
             ROOT / "chordrec/whole_decode.py", ROOT / "tests/test_whole_decode.py"]
    for row in rows:
        paths += [ROOT / row["folder"] / filename for filename in ("evidence.npz", "reference.csv", "joint_model.csv")]
    saved = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    with FREEZE.open("x") as stream:
        json.dump({"date": "2026-12-06", "sources": saved, "records": rows,
                   "scope": "Fixed candidate reconstruction on exposed materials only"}, stream, indent=2)
        stream.write("\n")
    print(f"Frozen {len(rows)} records and {len(saved)} files", flush=True)


def verify_inherited():
    check_freeze(ROOT / "results/complementary_evidence")
    from controlled_execute import check
    check()


def check():
    verify_inherited()
    document = json.loads(FREEZE.read_text())
    for path, expected in document["sources"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen exposed input changed: {path}")
    return document


def transitions(prediction):
    return {(float(b[0]), a[2], b[2]) for a, b in zip(prediction, prediction[1:])
            if a[2] != b[2] and abs(a[1] - b[0]) < 1e-9}


def matches(metrics):
    return {(p["reference_time"], p["before"], p["after"]) for p in metrics["change_pairs"]}


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(val) for val in value]
    return value


def run():
    frozen = check()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    output_rows = []
    started = time.perf_counter()
    for record in frozen["records"]:
        source = ROOT / record["folder"]
        with np.load(source / "evidence.npz", allow_pickle=False) as data:
            arrays = {k: data[k].copy() for k in data.files}
        before = path_intervals(arrays["times"], arrays["path_joint_model"], record["duration"])
        if before != read_intervals(source / "joint_model.csv"):
            raise ValueError("Saved joint path differs from its interval output")
        tick = time.perf_counter()
        path, evidence = anchored_excursion_path(arrays["times"], arrays["neural"], arrays["projection"], record["duration"])
        if not np.array_equal(evidence["original_path"], arrays["path_joint_model"]):
            raise ValueError("Candidate and saved output use different original paths")
        after = path_intervals(arrays["times"], path, record["duration"])
        decoder_seconds = time.perf_counter() - tick
        old_edges, new_edges = transitions(before), transitions(after)
        count = len(evidence["selected_run_indices"])
        if not new_edges <= old_edges or len(old_edges) - len(new_edges) != 2 * count:
            raise AssertionError("Output violates transition preservation")
        # References enter only after predictions and structural checks.
        reference = read_intervals(source / "reference.csv")
        original = evaluate_intervals(reference, before, record["duration"])
        edited = evaluate_intervals(reference, after, record["duration"])
        for key in ("correct_seconds", "scoreable_seconds", "stable_switches", "change_matches"):
            if abs(original[key] - record["original_metrics"][key]) > 1e-7:
                raise ValueError(f"Original metric differs: {record['id']}/{key}")
        if edited["stable_switches"] > original["stable_switches"]:
            raise AssertionError("Stable switch count increased despite event-set inclusion")
        removed_matches = sorted(matches(original) - matches(edited))
        row = {key: record[key] for key in ("id", "population", "recording", "channel")}
        row.update(selected_excursions=count, decoder_seconds=decoder_seconds,
                   removed_edges=[list(t) for t in sorted(old_edges - new_edges)],
                   lost_reference_changes=[list(t) for t in removed_matches],
                   original=original, edited=edited,
                   correct_seconds_delta=edited["correct_seconds"] - original["correct_seconds"],
                   stable_switches_delta=edited["stable_switches"] - original["stable_switches"],
                   change_matches_delta=edited["change_matches"] - original["change_matches"])
        output_rows.append(row)
        folder = OUTPUT / record["population"] / record["id"]
        save_intervals(folder / "anchored_excursion.csv", after)
        save_json(folder / "evidence.json", jsonable(evidence))
    grouped = defaultdict(list)
    for row in output_rows:
        grouped[row["population"]].append(row)
        if row["population"] != "constructed_exposed":
            grouped["all_40_real_exposed"].append(row)
    summaries = []
    for population, group in grouped.items():
        summary = {"population": population, "files": len(group),
                   "source_groups": len({r["recording"] for r in group}),
                   "selected_excursions": sum(r["selected_excursions"] for r in group),
                   "lost_reference_changes": sum(len(r["lost_reference_changes"]) for r in group)}
        for name in ("original", "edited"):
            for key in ("correct_seconds", "scoreable_seconds", "stable_switches", "change_matches", "change_reference_count"):
                summary[f"{name}_{key}"] = sum(r[name][key] for r in group)
            summary[f"{name}_duration_accuracy"] = summary[f"{name}_correct_seconds"] / summary[f"{name}_scoreable_seconds"]
        summary.update(primary_criterion(
            {key: summary[f"original_{key}"] for key in ("stable_switches", "correct_seconds", "change_matches")},
            {key: summary[f"edited_{key}"] for key in ("stable_switches", "correct_seconds", "change_matches")}))
        summary["original_reference_identities_preserved"] = summary["lost_reference_changes"] == 0
        summary["preservation_gate"] = (summary["duration_accuracy_preserved"]
                                         and summary["original_reference_identities_preserved"])
        summary["every_file_preservation_gate"] = all(
            r["correct_seconds_delta"] >= -1e-9 and not r["lost_reference_changes"] for r in group)
        summary["controls_required_gate"] = (summary["every_file_preservation_gate"]
                                              if population == "constructed_exposed" else None)
        summary["primary_development_gate"] = (summary["passes_joint_criterion"]
                                                and summary["original_reference_identities_preserved"]
                                                if population == "all_40_real_exposed" else None)
        summaries.append(summary)
    save_json(OUTPUT / "per_recording.json", output_rows)
    save_json(OUTPUT / "summary.json", summaries)
    save_csv(OUTPUT / "summary.csv", summaries)
    save_json(OUTPUT / "run.json", {"records": len(output_rows), "freeze_sha256": digest(FREEZE),
                                    "evaluation_wall_seconds": time.perf_counter() - started,
                                    "cached_decoder_seconds": sum(r["decoder_seconds"] for r in output_rows),
                                    "cost_scope": "Saved acoustic evidence was reused; decoder times are not full pipeline runtimes",
                                    "scope": "Exposed-data development reconstruction; no confirmation claim"})
    check()
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check", "run"))
    action = parser.parse_args().stage
    {"freeze": freeze, "check": check, "run": run}[action]()
