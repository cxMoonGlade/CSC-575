"""Freeze and observe original runs and their existing context evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec.strum_external import CHORD_LABELS

DEFAULT = ROOT / "results/whole_change/overlap_anchor"
CONTEXT = ROOT / "results/whole_change/overlap_context"
ANCHOR = ROOT / "results/whole_change/anchor_temporal"
N13 = ROOT / "results/whole_change/grouped_identity"
PROTOCOL = HERE / "overlap_anchor_protocol.md"
CONTROL = "fender_A2_major_10__ABA__m50__every_0.5"
ALT_STATUS = ("missing", "same", "flip_original_tied", "flip_original_below_top")
GEOMETRY = ("no_alternate", "local_edge", "real_frontend_padding", "context_padding", "core")


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def verify(hashes):
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen bytes changed: {name}")


def vector_summary(scores):
    values = np.asarray(scores)
    if values.shape != (24,) or values.dtype.kind not in "fi" or not np.isfinite(values).all():
        raise ValueError("Expected a finite real 24-channel vector")
    winner = int(np.argmax(values))
    other = np.flatnonzero(np.arange(24) != winner)
    runner = int(other[np.argmax(values[other])])
    return {"winner": winner, "runner_up": runner, "winner_score": float(values[winner]),
            "runner_up_score": float(values[runner]),
            "winner_margin": float(values[winner]) - float(values[runner]),
            "top_ties": int(np.count_nonzero(values == values[winner])),
            "top_states": np.flatnonzero(values == values[winner]).tolist()}


def state_rank(scores, state):
    if state is None:
        return None
    values = np.asarray(scores)
    if values.shape != (24,) or not 0 <= state < 24 or not np.isfinite(values).all():
        raise ValueError("Invalid state-rank input")
    value = values[state]
    above = int(np.count_nonzero(values > value))
    return {"score": float(value),
            "ordinal_rank": 1 + above + int(np.count_nonzero((values == value) & (np.arange(24) < state))),
            "rank_interval": [1 + above, int(np.count_nonzero(values >= value))]}


def _expect(actual, expected, name):
    if actual != expected:
        raise ValueError(f"Original prediction evidence differs: {name}")


def original_structure(times, a, duration, old_observables):
    """Validate original evidence and construct unique run/ABA identities."""
    old = old_observables["full_state_relabel"]
    _expect(old["schema"], "whole_relabel_v1", "schema")
    _expect(old["action"], "relabel", "action")
    _expect(old["chord_labels"], list(CHORD_LABELS), "class order")
    _expect(old["duration"], duration, "duration")
    _expect(old["epsilon"], 1e-12, "inherited eligibility epsilon")
    _expect(old["event_times"], times.tolist(), "event times")
    _expect(old["original_path"], a.tolist(), "original labels")
    ends = np.r_[times[1:], duration] if len(times) else np.empty(0)
    cuts = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)] if len(a) else [0]
    if len(old["runs"]) != len(cuts) - 1:
        raise ValueError("Original run count differs")
    runs, memberships = [], np.empty(len(a), dtype=int)
    for index, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        lo, hi = int(lo), int(hi)
        source = old["runs"][index]
        required = {"run_index": index, "event_start": lo, "event_end_exclusive": hi,
                    "event_count": hi - lo, "start": float(times[lo]), "end": float(ends[hi - 1]),
                    "duration_seconds": float(ends[hi - 1] - times[lo]), "state": int(a[lo]),
                    "label": CHORD_LABELS[a[lo]]}
        for key, expected in required.items():
            _expect(source[key], expected, f"run {index}:{key}")
        mean = np.asarray(source["projection_mean"], dtype=float)
        if mean.shape != (24,) or not np.isfinite(mean).all():
            raise ValueError("Invalid inherited projection mean")
        top = int(np.argmax(mean))
        _expect(source["projection_top1_state"], top, "original projection argmax")
        _expect(source["projection_top1_label"], CHORD_LABELS[top], "original projection label")
        memberships[lo:hi] = index
        runs.append({"run_index": index, "lo": lo, "hi": hi, "start": float(times[lo]),
                     "end": float(ends[hi - 1]), "state": int(a[lo]), "label": CHORD_LABELS[a[lo]],
                     "event_count": hi - lo, "duration_seconds": float(ends[hi - 1] - times[lo]),
                     "anchor_for": [], "middle_for": [],
                     "projection_mean": source["projection_mean"], "projection_top1_state": top,
                     "projection_top1_label": source["projection_top1_label"]})
    centers = [i for i in range(1, len(runs) - 1) if runs[i - 1]["state"] == runs[i + 1]["state"]]
    _expect([r["run_index"] for r in old["aba_rows"]], centers, "all original ABA centers")
    abas = []
    eligible, deleted, relabelled = [], [], []
    for center, source in zip(centers, old["aba_rows"]):
        left, middle, right = runs[center - 1:center + 2]
        aa, bb, cc = left["state"], middle["state"], middle["projection_top1_state"]
        expected = {"run_index": center, "left_run_index": center - 1, "right_run_index": center + 1,
                    "a_state": aa, "b_state": bb, "a": CHORD_LABELS[aa], "b": CHORD_LABELS[bb],
                    "event_start": middle["lo"], "event_end_exclusive": middle["hi"],
                    "start": middle["start"], "end": middle["end"],
                    "left_projection_argmax": left["projection_top1_state"],
                    "right_projection_argmax": right["projection_top1_state"],
                    "middle_projection_top1_state": cc, "middle_projection_top1_label": CHORD_LABELS[cc]}
        for key, value in expected.items():
            _expect(source[key], value, f"ABA {center}:{key}")
        margins = np.asarray([source[k] for k in ("left_margin", "middle_margin", "right_margin")], dtype=float)
        if not np.isfinite(margins).all():
            raise ValueError("Invalid inherited ABA margins")
        # Verify the saved predicate itself; do not recompute frame/event pooling.
        anchors = left["projection_top1_state"] == aa and right["projection_top1_state"] == aa
        below = bool(margins[1] < min(margins[0], margins[2]) - old["epsilon"])
        _expect(source["anchors_agree"], anchors, "original anchor predicate")
        _expect(source["inner_below_both"], below, "original contrast predicate")
        _expect(source["eligible"], anchors and below, "original eligibility")
        operation = "ineligible" if not source["eligible"] else "delete" if cc == aa else "relabel"
        _expect(source["operation"], operation, "original operation")
        _expect(source["deleted"], operation == "delete", "original deleted flag")
        _expect(source["relabelled"], operation == "relabel", "original relabelled flag")
        _expect(source["vetoed"], False, "original vetoed flag")
        output = bb if operation == "ineligible" else cc
        _expect(source["output_state"], output, "original output state")
        _expect(source["output_label"], CHORD_LABELS[output], "original output label")
        if source["eligible"]:
            eligible.append(center)
        if operation == "delete":
            deleted.append(center)
        elif operation == "relabel":
            relabelled.append(center)
        left["anchor_for"].append(center)
        right["anchor_for"].append(center)
        middle["middle_for"].append(center)
        abas.append({**source, "center_run_index": center, "left_run": center - 1,
                     "middle_run": center, "right_run": center + 1})
    for key, expected in (("eligible_run_indices", eligible), ("deleted_run_indices", deleted),
                          ("relabelled_run_indices", relabelled), ("vetoed_run_indices", [])):
        _expect(old[key], expected, key)
    return ends, memberships, runs, abas


def observe_record(record, arrays, geometry_rows, old_observables):
    times = np.asarray(arrays["times"], dtype=float)
    e, p, alt = (np.asarray(arrays[k]) for k in ("E", "P", "alternate_E"))
    available = np.asarray(arrays["alternate_available"])
    duration = float(record["duration"])
    if (times.ndim != 1 or len(times) != record["event_count"] or e.shape != (len(times), 24)
            or p.shape != e.shape or alt.shape != e.shape or available.shape != times.shape
            or available.dtype != np.bool_ or len(geometry_rows) != len(times)
            or not np.isfinite(duration) or duration <= 0 or not np.isfinite(times).all()
            or any(v.dtype.kind not in "fi" or not np.isfinite(v).all() for v in (e, p, alt))
            or np.any(np.diff(times) < 0) or np.any(times < 0) or np.any(times >= duration)):
        raise ValueError("Invalid original event arrays or geometry coverage")
    a, b = np.argmax(e, axis=1), np.argmax(p, axis=1)
    if not np.array_equal(a, arrays["a"]) or not np.array_equal(b, arrays["b"]):
        raise ValueError("Original class argmax differs from saved observations")
    ends, memberships, runs, abas = original_structure(times, a, duration, old_observables)
    events = []
    for j, geom in enumerate(geometry_rows):
        for key, expected in (("id", record["id"]), ("event_index", j), ("time", float(times[j])),
                              ("a", int(a[j])), ("b", int(b[j]))):
            _expect(geom[key], expected, f"event geometry {key}")
        if geom["geometry_group"] not in GEOMETRY or bool(geom["core"]) != (geom["geometry_group"] == "core"):
            raise ValueError("Unknown or inconsistent original context geometry")
        if bool(available[j]) != (geom["geometry_group"] != "no_alternate"):
            raise ValueError("Alternate availability disagrees with geometry")
        es, ps = vector_summary(e[j]), vector_summary(p[j])
        aa, bb = int(a[j]), int(b[j])
        z = int(np.argmax(alt[j])) if available[j] else None
        _expect(geom["z"], z, "original alternate argmax")
        alt_summary = vector_summary(alt[j]) if available[j] else None
        a_alt_top = bool(alt[j, aa] == alt[j].max()) if available[j] else None
        status = ("missing" if z is None else "same" if z == aa else
                  "flip_original_tied" if a_alt_top else "flip_original_below_top")
        run = runs[int(memberships[j])]
        other_a = np.flatnonzero(np.arange(24) != aa)
        event = {"id": record["id"], "dataset": record["dataset"], "source_group": record["source_group"],
                 "event_index": j, "run_index": run["run_index"], "time": float(times[j]),
                 "end": float(ends[j]), "cell_seconds": float(ends[j] - times[j]),
                 "a": aa, "b": bb, "z": z, "geometry_group": geom["geometry_group"],
                 "a_label": CHORD_LABELS[aa], "b_label": CHORD_LABELS[bb],
                 "z_label": CHORD_LABELS[z] if z is not None else None,
                 "core": bool(geom["core"]), "alternate_available": bool(available[j]),
                 "alternate_missing_reason": None if available[j] else geom.get("alternate_missing_reason", "no_alternate_in_original_segment_geometry"),
                 "is_anchor": bool(run["anchor_for"]), "is_middle": bool(run["middle_for"]),
                 "E_runner_up": es["runner_up"], "P_runner_up": ps["runner_up"],
                 "E_runner_up_label": CHORD_LABELS[es["runner_up"]],
                 "P_runner_up_label": CHORD_LABELS[ps["runner_up"]],
                 "E_winner_score": es["winner_score"], "P_winner_score": ps["winner_score"],
                 "E_runner_up_score": es["runner_up_score"], "P_runner_up_score": ps["runner_up_score"],
                 "E_winner_margin": es["winner_margin"], "P_winner_margin": ps["winner_margin"],
                 "P_a_signed_margin": float(p[j, aa]) - float(p[j, other_a].max()),
                 "E_top_ties": es["top_ties"], "P_top_ties": ps["top_ties"],
                 "E_top_states": es["top_states"], "P_top_states": ps["top_states"],
                 "alternate_top_states": alt_summary["top_states"] if alt_summary else None,
                 "alternate_top_ties": alt_summary["top_ties"] if alt_summary else None,
                 "P_a_is_top": bool(p[j, aa] == p[j].max()), "alternate_a_is_top": a_alt_top,
                 "P_relation": "same_argmax" if aa == bb else "different_argmax",
                 "alt_status": status, "z_in_E": state_rank(e[j], z), "z_in_P": state_rank(p[j], z)}
        for key in ("global_frame", "selected_segment", "selected_local_frame", "alternate_segment",
                    "alternate_local_frame", "selected_local_complete", "alternate_local_complete",
                    "real_frontend_complete", "selected_context_padding_samples", "alternate_context_padding_samples",
                    "frame_outside_true_crop", "dropped_endpoint_views", "seam_distance_frames"):
            if key in geom:
                event[key] = geom[key]
        events.append(event)
    result = {k: record[k] for k in ("id", "dataset", "population", "source_group", "in_primary_natural_scope")}
    result.update(duration=duration, events=events, runs=runs, abas=abas,
                  counts={"events": len(events), "runs": len(runs), "abas": len(abas),
                          "eligible_abas": sum(r["eligible"] for r in abas),
                          "unique_anchor_events": sum(r["is_anchor"] for r in events),
                          "unique_middle_events": sum(r["is_middle"] for r in events),
                          "alternate_available": int(available.sum()),
                          "alt_status": {key: sum(r["alt_status"] == key for r in events) for key in ALT_STATUS}})
    return result


def source_paths():
    return [Path(__file__), ROOT / "tests/test_overlap_anchor_observe.py", PROTOCOL,
            HERE / "overlap_anchor_annotate.py", ROOT / "tests/test_overlap_anchor_annotate.py",
            *[ROOT / "chordrec" / name for name in
              ("__init__.py", "strum_external.py", "model.py", "audio.py", "strum_metrics.py",
               "evaluate.py", "data.py", "regions.py")]]


def build_manifest(context=CONTEXT, anchor=ANCHOR, n13=N13):
    inputs = {}
    def track(path, expected=None):
        actual, name = digest(path), relative(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Inherited hash changed: {name}")
        if name in inputs and inputs[name] != actual:
            raise ValueError(f"Conflicting input inventories: {name}")
        inputs[name] = actual
        return actual
    def document(path, expected=None):
        track(path, expected)
        return read(path)
    n16_complete = document(context / "observations_complete.json")
    n16_freeze = document(context / "freeze.json", n16_complete["freeze_sha256"])
    n16 = document(context / "manifest.json", n16_freeze["manifest_sha256"])
    replay = document(context / "replay_complete.json", n16_complete["input_replay_complete_sha256"])
    document(context / "replay_artifacts.json", replay["artifacts_sha256"])
    if (replay["status"] != "complete" or not replay["all_original_outputs_exact"]
            or replay["freeze_sha256"] != inputs[relative(context / "freeze.json")]
            or replay["manifest_sha256"] != n16_freeze["manifest_sha256"]
            or n16_complete["reference_or_target_contents_read"] is not False
            or n16_complete["records"] != 418 or n16_complete["events"] != 38567):
        raise ValueError("Incomplete original context observation")
    frozen13 = document(n13 / "freeze.json", n16_freeze["inputs"][relative(n13 / "freeze.json")])
    manifest13 = document(n13 / "manifest.json", n16_freeze["inputs"][relative(n13 / "manifest.json")])
    frozen11 = document(anchor / "freeze.json", frozen13["inputs"][relative(anchor / "freeze.json")])
    manifest11 = document(anchor / "manifest.json", frozen11["manifest_sha256"])
    old13 = {r["id"]: r for r in manifest13["records"]}
    old11 = {r["id"]: r for r in manifest11["records"]}
    evaluation = {r["id"]: r for r in manifest11["evaluation_records"]}
    natural = n16["records"]
    if ({r["id"] for r in natural} != {r["id"] for r in manifest13["records"] if r["role"] == "real_oof"}
            or len(natural) != 418 or len({r["id"] for r in natural}) != 418):
        raise ValueError("The complete natural inventory is required")
    expected_observations = {relative(context / "observations" / (r["id"] + ext)) for r in natural for ext in (".npz", ".json")}
    expected_observations.add(relative(context / "observations/cutpoints.json"))
    if set(n16_complete["artifacts"]) != expected_observations:
        raise ValueError("Original observation inventory differs")
    records = []
    for source in [*natural, old11[CONTROL]]:
        ident = source["id"]
        row = {k: source[k] for k in ("id", "dataset", "population", "source_group", "channel", "duration", "event_count")}
        row["in_primary_natural_scope"] = ident != CONTROL
        row["zero_reference_support_inherited"] = old13[ident]["full_support_seconds"] == 0
        if row["in_primary_natural_scope"]:
            for key, ext in (("observation_npz", ".npz"), ("observation_json", ".json")):
                name = relative(context / "observations" / (ident + ext))
                row[key], row[key + "_sha256"] = name, track(ROOT / name, n16_complete["artifacts"][name])
        else:
            if source["duration"] != 4.5 or source["event_count"] != 7:
                raise ValueError("Supplementary construction changed")
            row["evidence"] = source["evidence"]
            row["evidence_sha256"] = track(ROOT / row["evidence"], frozen11["acoustic_inputs"][row["evidence"]])
            row["alternate_missing_reason"] = "single_segment_constructed_control_not_replayed"
        for key in ("target", "reference"):
            name = old13[ident][key]
            row[key], row[key + "_sha256"] = name, track(ROOT / name, frozen13["inputs"][name])
        for key in ("old_observables", "old_isolated_actions"):
            name = evaluation[ident][key]
            row[key], row[key + "_sha256"] = name, track(ROOT / name, frozen11["evaluation_inputs"][name])
        records.append(row)
    if (sum(r["event_count"] for r in records if r["in_primary_natural_scope"]) != 38567
            or sum(r["zero_reference_support_inherited"] for r in records if r["in_primary_natural_scope"]) != 26):
        raise ValueError("Natural event or inherited zero-support coverage differs")
    return {"schema": "overlap_anchor_manifest_v1", "records": records,
            "counts": {"records": 419, "primary_natural_records": 418, "primary_natural_events": 38567,
                       "supplementary_records": 1, "supplementary_events": 7, "zero_support_natural_records": 26},
            "expected_old_action_cases": {"natural": 36, "supplementary": 1},
            "scope": "All original natural runs/ABAs plus one fixed supplementary no-context construction; no new prediction paths.",
            "provenance_scope": "Consumed n16 observations and old prediction evidence are checked against prior ledgers. Target/reference/action files are hashed without semantic reads. Original audio and unconsumed historical artifacts are not rehashed."}, inputs


def prepare(study=DEFAULT, *, test_record=None):
    started = time.perf_counter()
    study = Path(study).resolve()
    if study.exists():
        raise FileExistsError("Preserve previous attempts")
    if test_record is None or not Path(test_record).is_file():
        raise ValueError("A saved completed pre-execution test record is required")
    sources = {relative(p): digest(p) for p in source_paths()}
    if any(Path(p).is_absolute() for p in sources):
        raise ValueError("Source snapshots must be project-local")
    manifest, inputs = build_manifest()
    inputs[relative(test_record)] = digest(test_record)
    study.mkdir(parents=True)
    save(study / "manifest.json", manifest)
    for name in sources:
        destination = study / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    save(study / "freeze.json", {"schema": "overlap_anchor_freeze_v1", "inputs": inputs, "sources": sources,
        "manifest_sha256": digest(study / "manifest.json"), "test_record": relative(test_record),
        "numpy_version": np.__version__, "python": sys.version,
        "annotation_library_versions": {name: importlib.metadata.version(name) for name in ("scipy", "mir_eval")},
        "prepare_internal_seconds_before_freeze_write": time.perf_counter() - started,
        "target_reference_or_outcome_contents_read": False})
    return manifest, read(study / "freeze.json")


def check(study=DEFAULT):
    study = Path(study).resolve()
    frozen, manifest = read(study / "freeze.json"), read(study / "manifest.json")
    if (frozen["schema"] != "overlap_anchor_freeze_v1" or manifest["schema"] != "overlap_anchor_manifest_v1"
            or digest(study / "manifest.json") != frozen["manifest_sha256"]
            or frozen["target_reference_or_outcome_contents_read"] is not False):
        raise ValueError("Invalid observation freeze")
    verify(frozen["sources"])
    verify(frozen["inputs"])
    for name, expected in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Source snapshot changed")
    records = manifest["records"]
    if (len(records) != 419 or len({r["id"] for r in records}) != 419
            or sum(r["in_primary_natural_scope"] for r in records) != 418
            or {r["id"] for r in records if not r["in_primary_natural_scope"]} != {CONTROL}):
        raise ValueError("Fixed observation inventory differs")
    for row in records:
        keys = ["target", "reference", "old_observables", "old_isolated_actions"]
        keys += ["observation_npz", "observation_json"] if row["in_primary_natural_scope"] else ["evidence"]
        for key in keys:
            if frozen["inputs"].get(row[key]) != row[key + "_sha256"]:
                raise ValueError("Record input is not bound to this freeze")
    return manifest, frozen


def load_prediction_inputs(record):
    if record["in_primary_natural_scope"]:
        with np.load(ROOT / record["observation_npz"], allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in ("times", "E", "P", "a", "b", "alternate_E", "alternate_available")}
        geometry_rows = read(ROOT / record["observation_json"])
    else:
        with np.load(ROOT / record["evidence"], allow_pickle=False) as archive:
            times, e, p, a = (archive[k] for k in ("times", "neural", "projection", "path_joint_model"))
        arrays = {"times": times, "E": e, "P": p, "a": a, "b": np.argmax(p, axis=1),
                  "alternate_E": np.zeros_like(e), "alternate_available": np.zeros(len(times), bool)}
        geometry_rows = [{"id": record["id"], "event_index": j, "time": float(timestamp),
                          "a": int(a[j]), "b": int(arrays["b"][j]), "z": None,
                          "geometry_group": "no_alternate", "core": False,
                          "alternate_missing_reason": record["alternate_missing_reason"]}
                         for j, timestamp in enumerate(times)]
    return arrays, geometry_rows, read(ROOT / record["old_observables"])


def observe(study=DEFAULT):
    started = time.perf_counter()
    study = Path(study).resolve()
    manifest, frozen = check(study)
    pre_validation = time.perf_counter() - started
    folder = study / "observations"
    folder.mkdir()
    records, current, costs = [], None, []
    try:
        for record in manifest["records"]:
            current = record["id"]
            tick = time.perf_counter()
            arrays, geometry, old = load_prediction_inputs(record)
            load_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            value = observe_record(record, arrays, geometry, old)
            observation_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            save(folder / (current + ".json"), value)
            records.append({"id": current, **value["counts"]})
            costs.append({"id": current, "load_seconds": load_seconds,
                          "observation_and_consistency_seconds": observation_seconds,
                          "write_seconds": time.perf_counter() - tick})
        tick = time.perf_counter()
        verify(frozen["inputs"])
        verify(frozen["sources"])
        post_validation = time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts = {relative(p): digest(p) for p in sorted(folder.glob("*.json"))}
        output_hash_seconds = time.perf_counter() - tick
        save(study / "observations_complete.json", {"schema": "overlap_anchor_observations_complete_v1",
            "status": "complete", "records": records,
            "totals": {key: sum(row[key] for row in records) for key in ("events", "runs", "abas", "eligible_abas")},
            "artifacts": artifacts, "freeze_sha256": digest(study / "freeze.json"),
            "manifest_sha256": frozen["manifest_sha256"], "target_reference_or_outcome_contents_read": False,
            "new_prediction_paths": False, "costs": costs, "pre_validation_seconds_nested": pre_validation,
            "post_validation_seconds_nested": post_validation,
            "output_hash_seconds_nested": output_hash_seconds,
            "observation_output_bytes": sum(p.stat().st_size for p in folder.glob("*.json")),
            "internal_seconds_before_marker_write": time.perf_counter() - started,
            "cost_scope": "Cached observation only. All per-record and validation phases are nested in the internal wall; GNU time additionally covers startup and final publication."})
    except Exception as error:
        save(study / "observation_failure.json", {"status": "failed", "current_id": current,
             "completed_records": [r["id"] for r in records], "exception": type(error).__name__,
             "message": str(error), "target_reference_or_outcome_contents_read": False,
             "internal_seconds_before_failure_write": time.perf_counter() - started})
        raise


def validate_saved_observation(value, record):
    for key in ("id", "dataset", "population", "source_group", "in_primary_natural_scope", "duration"):
        _expect(value[key], record[key], f"saved {key}")
    events, runs, abas = (value[k] for k in ("events", "runs", "abas"))
    if len(events) != record["event_count"] or [r["event_index"] for r in events] != list(range(len(events))):
        raise ValueError("Saved unique event coverage differs")
    if [r["run_index"] for r in runs] != list(range(len(runs))):
        raise ValueError("Saved unique run indices differ")
    centers = [k for k in range(1, len(runs) - 1) if runs[k - 1]["state"] == runs[k + 1]["state"]]
    if [r["center_run_index"] for r in abas] != centers:
        raise ValueError("Saved ABA identities differ from all original ABA centers")
    for row, k in zip(abas, centers):
        for key, expected in (("run_index", k), ("left_run", k - 1), ("middle_run", k), ("right_run", k + 1)):
            _expect(row[key], expected, "saved ABA membership")
    cursor = 0
    for run in runs:
        if run["lo"] != cursor or not cursor < run["hi"] <= len(events):
            raise ValueError("Run membership does not partition original events")
        k = run["run_index"]
        if k and runs[k - 1]["state"] == run["state"]:
            raise ValueError("Adjacent equal labels were not merged")
        _expect(run["anchor_for"], [c for c in centers if abs(c - k) == 1], "saved anchor memberships")
        _expect(run["middle_for"], [k] if k in centers else [], "saved middle memberships")
        for event in events[run["lo"]:run["hi"]]:
            if event["run_index"] != run["run_index"] or event["a"] != run["state"]:
                raise ValueError("Event and run identities disagree")
            for key in ("id", "dataset", "source_group"):
                _expect(event[key], record[key], "saved event provenance")
            _expect(event["is_anchor"], bool(run["anchor_for"]), "saved event anchor role")
            _expect(event["is_middle"], bool(run["middle_for"]), "saved event middle role")
            if event["alt_status"] not in ALT_STATUS:
                raise ValueError("Saved alternate status differs")
        cursor = run["hi"]
    if cursor != len(events):
        raise ValueError("Run membership omits events")
    expected = {"events": len(events), "runs": len(runs), "abas": len(abas),
                "eligible_abas": sum(r["eligible"] for r in abas)}
    extra = {"unique_anchor_events": sum(r["is_anchor"] for r in events),
             "unique_middle_events": sum(r["is_middle"] for r in events),
             "alternate_available": sum(r["alternate_available"] for r in events),
             "alt_status": {key: sum(r["alt_status"] == key for r in events) for key in ALT_STATUS}}
    for key, actual in extra.items():
        _expect(value["counts"][key], actual, f"saved count {key}")
    for key, actual in expected.items():
        _expect(value["counts"][key], actual, f"saved count {key}")
    return expected


def completed_observations(study=DEFAULT):
    study = Path(study).resolve()
    manifest, frozen = check(study)
    marker = read(study / "observations_complete.json")
    if ((study / "observation_failure.json").exists() or marker["status"] != "complete"
            or marker["freeze_sha256"] != digest(study / "freeze.json")
            or marker["manifest_sha256"] != frozen["manifest_sha256"]
            or marker["target_reference_or_outcome_contents_read"] is not False or marker["new_prediction_paths"]):
        raise ValueError("Complete target-free observations are required")
    expected_files = {relative(study / "observations" / (r["id"] + ".json")) for r in manifest["records"]}
    actual_files = {relative(p) for p in (study / "observations").rglob("*") if p.is_file()}
    if set(marker["artifacts"]) != expected_files or actual_files != expected_files:
        raise ValueError("Observation artifact inventory differs")
    verify(marker["artifacts"])
    ids = [r["id"] for r in marker["records"]]
    if ids != [r["id"] for r in manifest["records"]] or len(ids) != len(set(ids)):
        raise ValueError("Observation completion index differs")
    totals = Counter()
    for record, saved in zip(manifest["records"], marker["records"]):
        value = read(study / "observations" / (record["id"] + ".json"))
        counts = validate_saved_observation(value, record)
        for key, number in counts.items():
            _expect(saved[key], number, f"completion count {key}")
        totals.update(counts)
    _expect(dict(totals), marker["totals"], "completion totals")
    return manifest, marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "observe", "complete"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--test-record", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.study, test_record=args.test_record)
    else:
        {"check": check, "observe": observe, "complete": completed_observations}[args.stage](args.study)


if __name__ == "__main__":
    main()
