"""Recovery harness with tolerant reconstruction checks and unchanged actions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/whole_change/third_state_exposed_r2"
FAILED = ROOT / "results/whole_change/third_state_exposed"
RECOVERY = HERE / "third_state_recovery.md"
RECONSTRUCTION_ATOL = 1e-12
PROTOCOL = HERE / "third_state_protocol.md"
IDMT = ROOT / "results/whole_change/anchored_idmt"
EXPOSED = ROOT / "results/whole_change/anchored_exposed"
NEW_METHODS = ("full_state_relabel", "third_state_veto")
BASELINES = ("joint_model", "projection_viterbi8", "relative", "anchored_excursion")
METHODS = BASELINES + NEW_METHODS
REAL_STRATA = ("original_development", "original_confirmation_exposed",
               "onset_confirmation_exposed", "confirmation")
METRIC_CHECK_KEYS = ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches",
                     "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from chordrec.complement_decode import path_intervals
from chordrec.complement_analysis import primary_criterion
from chordrec.run import read_intervals, save_csv, save_intervals
from chordrec.strum_metrics import _chord_reference, _events, evaluate_intervals


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_hashes(hashes):
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Input changed: {name}")


def verify_inherited():
    """Validate both earlier freezes and the completed IDMT artifact records."""
    import anchored_exposed
    import anchored_study
    exposed = anchored_exposed.check()
    manifest, _ = anchored_study.check(IDMT)
    evaluation = IDMT / "evaluation"
    run = json.loads((evaluation / "run.json").read_text())
    if (run["execution_freeze_sha256"] != digest(IDMT / "execution_freeze.json")
            or run["manifest_sha256"] != digest(IDMT / "manifest.json")
            or run["artifact_manifest_sha256"] != digest(evaluation / "artifacts.json")):
        raise ValueError("Completed IDMT run differs from its freeze")
    verify_hashes(json.loads((evaluation / "artifacts.json").read_text()))
    verify_hashes(json.loads((evaluation / "inputs.json").read_text()))
    failed = json.loads((FAILED / "execution_freeze.json").read_text())
    verify_hashes(failed["sources"])
    verify_hashes(failed["inputs"])
    failure = json.loads((FAILED / "execution_failure.json").read_text())
    if (digest(FAILED / "manifest.json") != failed["manifest_sha256"]
            or digest(FAILED / "execution_freeze.json") != failure["freeze_sha256"]
            or digest(FAILED / "execution_failure.log") != failure["failure_log_sha256"]
            or failure["reference_scoring_started"]
            or (FAILED / "evaluation/prediction_pass_complete.json").exists()
            or (FAILED / "evaluation/run.json").exists()):
        raise ValueError("Recorded failed attempt changed")
    return exposed, manifest


def validate_records(records):
    counts = Counter(row["population"] for row in records)
    expected = dict(zip(REAL_STRATA, (16, 16, 24, 24)))
    expected.update(constructed_exposed=704, idmt_128_exposed=128)
    if counts != Counter(expected):
        raise ValueError("Expected all 912 exposed records in their original populations")
    if len({r["id"] for r in records}) != 912:
        raise ValueError("Repeated record ID")
    real, controls, idmt = defaultdict(list), Counter(), defaultdict(list)
    for row in records:
        if row["population"] in REAL_STRATA:
            real[row["source_group"]].append(row["channel"])
        elif row["population"] == "constructed_exposed":
            controls[row["source_group"]] += 1
        else:
            if row["id"] != f"idmt_{row['tempo']}_{row['piece_id']}":
                raise ValueError("IDMT ID differs from its piece and tempo")
            idmt[row["piece_id"]].append(row["tempo"])
    if len(real) != 40 or any(sorted(v) != ["line", "phone"] for v in real.values()):
        raise ValueError("Expected 40 intact channel pairs")
    if len(controls) != 44 or set(controls.values()) != {16}:
        raise ValueError("Expected all 16 constructions within each of 44 source pairs")
    if len(idmt) != 64 or any(sorted(v) != ["fast", "slow"] for v in idmt.values()):
        raise ValueError("Expected 64 intact IDMT tempo pairs")


def build_manifest(exposed, idmt):
    rows, metric_documents = [], {relative(EXPOSED / "per_recording.json")}
    for original in exposed["records"]:
        folder = ROOT / original["folder"]
        previous = EXPOSED / original["population"] / original["id"]
        metric_documents.add(relative(folder.parent.parent / ("per_clip.json"
                             if original["population"] == "constructed_exposed" else "per_recording.json")))
        rows.append({"id": original["id"], "population": original["population"],
            "source_group": original["recording"], "channel": original["channel"],
            "piece_id": "", "tempo": "", "genre": "", "duration": original["duration"],
            "arrays": relative(folder / "evidence.npz"), "reference": relative(folder / "reference.csv"),
            "previous_evidence": relative(previous / "evidence.json"),
            "baselines": {"joint_model": relative(folder / "joint_model.csv"),
                "projection_viterbi8": relative(folder / "projection_viterbi.csv"),
                "relative": relative(folder / "relative.csv"),
                "anchored_excursion": relative(previous / "anchored_excursion.csv")}})
    metric_documents.add(relative(IDMT / "evaluation/per_record.json"))
    for original in idmt["records"]:
        folder = IDMT / "evaluation/predictions" / original["id"]
        rows.append({"id": original["id"], "population": "idmt_128_exposed",
            "source_group": original["piece_id"], "channel": "acoustic_mic",
            "piece_id": original["piece_id"], "tempo": original["tempo"], "genre": original["genre"],
            "duration": original["duration_seconds"], "arrays": relative(folder / "evidence.npz"),
            "reference": relative(folder / "reference.csv"),
            "previous_evidence": relative(folder / "observables_before_reference.json"),
            "baselines": {method: relative(folder / f"{method}.csv") for method in BASELINES}})
    for index, row in enumerate(rows):
        row["processing_index"] = index
    validate_records(rows)
    return {"scope": "All exposed materials; one research method and one fixed explanatory control",
        "records": rows, "metric_documents": sorted(metric_documents), "methods": METHODS,
        "research_method": "full_state_relabel", "explanatory_control": "third_state_veto",
        "tolerance_seconds": 0.1, "stable_margin_seconds": 0.1, "correct_duration_tolerance": 1e-9,
        "prediction_inputs": "Saved times, neural scores, projection scores and duration only",
        "independence": "40 real performances with paired channels; 44 construction source pairs; 64 IDMT pieces with paired tempi. Pools remain separate."}


def freeze(output=OUTPUT):
    exposed, idmt = verify_inherited()
    if output.exists():
        raise FileExistsError("Use a new directory for a pre-execution freeze")
    manifest = build_manifest(exposed, idmt)
    files = [Path(__file__), PROTOCOL, HERE / "anchored_exposed.py", HERE / "anchored_study.py",
        HERE / "controlled_execute.py", HERE / "controlled_design.py", HERE / "episode_diagnostic.py",
        ROOT / "tests/test_third_state_exposed.py", ROOT / "tests/test_whole_relabel.py",
        HERE / "third_state_exposed.py", HERE / "third_state_layout_diagnostic.py", RECOVERY,
        ROOT / "tests/test_third_state_exposed_r2.py"]
    files += sorted((ROOT / "chordrec").glob("*.py"))
    if not (ROOT / "chordrec/whole_relabel.py").is_file():
        raise FileNotFoundError("Review and integrate whole_relabel.py before freezing")
    sources = {relative(path): digest(path) for path in files}
    paths = {HERE / "anchored_exposed_freeze.json", IDMT / "execution_freeze.json", IDMT / "manifest.json",
             IDMT / "evaluation/run.json", IDMT / "evaluation/artifacts.json", IDMT / "evaluation/inputs.json",
             EXPOSED / "run.json", ROOT / "results/whole_change/controlled/execution_freeze.json",
             ROOT / "results/complementary_evidence/freeze.json", FAILED / "execution_freeze.json",
             FAILED / "manifest.json", FAILED / "execution_failure.json", FAILED / "execution_failure.log",
             ROOT / "results/whole_change/third_state_layout_diagnostic.json"}
    paths.update(ROOT / name for name in manifest["metric_documents"])
    for row in manifest["records"]:
        paths.update(ROOT / row[key] for key in ("arrays", "reference", "previous_evidence"))
        paths.update(ROOT / name for name in row["baselines"].values())
    hashes = {relative(path): digest(path) for path in sorted(paths)}
    save(output / "manifest.json", manifest)
    save(output / "execution_freeze.json", {"sources": sources, "inputs": hashes,
        "manifest_sha256": digest(output / "manifest.json"), "protocol_sha256": digest(PROTOCOL),
        "python": sys.version, "platform": platform.platform(), "records": 912,
        "recovery_of_freeze_sha256": digest(FAILED / "execution_freeze.json"),
        "reconstruction_validation": {"atol": RECONSTRUCTION_ATOL, "rtol": 0,
            "fields": ["runs.projection_mean", "aba_rows.left_margin", "aba_rows.middle_margin", "aba_rows.right_margin"],
            "scope": "Verification only. Input loading, prediction, method epsilon and scoring are unchanged; all other inherited fields remain exact."}})
    for path in files:
        target = output / "source_snapshot" / relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    check(output)
    print(f"Frozen 912 records and {len(hashes)} saved input files", flush=True)


def check(output=OUTPUT):
    verify_inherited()
    frozen = json.loads((output / "execution_freeze.json").read_text())
    if digest(output / "manifest.json") != frozen["manifest_sha256"]:
        raise ValueError("Third-state manifest changed")
    verify_hashes(frozen["sources"])
    verify_hashes(frozen["inputs"])
    manifest = json.loads((output / "manifest.json").read_text())
    validate_records(manifest["records"])
    return manifest


def predict_methods(times, neural, projection, duration):
    """Apply both fixed actions to acoustic arrays, without reference inputs."""
    from chordrec.whole_relabel import full_state_excursion_path
    predictions, paths, evidence, costs = {}, {}, {}, {}
    for method, action in zip(NEW_METHODS, ("relabel", "veto_only")):
        started = time.perf_counter()
        paths[method], evidence[method] = full_state_excursion_path(times, neural, projection, duration, action=action)
        if evidence[method]["schema"] != "whole_relabel_v1" or evidence[method]["action"] != action:
            raise AssertionError("Decoder evidence identifies a different action or schema")
        predictions[method] = path_intervals(times, paths[method], duration)
        costs[method] = time.perf_counter() - started
    return predictions, paths, evidence, costs


def check_observables(evidence, previous):
    """Qualification must remain identical to the earlier saved acoustic evidence."""
    for key in ("chord_labels", "duration", "event_times", "original_path", "epsilon"):
        if evidence[key] != previous[key]:
            raise AssertionError(f"Inherited observable changed: {key}")
    if len(evidence["runs"]) != len(previous["runs"]):
        raise AssertionError("Inherited run coverage changed")
    for now, old in zip(evidence["runs"], previous["runs"]):
        if now.keys() != old.keys():
            raise AssertionError("Inherited run fields changed")
        for key, value in old.items():
            if key == "projection_mean":
                first, second = np.asarray(now[key]), np.asarray(value)
                if first.shape != second.shape or not np.allclose(first, second, atol=RECONSTRUCTION_ATOL, rtol=0):
                    raise AssertionError("Inherited observable changed: runs.projection_mean")
            elif now[key] != value:
                raise AssertionError(f"Inherited observable changed: runs.{key}")
    if evidence["eligible_run_indices"] != previous["selected_run_indices"]:
        raise AssertionError("Eligibility differs from the previous fixed rule")
    if len(evidence["aba_rows"]) != len(previous["aba_rows"]):
        raise AssertionError("Original ABA coverage changed")
    for now, old in zip(evidence["aba_rows"], previous["aba_rows"]):
        for key, value in old.items():
            if key in ("left_margin", "middle_margin", "right_margin"):
                if not np.isclose(now[key], value, atol=RECONSTRUCTION_ATOL, rtol=0):
                    raise AssertionError(f"Original ABA observable changed: {key}")
            elif now["eligible" if key == "selected" else key] != value:
                raise AssertionError(f"Original ABA observable changed: {key}")


def structural_checks(times, original_path, paths, evidence, duration):
    original_path = np.asarray(original_path)
    old = path_intervals(times, original_path, duration)
    old_edges = {edge[0]: edge for edge in _events(old)}
    checks = {}
    for method in NEW_METHODS:
        data = evidence[method]
        if not np.array_equal(data["original_path"], original_path):
            raise AssertionError("Saved original neural path changed")
        runs = data["runs"]
        expected = original_path.copy()
        eligible, deleted, relabelled, vetoed = [], [], [], []
        for row in data["aba_rows"]:
            if not row["eligible"]:
                continue
            index = row["run_index"]
            eligible.append(index)
            middle = runs[index]
            state = int(np.argmax(middle["projection_mean"]))
            if state == row["b_state"]:
                raise AssertionError("Eligible middle cannot have top class B")
            if state == row["a_state"]:
                deleted.append(index)
            elif method == "full_state_relabel":
                relabelled.append(index)
            else:
                vetoed.append(index)
            replacement = row["b_state"] if method == "third_state_veto" and state != row["a_state"] else state
            expected[middle["event_start"]:middle["event_end_exclusive"]] = replacement
            for anchor in (runs[index - 1], runs[index + 1]):
                lo, hi = anchor["event_start"], anchor["event_end_exclusive"]
                if not np.array_equal(paths[method][lo:hi], original_path[lo:hi]):
                    raise AssertionError("An original anchor changed")
        for name, actual in (("eligible", eligible), ("deleted", deleted), ("relabelled", relabelled), ("vetoed", vetoed)):
            if data[f"{name}_run_indices"] != actual:
                raise AssertionError(f"Incorrect {name} action list")
        if not np.array_equal(paths[method], expected):
            raise AssertionError("Path differs from the prescribed original-run actions")
        edges = {edge[0]: edge for edge in _events(path_intervals(times, paths[method], duration))}
        removed = old_edges.keys() - edges.keys()
        if not edges.keys() <= old_edges.keys() or len(removed) != 2 * len(deleted):
            raise AssertionError("Boundary-time subset or exact deletion count failed")
        changed = [{"time": t, "before": list(old_edges[t][1:]), "after": list(edges[t][1:])}
                   for t in sorted(edges) if old_edges[t] != edges[t]]
        if len(changed) != 2 * len(relabelled):
            raise AssertionError("Only third-state relabelling may change retained edge labels")
        checks[method] = {"time_subset": True, "anchors_unchanged": True,
            "eligible_count": len(eligible), "deleted_count": len(deleted),
            "relabelled_count": len(relabelled), "vetoed_count": len(vetoed),
            "removed_times": sorted(removed), "relabelled_transitions": changed,
            "retained_times": sorted(edges)}
    if checks[NEW_METHODS[0]]["retained_times"] != checks[NEW_METHODS[1]]["retained_times"]:
        raise AssertionError("Research method and control have different boundary times")
    return checks


def match_trace(original, edited, prefix):
    """Trace labelled or timing-only reference identities within one file."""
    if prefix not in ("change", "boundary"):
        raise ValueError("Unknown matching definition")
    def identity(pair):
        return (pair["reference_time"], pair["before"], pair["after"]) if prefix == "change" else (pair["reference_time"],)
    old = {identity(p): p for p in original[f"{prefix}_pairs"]}
    new = {identity(p): p for p in edited[f"{prefix}_pairs"]}
    retained = old.keys() & new.keys()
    return {"original_count": len(old), "retained_count": len(retained),
        "lost": [old[k] for k in sorted(old.keys() - new.keys())],
        "new": [new[k] for k in sorted(new.keys() - old.keys())],
        "reassigned": [{"original": old[k], "edited": new[k]} for k in sorted(retained)
                       if old[k]["prediction_time"] != new[k]["prediction_time"]],
        "previous_matches": [{**old[k], "reference_still_matched": k in new,
            "new_prediction_time": new[k]["prediction_time"] if k in new else None} for k in sorted(old)]}


def compare_metrics(original, edited):
    labelled, timing = match_trace(original, edited, "change"), match_trace(original, edited, "boundary")
    return {"correct_seconds_delta": edited["correct_seconds"] - original["correct_seconds"],
        "stable_switches_delta": edited["stable_switches"] - original["stable_switches"],
        "labelled_matches_delta": edited["change_matches"] - original["change_matches"],
        "timing_matches_delta": edited["boundary_matches"] - original["boundary_matches"],
        "labelled_trace": labelled, "timing_trace": timing,
        "duration_preserved": edited["correct_seconds"] >= original["correct_seconds"] - 1e-9,
        "labelled_identities_preserved": not labelled["lost"], "timing_identities_preserved": not timing["lost"]}


def isolated_actions(times, original_path, evidence, reference, duration, original_metrics):
    """Score every eligible original centre under both predeclared actions."""
    supported = _chord_reference(reference, duration)
    result = []
    for row in evidence["full_state_relabel"]["aba_rows"]:
        if not row["eligible"]:
            continue
        run = evidence["full_state_relabel"]["runs"][row["run_index"]]
        state = int(np.argmax(run["projection_mean"]))
        overlap = [{"start": max(a, run["start"]), "end": min(b, run["end"]), "label": label}
                   for a, b, label in supported if min(b, run["end"]) > max(a, run["start"])]
        for method in NEW_METHODS:
            replacement = row["b_state"] if method == "third_state_veto" and state != row["a_state"] else state
            path = np.asarray(original_path).copy()
            path[run["event_start"]:run["event_end_exclusive"]] = replacement
            metric = evaluate_intervals(reference, path_intervals(times, path, duration), duration,
                                        tolerance=0.1, stable_margin=0.1)
            result.append({"method": method, "run_index": row["run_index"], "a": row["a"], "b": row["b"],
                "c": run["projection_top1_label"], "c_is_third": state != row["a_state"],
                "start": run["start"], "end": run["end"], "operation": "delete" if state == row["a_state"] else
                    "relabel" if method == "full_state_relabel" else "veto",
                "reference_overlap": overlap, "scoreable_overlap_seconds": sum(r["end"] - r["start"] for r in overlap),
                "metrics": metric, **compare_metrics(original_metrics, metric)})
    return result


def load_legacy_metrics(manifest):
    result = {}
    for name in manifest["metric_documents"]:
        for row in json.loads((ROOT / name).read_text()):
            if "original" in row and "edited" in row:
                entries = [("joint_model", row["original"]), ("anchored_excursion", row["edited"])]
            else:
                method = "projection_viterbi8" if row["method"] == "projection_viterbi" else row["method"]
                entries = [(method, row)] if method in BASELINES else []
            for method, metric in entries:
                key = row["id"], method
                if key in result:
                    assert_metric_equal(result[key], metric, str(key))
                result[key] = metric
    return result


def assert_metric_equal(observed, expected, identifier):
    for key in METRIC_CHECK_KEYS:
        if abs(observed[key] - expected[key]) > 1e-7:
            raise AssertionError(f"Legacy metric changed: {identifier}/{key}")
    for key in ("change_pairs", "boundary_pairs"):
        if observed[key] != expected[key]:
            raise AssertionError(f"Legacy match identities changed: {identifier}/{key}")


def aggregate_results(rows, records):
    validate_records(records)
    expected = {(r["id"], method) for r in records for method in METHODS}
    if len(rows) != len(expected) or {(r["id"], r["method"]) for r in rows} != expected:
        raise ValueError("Incomplete or repeated method rows")
    groups = defaultdict(list)
    for row in rows:
        keys = [("population", row["population"])]
        if row["population"] in REAL_STRATA:
            keys.append(("population", "all_40_real_exposed"))
        if row["population"] == "idmt_128_exposed":
            keys += [("idmt_piece", row["piece_id"]), ("idmt_tempo", row["tempo"])]
        if row["population"] == "constructed_exposed":
            keys.append(("construction_pair", row["source_group"]))
        for scope, group in keys:
            groups[scope, group, row["method"]].append(row)
    summary = []
    for (scope, group, method), members in sorted(groups.items()):
        totals = {key: sum(r[key] for r in members) for key in METRIC_CHECK_KEYS}
        baseline = {key: sum(r["original"][key] for r in members) for key in METRIC_CHECK_KEYS}
        labelled_lost = sum(len(r["labelled_trace"]["lost"]) for r in members)
        timing_lost = sum(len(r["timing_trace"]["lost"]) for r in members)
        every_file = all(r["duration_preserved"] and r["labelled_identities_preserved"]
                         and r["timing_identities_preserved"] for r in members)
        criterion = primary_criterion(baseline, totals)
        scoreable = totals["scoreable_seconds"]
        if not scoreable:
            criterion = {k: None if isinstance(v, bool) else v for k, v in criterion.items()}
        strong = (criterion["passes_joint_criterion"] and not labelled_lost and not timing_lost) if scoreable else None
        if group == "constructed_exposed" and strong is not None:
            strong = strong and every_file
        summary.append({"scope": scope, "group": group, "method": method, "files": len(members),
            "source_groups": len({r["source_group"] for r in members}),
            "zero_support_files": sum(r["scoreable_seconds"] == 0 for r in members), **totals,
            "duration_accuracy": totals["correct_seconds"] / scoreable if scoreable else None,
            "correct_seconds_delta": totals["correct_seconds"] - baseline["correct_seconds"],
            "stable_switches_delta": totals["stable_switches"] - baseline["stable_switches"],
            "labelled_matches_delta": totals["change_matches"] - baseline["change_matches"],
            "timing_matches_delta": totals["boundary_matches"] - baseline["boundary_matches"],
            "lost_labelled_identities": labelled_lost, "lost_timing_identities": timing_lost,
            "new_labelled_identities": sum(len(r["labelled_trace"]["new"]) for r in members),
            "new_timing_identities": sum(len(r["timing_trace"]["new"]) for r in members),
            "every_file_preservation": every_file, **criterion,
            "strong_joint_criterion": strong,
            "controls_per_clip_preservation": every_file if group == "constructed_exposed" else None})
    return summary


def run(output=OUTPUT):
    started = time.perf_counter()
    from threadpoolctl import threadpool_limits
    manifest = check(output)
    destination = output / "evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    costs, structures = [], []
    # Provenance checks may parse old metadata containing labels. Every new
    # prediction still precedes reference scoring; predictors receive arrays only.
    with threadpool_limits(limits=1):
        for record in manifest["records"]:
            tick = time.perf_counter()
            with np.load(ROOT / record["arrays"], allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in ("times", "neural", "projection", "path_joint_model")}
            previous = json.loads((ROOT / record["previous_evidence"]).read_text())
            baselines = {method: read_intervals(ROOT / name) for method, name in record["baselines"].items()}
            if path_intervals(arrays["times"], arrays["path_joint_model"], record["duration"]) != baselines["joint_model"]:
                raise AssertionError("Saved original intervals differ from the saved path")
            read_seconds = time.perf_counter() - tick
            predictions, paths, evidence, decoder_costs = predict_methods(
                arrays["times"], arrays["neural"], arrays["projection"], record["duration"])
            validation = time.perf_counter()
            for data in evidence.values():
                check_observables(data, previous)
            structure = structural_checks(arrays["times"], arrays["path_joint_model"], paths, evidence, record["duration"])
            validation_seconds = time.perf_counter() - validation
            write_start = time.perf_counter()
            folder = destination / "predictions" / record["id"]
            save(folder / "observables_before_reference.json", evidence)
            save(folder / "structural_checks.json", structure)
            np.savez_compressed(folder / "paths.npz", times=arrays["times"], path_joint_model=arrays["path_joint_model"],
                                **{f"path_{method}": path for method, path in paths.items()})
            for method, prediction in {**baselines, **predictions}.items():
                save_intervals(folder / f"{method}.csv", prediction)
            costs.append({"id": record["id"], "processing_index": record["processing_index"],
                "cache_read_seconds": read_seconds, "decoder_seconds": decoder_costs,
                "structural_validation_seconds": validation_seconds,
                "prediction_write_seconds": time.perf_counter() - write_start,
                "prediction_pass_wall_seconds": time.perf_counter() - tick})
            structures.append({"id": record["id"], **structure})
    prediction_pass_end = time.perf_counter()
    save(destination / "prediction_pass_complete.json", {"records": len(costs),
        "methods": NEW_METHODS, "elapsed_seconds_including_prevalidation": prediction_pass_end - started,
        "scope": "All candidate outputs and structural checks are complete; no reference scoring has started."})
    # Pass two first uses references and legacy metric values for scoring.
    legacy = load_legacy_metrics(manifest)
    rows, episodes, comparisons = [], [], []
    for record, cost in zip(manifest["records"], costs):
        score_start = time.perf_counter()
        folder = destination / "predictions" / record["id"]
        reference = read_intervals(ROOT / record["reference"])
        predictions = {method: read_intervals(folder / f"{method}.csv") for method in METHODS}
        evidence = json.loads((folder / "observables_before_reference.json").read_text())
        with np.load(folder / "paths.npz", allow_pickle=False) as saved:
            times, original_path = saved["times"].copy(), saved["path_joint_model"].copy()
        metrics = {method: evaluate_intervals(reference, pred, record["duration"], tolerance=0.1, stable_margin=0.1)
                   for method, pred in predictions.items()}
        for method in BASELINES:
            assert_metric_equal(metrics[method], legacy[record["id"], method], f"{record['id']}/{method}")
        a, b = (metrics[method] for method in NEW_METHODS)
        for key in ("stable_switches", "stable_switch_times", "boundary_pairs", "boundary_predicted_count"):
            if a[key] != b[key]:
                raise AssertionError(f"Fixed actions differ in a timing-only outcome: {key}")
        identity = {key: record[key] for key in ("id", "population", "source_group", "channel", "piece_id", "tempo", "genre")}
        original = metrics["joint_model"]
        for method, metric in metrics.items():
            rows.append({**identity, "method": method, **metric, "original": original,
                         **compare_metrics(original, metric)})
        local = isolated_actions(times, original_path, evidence, reference, record["duration"], original)
        for method in NEW_METHODS:
            if abs(sum(row["correct_seconds_delta"] for row in local if row["method"] == method)
                   - (metrics[method]["correct_seconds"] - original["correct_seconds"])) > 1e-8:
                raise AssertionError("Disjoint action duration effects are not additive")
            if (metrics[method]["stable_switches"] > original["stable_switches"]
                    or metrics[method]["boundary_matches"] > original["boundary_matches"]):
                raise AssertionError("Subset output increased a timing-only count")
        episodes.extend({**identity, **row} for row in local)
        comparisons.append({**identity, **compare_metrics(metrics["third_state_veto"], metrics["full_state_relabel"])})
        cost["scoring_seconds"] = time.perf_counter() - score_start
        write_start = time.perf_counter()
        save_intervals(folder / "reference.csv", reference)
        save(folder / "isolated_actions.json", local)
        save(folder / "metrics.json", metrics)
        cost["scoring_output_write_seconds"] = time.perf_counter() - write_start
    summary = aggregate_results(rows, manifest["records"])
    documents = {"per_record": rows, "isolated_actions": episodes, "structural_checks": structures,
                 "identity_action_contrast": comparisons, "summary": summary, "costs": costs}
    for name, document in documents.items():
        save(destination / f"{name}.json", document)
        if document:
            save_csv(destination / f"{name}.csv", [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in document])
    check(output)
    artifacts = {relative(path): digest(path) for path in sorted(destination.rglob("*")) if path.is_file()}
    save(destination / "artifacts.json", artifacts)
    save(destination / "run.json", {"records": len(costs), "method_rows": len(rows), "isolated_action_rows": len(episodes),
        "execution_freeze_sha256": digest(output / "execution_freeze.json"),
        "manifest_sha256": digest(output / "manifest.json"), "artifact_manifest_sha256": digest(destination / "artifacts.json"),
        "decoder_seconds": {method: sum(c["decoder_seconds"][method] for c in costs) for method in NEW_METHODS},
        "prediction_pass_seconds_including_prevalidation": prediction_pass_end - started,
        "command_internal_wall_before_run_write_seconds": time.perf_counter() - started,
        "cost_scope": "Cached-evidence experiment: no neural inference or acoustic extraction. Each decoder timer includes its inherited run construction, fixed action and interval output. Command internal wall includes validation, cache I/O, prediction and scoring passes, and output hashing/writing before run.json; it excludes process startup, top-level imports and this final run write. Component timers are nested; these are not full audio-to-output method runtimes.",
        "interpretation": "The research method and explanatory control are fixed; no selection or automatic confirmation eligibility is inferred from these descriptive endpoints.",
        "python": sys.version, "platform": platform.platform()})
    print(f"Completed both fixed actions on all {len(costs)} exposed records", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"freeze": freeze, "check": check, "run": run}[args.stage](args.output)


if __name__ == "__main__":
    main()
