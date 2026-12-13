"""Inventory isolated original ABA deletion targets; never train or combine edits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE_PATH = HERE / "cell_identity_fit_audit.py"
spec = importlib.util.spec_from_file_location("whole_action_shared_metrics", CORE_PATH)
core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
from chordrec.strum_metrics import _chord_reference

DEFAULT = ROOT / "results/whole_change/whole_action_targets_r2"
PARENT = ROOT / "results/whole_change/whole_action_targets"
PARENT_FREEZE_SHA = "9c129e73fff4a234f245dcfefdb5643c7a706aab344884552aeb4a54c450fd47"
ADDENDUM = HERE / "whole_action_targets_r2_protocol.md"
ANCHOR = ROOT / "results/whole_change/overlap_anchor"
LEGACY = ROOT / "results/whole_change/anchored_independent_audit_v2"
PROTOCOL = HERE / "whole_action_targets_protocol.md"
EPS = 1e-9
require, relative, path_of, digest = core.require, core.relative, core.path_of, core.digest
read = lambda path: __import__("json").loads(Path(path).read_text())


def versions():
    return {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "mir_eval")}


def same_metrics(actual, expected):
    require(set(actual) <= set(expected), "Baseline metric schema")
    for key in actual:
        a, b = actual[key], expected[key]
        if key in ("change_pairs", "boundary_pairs", "stable_switch_times"):
            require(a == b, "Exact baseline identities/times: " + key)
        elif a is None or b is None or isinstance(b, (bool, str, int)):
            require(a == b, "Baseline discrete/null metric: " + key)
        else: core.close(a, b, "Baseline continuous metric: " + key, atol=EPS, rtol=0.)


def identity(pair, kind):
    return (pair["reference_time"], pair["before"], pair["after"]) if kind == "labelled" else (pair["reference_time"],)


def compact_trace(before, after, kind):
    prefix = "change" if kind == "labelled" else "boundary"
    trace = core.reference_identity_trace(before, after, prefix)
    return {key: trace[key] for key in ("original_count", "retained_count", "lost", "new", "reassigned")}


def legacy_trace(saved, baseline, kind):
    """Reference the common baseline once, retaining every removed or reassigned ID."""
    prefix = "change" if kind == "labelled" else "boundary"
    old = {identity(p, kind): p for p in baseline[prefix + "_pairs"]}
    previous = {identity(p, kind): p for p in saved["previous_matches"]}
    require(len(old) == len(baseline[prefix + "_pairs"]) == len(previous) == len(saved["previous_matches"])
            and set(previous) == set(old), "Legacy original match identities")
    lost, retained, reassigned = [], 0, []
    for key in sorted(old):
        original, row = old[key], previous[key]
        require({k: row[k] for k in original} == original, "Legacy baseline matched pair")
        if row["reference_still_matched"]:
            retained += 1
            t = row["new_prediction_time"]
            require(t is not None and row["same_prediction_retained"] == (t == original["prediction_time"]), "Legacy reassigned status")
            if t != original["prediction_time"]:
                edited = {**original, "prediction_time": t}
                # Central metrics additionally store signed/absolute errors.
                for field in edited:
                    if field == "error_seconds": edited[field] = t - edited["reference_time"]
                    elif field == "absolute_error_seconds": edited[field] = abs(t - edited["reference_time"])
                reassigned.append({"original": original, "edited": edited})
        else:
            require(row["new_prediction_time"] is None and row["same_prediction_retained"] is False, "Legacy lost status")
            lost.append(original)
    require(saved["lost_reference_matches"] == lost, "Legacy lost-list consistency")
    new = saved["new_reference_matches"]
    require(len({identity(p, kind) for p in new}) == len(new) and all(identity(p, kind) not in old for p in new), "Legacy newly matched identities")
    return {"original_count": len(old), "retained_count": retained, "lost": lost, "new": new, "reassigned": reassigned}


def classify(delta, stable_delta, labelled, timing):
    lost = bool(labelled["lost"] or timing["lost"])
    preserve = delta >= -EPS and not lost
    strong = preserve and stable_delta < 0
    return {"isolated_strong_criterion": strong, "beneficial_and_preserving": strong,
        "preservation_failure": delta < -EPS or lost,
        "target_class": "isolated_strong" if strong else "preservation_failure" if delta < -EPS or lost else "remaining_neutral",
        "duration_effect": "gain" if delta > EPS else "loss" if delta < -EPS else "numerically_equal",
        "duration_gain_but_identity_lost": delta > EPS and lost,
        "nonloss_duration_and_stable_reduction_but_identity_lost": delta >= -EPS and stable_delta < 0 and lost,
        "duration_preserved": delta >= -EPS, "labelled_identities_preserved": not labelled["lost"],
        "timing_identities_preserved": not timing["lost"]}


def edge_set(times, path):
    return {(float(times[i]), int(path[i-1]), int(path[i])) for i in range(1, len(path)) if path[i] != path[i-1]}


def isolated_path(times, path, row):
    lo, hi = row["event_start"], row["event_end_exclusive"]
    a, b = row["a_state"], row["b_state"]
    require(0 < lo < hi < len(path) and a != b and path[lo-1] == path[hi] == a and np.all(path[lo:hi] == b), "Original full middle run")
    require(float(times[lo]) == row["start"] and float(times[hi]) == row["end"], "Original middle endpoints")
    edited = path.copy(); edited[lo:hi] = a
    before, after = edge_set(times, path), edge_set(times, edited)
    removed = {(float(times[lo]), a, b), (float(times[hi]), b, a)}
    require(after <= before and before - after == removed and len(before) - len(after) == 2
            and edited[0] == path[0] and edited[-1] == path[-1], "Exact two-edge deletion/endpoints")
    return edited, [list(edge) for edge in sorted(removed)]


def action_support(target, projection, row, times, duration):
    lo, hi = row["event_start"], row["event_end_exclusive"]
    a, b = row["a_state"], row["b_state"]
    t, p = target[lo:hi], np.argmax(projection[lo:hi], axis=1)
    seconds = np.diff(np.r_[times, duration])[lo:hi]
    roles = {}
    for name, mask in (("P_equals_A", p == a), ("P_equals_B", p == b), ("P_third", (p != a) & (p != b))):
        selected, winners = t[mask], p[mask]
        p_support = float(selected[np.arange(len(selected)), winners].sum())
        roles[name] = {"events": int(mask.sum()), "cell_seconds": float(seconds[mask].sum()), "reference_support_seconds": float(selected.sum()),
                       "A_seconds": float(selected[:, a].sum()), "B_seconds": float(selected[:, b].sum()),
                       "P_seconds": p_support,
                       "binary_candidate_support_seconds": 0. if name == "P_equals_B" else float(selected[:, b].sum()) + p_support}
    disagree = p != b
    d, winners = t[disagree], p[disagree]
    outside = d.copy()
    if len(d):
        outside[:, b] = 0.; outside[np.arange(len(d)), winners] = 0.
    other = t.copy(); other[:, a] = 0.; other[:, b] = 0.
    return {"middle_cell_seconds": float(seconds.sum()), "middle_reference_support_seconds": float(t.sum()), "middle_A_seconds": float(t[:, a].sum()),
            "middle_B_seconds": float(t[:, b].sum()), "integrated_A_minus_B_seconds": float(t[:, a].sum() - t[:, b].sum()),
            "middle_other_supported_seconds": float(other.sum()), "all_middle_delete_candidate_available": bool(np.all(p == a)),
            "zero_middle_reference_support": float(t.sum()) == 0., "n14_candidate_coverage": roles,
            "n14_disagreement_events": int(disagree.sum()), "n14_disagreement_B_seconds": float(d[:, b].sum()),
            "n14_disagreement_P_seconds": float(d[np.arange(len(d)), winners].sum()),
            "n14_disagreement_outside_pair_reference_seconds": float(outside.sum()),
            "n14_comparison_scope": "Candidate-target coverage only; per-event P selection is not the whole-run B-to-A action."}


def structure(observed, arrays):
    times, path = arrays["times"], arrays["a"]
    require(times.shape == path.shape == (len(observed["events"]),)
            and np.array_equal(path, np.argmax(arrays["E"], axis=1))
            and np.isfinite(times).all() and np.all(np.diff(times) >= 0)
            and np.all(times >= 0) and np.all(times < observed["duration"]), "Native original path/clock")
    cuts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)] if len(path) else np.array([0])
    require(len(observed["runs"]) == len(cuts)-1, "Run inventory")
    for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        run = observed["runs"][i]
        require(run["run_index"] == i and run["lo"] == lo and run["hi"] == hi and run["state"] == path[lo], "Original run ownership")
    centres = [i for i in range(1, len(cuts)-2) if path[cuts[i-1]] == path[cuts[i+1]]]
    require([a["run_index"] for a in observed["abas"]] == centres, "All original ABA centres")
    for row in observed["abas"]:
        i = row["run_index"]
        require(row["event_start"] == cuts[i] and row["event_end_exclusive"] == cuts[i+1]
                and row["a_state"] == path[cuts[i-1]] and row["b_state"] == path[cuts[i]], "Original ABA membership")
    by_center = {row["run_index"]: row for row in observed["abas"]}
    conflicts = [{"case_ids": [observed["id"] + ":" + str(i), observed["id"] + ":" + str(i+1)],
                  "center_run_indices": [i, i+1], "middle_anchor_overlap_run_indices": [i, i+1],
                  "removed_event_indices": [[by_center[j]["event_start"], by_center[j]["event_end_exclusive"]] for j in (i, i+1)]}
                 for i in centres if i+1 in centres]
    return times, path, conflicts


def source_paths():
    return sorted({Path(__file__), CORE_PATH, PROTOCOL, ADDENDUM, HERE / "whole_action_targets.py",
                   ROOT / "tests/test_whole_action_targets.py", ROOT / "tests/test_whole_action_targets_r2.py",
                   *list((ROOT / "chordrec").glob("*.py"))})


def parent_failure_binding(inputs):
    frozen = inputs.json(PARENT / "freeze.json", PARENT_FREEZE_SHA)
    failure = inputs.json(PARENT / "complete_failure.json")
    require(failure["status"] == "failed" and failure["stage"] == "complete"
            and failure["error"] == "Baseline metric schema", "Expected preserved R1 metadata-schema failure")
    require(not any((PARENT / "records").rglob("*"))
            and not (PARENT / "targets_complete.json").exists() and not (PARENT / "evaluation_complete.json").exists()
            and not (PARENT / "summaries.json").exists(), "R1 has no completed action results")
    inputs.track(PARENT / "manifest.json", frozen["manifest_sha256"])
    for name, sha in frozen["sources"].items():
        inputs.track(path_of(name), sha); inputs.track(PARENT / "source_snapshot" / name, sha)
    for stage in ("prepare", "complete"):
        for suffix in ("_time.txt", ".log"):
            inputs.track(PARENT.parent / (PARENT.name + "_" + stage + suffix))
    return {"parent_study": relative(PARENT), "parent_freeze_sha256": PARENT_FREEZE_SHA,
            "failure": relative(PARENT / "complete_failure.json"), "failure_sha256": digest(PARENT / "complete_failure.json"),
            "parent_completed_records": 0, "parent_completed_action_outputs": 0,
            "change": "Allow extra inherited metadata while requiring and comparing every central metric field; all scientific rules and tolerances unchanged."}


def prepare(study=DEFAULT, *, test_record):
    started = time.perf_counter(); study = Path(study).resolve()
    require(not study.exists(), "Preserve existing target-inventory attempts")
    inputs = core.Inputs()
    compatibility = parent_failure_binding(inputs)
    frozen = inputs.json(ANCHOR / "freeze.json")
    manifest = inputs.json(ANCHOR / "manifest.json", frozen["manifest_sha256"])
    marker = inputs.json(ANCHOR / "observations_complete.json")
    annotation = inputs.json(ANCHOR / "annotation_complete.json")
    require(marker["status"] == "complete" and marker["freeze_sha256"] == digest(ANCHOR / "freeze.json")
            and annotation["observations_complete_sha256"] == digest(ANCHOR / "observations_complete.json"), "Complete n17 provenance")
    oldrun = inputs.json(LEGACY / "run.json")
    oldartifacts = inputs.json(LEGACY / "artifacts.json", oldrun["artifact_manifest_sha256"])
    inputs.verify(oldartifacts)
    oldinputs = inputs.json(LEGACY / "inputs.json")
    olddocuments = {name: inputs.json(LEGACY / (name + ".json")) for name in ("exposed", "idmt")}
    records = [dict(r) for r in manifest["records"] if r["in_primary_natural_scope"]]
    natural_ids = {r["id"] for r in records}
    lookup = {}
    for source, data in olddocuments.items():
        for index, row in enumerate(data["aba_effects"]):
            if row["id"] in natural_ids:
                key = (row["id"], row["run_index"])
                require(key not in lookup, "Repeated legacy ABA")
                lookup[key] = {"document": relative(LEGACY / (source + ".json")), "row_index": index}
    oldfreeze_path = ROOT / "docs/research/whole_change_2026-12-06/anchored_exposed_freeze.json"
    oldfreeze = inputs.json(oldfreeze_path, oldinputs[relative(oldfreeze_path)])
    oldfolders = {r["id"]: path_of(r["folder"]) for r in oldfreeze["records"] if r["id"] in natural_ids}
    for r in records:
        if r["id"].startswith("idmt_") and any(key[0] == r["id"] for key in lookup):
            oldfolders[r["id"]] = ROOT / "results/whole_change/anchored_idmt/evaluation/predictions" / r["id"]
    all_aba = []; conflicts = 0
    for record in records:
        own = ANCHOR / "observations" / (record["id"] + ".json")
        record["original_runs"] = relative(own)
        observed = inputs.json(own, marker["artifacts"][relative(own)])
        for key in ("observation_npz", "reference", "target", "old_observables"):
            require(frozen["inputs"].get(record[key]) == record[key + "_sha256"], "n17 input binding")
            inputs.track(path_of(record[key]), record[key + "_sha256"])
        # Opaque attachment provenance is retained without reading target semantics.
        own_annotation = ANCHOR / "annotations" / (record["id"] + ".json")
        inputs.track(own_annotation, annotation["artifacts"][relative(own_annotation)])
        arrays = inputs.archive(path_of(record["observation_npz"]))
        _, _, graph = structure(observed, arrays)
        conflicts += len(graph)
        record["aba_count"] = len(observed["abas"])
        record["legacy_actions"] = {str(row["run_index"]): lookup[record["id"], row["run_index"]]
            for row in observed["abas"] if (record["id"], row["run_index"]) in lookup}
        record["legacy_baseline"] = None
        if record["legacy_actions"]:
            folder = oldfolders[record["id"]]
            record["legacy_baseline"] = {key: relative(folder / file) for key, file in
                (("evidence", "evidence.npz"), ("reference", "reference.csv"), ("prediction", "joint_model.csv"))}
            for path in record["legacy_baseline"].values(): inputs.track(path_of(path), oldinputs[path])
        all_aba.extend((record["id"], row["run_index"]) for row in observed["abas"])
    require(len(records) == 418 and len(natural_ids) == 418 and sum(r["event_count"] for r in records) == 38567
            and sum(r["zero_reference_support_inherited"] for r in records) == 26, "All natural records retained")
    groups = {r["dataset"] + ":" + r["source_group"] for r in records}
    require(Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}
            and Counter(g.split(":")[0] for g in groups) == {"klangio": 81, "idmt": 64}
            and sum(r["aba_count"] == 0 for r in records) == 122, "All source groups and no-ABA files retained")
    require(len(all_aba) == 1955 and set(lookup) <= set(all_aba) and len(lookup) == 922 and conflicts == 498, "Fixed all-ABA/reuse/conflict coverage")
    sources = {relative(path): digest(path) for path in source_paths()}
    tests = inputs.json(test_record)
    require(tests["status"] == "passed" and tests["sources"] == sources and tests["sources_unchanged"] is True
            and tests["passed"] > 0 and tests["failures"] == tests["errors"] == 0, "Source-bound pre-execution tests")
    study.mkdir()
    core.save(study / "manifest.json", {"records": records, "counts": {"records": 418, "events": 38567, "abas": 1955,
        "reused_actions": 922, "newly_evaluated_actions": 1033, "adjacent_center_conflicts": 498,
        "zero_support_records": 26, "source_groups": 145, "no_ABA_records": 122}})
    for name in sources:
        destination = study / "source_snapshot" / name; destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path_of(name), destination)
    core.save(study / "freeze.json", {"schema": "whole_action_targets_v2", "compatibility": compatibility, "sources": sources,
        "inputs": {relative(p): sha for p, sha in inputs.hashes.items()}, "manifest_sha256": digest(study / "manifest.json"),
        "versions": versions(), "new_model_fits": 0, "combined_actions_evaluated": False,
        "test_record": relative(test_record), "prepare_seconds_before_freeze": time.perf_counter()-started,
        "tracked_input_hash_seconds_nested": inputs.hash_seconds, "tracked_input_bytes_hashed": inputs.bytes_hashed,
        "hash_cost_scope": "Inputs tracked by the ledger only; source/snapshot hashing is included in whole-stage time.",
        "target_reference_contents_read": False, "legacy_evaluated_outcomes_available": True})
    return {"status": "prepared", "freeze_sha256": digest(study / "freeze.json")}


def check(study):
    study = Path(study).resolve(); frozen = read(study / "freeze.json")
    require(frozen["schema"] == "whole_action_targets_v2" and frozen["versions"] == versions()
            and frozen["new_model_fits"] == 0 and frozen["combined_actions_evaluated"] is False, "Fixed target inventory scope")
    require(digest(study / "manifest.json") == frozen["manifest_sha256"], "Manifest changed")
    for key in ("sources", "inputs"):
        for name, sha in frozen[key].items(): require(digest(path_of(name)) == sha, "Frozen bytes changed: " + name)
    for name, sha in frozen["sources"].items(): require(digest(study / "source_snapshot" / name) == sha, "Source snapshot changed")
    require(parent_failure_binding(core.Inputs()) == frozen["compatibility"], "Preserved R1 compatibility provenance")
    return read(study / "manifest.json"), frozen


def reuse_effect(row, old, baseline):
    for key in ("run_index", "a_state", "b_state", "event_start", "event_end_exclusive", "start", "end", "anchors_agree", "inner_below_both"):
        require(row[key] == old[key], "Legacy action identity: " + key)
    require(row["eligible"] == old["selected"], "Original fixed gate eligibility")
    for key in ("left_margin", "middle_margin", "right_margin"):
        core.close(row[key], old[key], "Legacy projection evidence", atol=1e-12, rtol=0.)
    labelled = legacy_trace(old["isolated_match_trace"], baseline, "labelled")
    timing = legacy_trace(old["isolated_boundary_match_trace"], baseline, "timing")
    return {"correct_seconds_delta": old["isolated_correct_seconds_delta"], "stable_switches_delta": old["isolated_stable_switches_delta"],
            "labelled_matches_delta": old["isolated_change_matches_delta"], "timing_matches_delta": old["isolated_boundary_matches_delta"],
            "labelled_trace": labelled, "timing_trace": timing}


def evaluate_isolated(reference, times, edited, duration, baseline):
    metric = core.evaluate_intervals(reference, core.intervals_from_path(times, edited, duration), duration, tolerance=.1, stable_margin=.1)
    return {"correct_seconds_delta": metric["correct_seconds"] - baseline["correct_seconds"],
            "stable_switches_delta": metric["stable_switches"] - baseline["stable_switches"],
            "labelled_matches_delta": metric["change_matches"] - baseline["change_matches"],
            "timing_matches_delta": metric["boundary_matches"] - baseline["boundary_matches"],
            "labelled_trace": compact_trace(baseline, metric, "labelled"), "timing_trace": compact_trace(baseline, metric, "timing")}


def complete_record(record, observed, arrays, reference_info, target, legacy_documents, *, costs=None):
    costs = costs if costs is not None else defaultdict(float)
    tick = time.perf_counter()
    times, path, conflicts = structure(observed, arrays)
    duration, reference = record["duration"], reference_info["reference"]
    require(reference_info["id"] == record["id"] and observed["id"] == record["id"], "Record ownership")
    expected, _ = core.independent_cell_support(times, reference, duration)
    core.close(target, expected, "Original mixed targets", atol=1e-10, rtol=0.)
    intervals = core.intervals_from_path(times, path, duration)
    baseline = core.evaluate_intervals(reference, intervals, duration, tolerance=.1, stable_margin=.1)
    same_metrics(baseline, reference_info["old_joint_metrics"])
    costs["baseline_targets_and_scoring_seconds"] += time.perf_counter()-tick
    tick = time.perf_counter()
    if record["legacy_baseline"]:
        old = record["legacy_baseline"]
        with np.load(path_of(old["evidence"]), allow_pickle=False) as saved:
            require(np.array_equal(saved["times"], times) and np.array_equal(np.argmax(saved["neural"], axis=1), path), "Legacy original acoustic event path")
            core.close(saved["projection"], arrays["P"], "Legacy event projection", atol=1e-12, rtol=0.)
        require(core.read_intervals(path_of(old["prediction"])) == intervals, "Legacy original complete prediction")
        require(_chord_reference(core.read_intervals(path_of(old["reference"])), duration) == _chord_reference(reference, duration), "Legacy reference support unchanged")
    costs["legacy_provenance_load_and_checks_seconds"] += time.perf_counter()-tick
    actions = []
    for row in observed["abas"]:
        edited, removed = isolated_path(times, path, row)
        old_location = record["legacy_actions"].get(str(row["run_index"]))
        if old_location:
            old = legacy_documents[old_location["document"]]["aba_effects"][old_location["row_index"]]
            require(old["id"] == record["id"], "Legacy row record")
            effect = reuse_effect(row, old, baseline)
        else:
            tick = time.perf_counter()
            effect = evaluate_isolated(reference, times, edited, duration, baseline)
            costs["new_isolated_central_scoring_seconds"] += time.perf_counter()-tick
        support = action_support(target, arrays["P"], row, times, duration)
        core.close(effect["correct_seconds_delta"], support["integrated_A_minus_B_seconds"], "Full action equals integrated identity target", atol=1e-9, rtol=0.)
        expected_stable = -sum(edge[0] in set(baseline["stable_switch_times"]) for edge in removed)
        require(effect["stable_switches_delta"] == expected_stable, "Stable count equals removed original stable switches")
        for kind in ("labelled", "timing"):
            trace = effect[kind + "_trace"]
            require(effect[kind + "_matches_delta"] == len(trace["new"]) - len(trace["lost"]) <= 0, "Subset matching/count consistency")
        actions.append({"id": record["id"], "case_id": record["id"] + ":" + str(row["run_index"]), "run_index": row["run_index"], "left_run_index": row["left_run_index"], "right_run_index": row["right_run_index"],
            **{k: row[k] for k in ("a_state", "b_state", "a", "b", "event_start", "event_end_exclusive", "start", "end")},
            "old_gate": {"eligible": row["eligible"], "anchors_agree": row["anchors_agree"], "inner_below_both": row["inner_below_both"],
                         "full_state_operation": row["operation"], "full_state_output_state": row["output_state"]},
            "removed_original_edges": removed, "exact_edge_subset": True, "reuse_source": old_location,
            "consequence_source": "reused_verified" if old_location else "new_central_evaluation", **support, **effect,
            **classify(effect["correct_seconds_delta"], effect["stable_switches_delta"], effect["labelled_trace"], effect["timing_trace"])})
    return {**{k: record[k] for k in ("id", "dataset", "population", "source_group", "duration")},
            "event_count": len(times), "baseline_metrics": baseline, "zero_reference_support": baseline["scoreable_seconds"] == 0,
            "actions": actions, "adjacent_center_conflicts": conflicts, "combined_actions_evaluated": False}


def complete(study):
    started = time.perf_counter(); study = Path(study).resolve(); manifest, frozen = check(study)
    costs = defaultdict(float); costs["pre_validation_seconds"] = time.perf_counter()-started
    directory = study / "records"; directory.mkdir(exist_ok=False)
    tick = time.perf_counter()
    documents = {relative(LEGACY / (name + ".json")): read(LEGACY / (name + ".json")) for name in ("exposed", "idmt")}
    costs["input_load_seconds"] += time.perf_counter()-tick
    artifacts = {}; totals = Counter()
    for record in manifest["records"]:
        tick = time.perf_counter()
        observed = read(path_of(record["original_runs"]))
        with np.load(path_of(record["observation_npz"]), allow_pickle=False) as archive: arrays = {k: archive[k] for k in archive.files}
        with np.load(path_of(record["target"]), allow_pickle=False) as archive: target = archive["target_seconds"]
        reference_info = read(path_of(record["reference"]))
        costs["input_load_seconds"] += time.perf_counter()-tick
        result = complete_record(record, observed, arrays, reference_info, target, documents, costs=costs)
        tick = time.perf_counter()
        path = directory / (record["id"] + ".json"); core.save(path, result); artifacts[relative(path)] = digest(path)
        costs["output_write_and_hash_seconds"] += time.perf_counter()-tick
        totals.update(records=1, events=len(arrays["times"]), abas=len(result["actions"]), adjacent_center_conflicts=len(result["adjacent_center_conflicts"]),
                      reused_actions=sum(a["reuse_source"] is not None for a in result["actions"]),
                      newly_evaluated_actions=sum(a["reuse_source"] is None for a in result["actions"]), zero_support_records=result["zero_reference_support"],
                      no_ABA_records=not result["actions"])
    totals["source_groups"] = len({r["dataset"] + ":" + r["source_group"] for r in manifest["records"]})
    require(dict(totals) == manifest["counts"], "Complete action inventory")
    tick = time.perf_counter(); check(study); costs["post_validation_seconds"] = time.perf_counter()-tick
    core.save(study / "targets_complete.json", {"status": "complete", "freeze_sha256": digest(study / "freeze.json"), "counts": dict(totals),
        "artifacts": artifacts, "new_model_fits": 0, "new_predictions_persisted": False, "combined_actions_evaluated": False,
        "phases_seconds_nested": dict(costs), "phase_scope": "Nested measured categories, not an additive partition; other action bookkeeping remains in whole-stage wall.",
        "internal_seconds_before_marker": time.perf_counter()-started, "artifact_payload_bytes": sum(path_of(p).stat().st_size for p in artifacts)})
    return {"status": "complete", **dict(totals)}


def summarize(records):
    buckets = defaultdict(list)
    for record in records:
        for level, name in (("dataset", record["dataset"]), ("population", record["population"]), ("source_group", record["dataset"] + ":" + record["source_group"])):
            buckets[level, name].append(record)
    output = []
    for (level, name), members in sorted(buckets.items()):
        actions = [a for r in members for a in r["actions"]]
        classes = {key: sum(a["target_class"] == key for a in actions) for key in ("isolated_strong", "preservation_failure", "remaining_neutral")}
        gates = [{"eligible": eligible, "actions": sum(a["old_gate"]["eligible"] == eligible for a in actions),
            **{key: sum(a["old_gate"]["eligible"] == eligible and a["target_class"] == key for a in actions) for key in classes}}
                 for eligible in (False, True)]
        output.append({"level": level, "name": name, "records": len(members), "no_ABA_records": sum(not r["actions"] for r in members),
            "zero_support_records": sum(r["zero_reference_support"] for r in members), "actions": len(actions), **classes, "by_old_gate": gates,
            "zero_middle_support_actions": sum(a["zero_middle_reference_support"] for a in actions),
            "duration_effects": {key: sum(a["duration_effect"] == key for a in actions) for key in ("gain", "loss", "numerically_equal")},
            "duration_gain_but_identity_lost": sum(a["duration_gain_but_identity_lost"] for a in actions),
            "nonloss_duration_and_stable_reduction_but_identity_lost": sum(a["nonloss_duration_and_stable_reduction_but_identity_lost"] for a in actions),
            "adjacent_center_conflicts": sum(len(r["adjacent_center_conflicts"]) for r in members)})
    groups = {row["name"]: row for row in output if row["level"] == "source_group"}
    leaveout = []
    for name, row in groups.items():
        peers = [r for g, r in groups.items() if g != name and g.split(":")[0] == name.split(":")[0]]
        counts = {kind + "_support_groups": sum(r[kind] > 0 for r in peers) for kind in ("isolated_strong", "preservation_failure")}
        leaveout.append({"heldout_group": name, "remaining_groups": len(peers), **counts,
            "isolated_strong_absent": counts["isolated_strong_support_groups"] == 0,
            "preservation_failure_absent": counts["preservation_failure_support_groups"] == 0})
    return {"rows": output, "leave_one_source_group_out_support": leaveout,
        "scope": "Isolated action targets only. Remaining-neutral does not mean acoustically unchanged. Graph conflicts are not jointly executed; group counts do not establish statistical adequacy.",
        "combined_action_policy_evaluated": False, "classifier_fitted": False}


def evaluate(study):
    started = time.perf_counter(); study = Path(study).resolve(); manifest, frozen = check(study)
    marker = read(study / "targets_complete.json")
    require(marker["status"] == "complete" and marker["freeze_sha256"] == digest(study / "freeze.json")
            and marker["counts"] == manifest["counts"] and marker["combined_actions_evaluated"] is False, "Complete action-target barrier")
    expected = {relative(study / "records" / (r["id"] + ".json")) for r in manifest["records"]}
    require(expected == set(marker["artifacts"]) == {relative(p) for p in (study / "records").rglob("*") if p.is_file()}, "Exact record artifact inventory")
    for p, sha in marker["artifacts"].items(): require(digest(path_of(p)) == sha, "Saved target bytes changed")
    records = [read(study / "records" / (r["id"] + ".json")) for r in manifest["records"]]
    report = summarize(records); path = study / "summaries.json"; core.save(path, report)
    core.save(study / "evaluation_complete.json", {"status": "complete", "freeze_sha256": digest(study / "freeze.json"),
        "targets_complete_sha256": digest(study / "targets_complete.json"), "artifacts": {relative(path): digest(path)},
        "records": len(records), "actions": sum(len(r["actions"]) for r in records), "source_groups": len(report["leave_one_source_group_out_support"]),
        "internal_seconds_before_marker": time.perf_counter()-started, "no_new_model_or_combined_action": True})
    return {"status": "complete", "records": len(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "complete", "evaluate")); parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--test-record", type=Path); args = parser.parse_args(); started = time.perf_counter()
    try: result = prepare(args.study, test_record=args.test_record) if args.stage == "prepare" else globals()[args.stage](args.study)
    except Exception as error:
        if args.study.exists() and not (args.study / (args.stage + "_failure.json")).exists():
            core.save(args.study / (args.stage + "_failure.json"), {"status": "failed", "error": str(error), "stage": args.stage, "wall_seconds": time.perf_counter()-started})
        raise
    print(result)
