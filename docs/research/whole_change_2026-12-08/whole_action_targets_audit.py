"""Independently reconstruct all isolated deletion targets from interval edits.

The central reference matcher is deliberately shared.  Producer path editing,
target integration, trace conversion, classification and summaries are not used.
No model, feature extractor, learner or joint action is run.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS
from chordrec.run import read_intervals
from chordrec.strum_metrics import _chord_reference, evaluate_intervals

EPS = 1e-9
DEFAULT = ROOT / "results/whole_change/whole_action_targets_r2"
TARGETS = ("isolated_strong", "preservation_failure", "remaining_neutral")


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    state = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            state.update(block)
    return state.hexdigest()


def path_of(value):
    return (ROOT / value).resolve()


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


class Inputs:
    def __init__(self):
        self.hashes = {}
        self.hash_seconds = 0.

    def track(self, path, expected=None):
        path = Path(path).resolve()
        started = time.perf_counter()
        sha = digest(path)
        self.hash_seconds += time.perf_counter() - started
        require(expected is None or sha == expected, "Changed input: " + str(path))
        key = relative(path)
        require(key not in self.hashes or self.hashes[key] == sha, "Input changed during audit")
        self.hashes[key] = sha
        return sha

    def read(self, path, expected=None):
        self.track(path, expected)
        return json.loads(Path(path).read_text())

    def arrays(self, path, expected=None):
        self.track(path, expected)
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}

    def verify(self, ledger):
        for name, sha in ledger.items():
            self.track(path_of(name), sha)


def close(actual, expected, message, atol=EPS):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, rtol=0., atol=atol), message)
    return float(np.max(np.abs(a-b))) if a.size else 0.


def compare_subset(actual, expected, message):
    """Allow saved metadata but verify every independently constructed field."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), message)
        for key, value in expected.items():
            require(key in actual, message + "/missing:" + key)
            compare_subset(actual[key], value, message + "/" + key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), message)
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_subset(a, b, message + "/" + str(i))
    elif isinstance(expected, float):
        close(actual, expected, message)
    else:
        require(actual == expected, message)


def original_intervals(times, states, duration):
    """Build complete original intervals, including the unchanged N prefix."""
    times, states = np.asarray(times), np.asarray(states)
    require(times.shape == states.shape and times.ndim == 1 and np.isfinite(times).all()
            and np.all(np.diff(times) >= 0) and np.all((times >= 0) & (times < duration)), "Native cells")
    cells = [(0., float(times[0]), "N")] if len(times) and times[0] > 0 else []
    if not len(times):
        return [(0., float(duration), "N")]
    for i, start in enumerate(times):
        end = times[i+1] if i+1 < len(times) else duration
        if end > start:
            cells.append((float(start), float(end), LABELS[int(states[i])]))
    return merge_intervals(cells)


def merge_intervals(intervals):
    result = []
    for a, b, label in intervals:
        require(b > a, "Positive output interval")
        if result and result[-1][1] == a and result[-1][2] == label:
            result[-1] = (result[-1][0], b, label)
        else:
            result.append((a, b, label))
    return result


def edit_interval(original, start, end, a, b):
    """Replace exactly one original B interval, without using an event-path edit."""
    matches = [i for i, interval in enumerate(original) if interval == (start, end, b)]
    require(len(matches) == 1, "Middle is one complete original B interval")
    index = matches[0]
    require(0 < index < len(original)-1 and original[index-1][2] == original[index+1][2] == a
            and original[index-1][1] == start and original[index+1][0] == end and a != b, "Flanking A intervals")
    changed = list(original)
    changed[index] = (start, end, a)
    return merge_intervals(changed)


def boundaries(intervals):
    return {(float(left[1]), left[2], right[2]) for left, right in zip(intervals, intervals[1:])
            if left[1] == right[0] and left[2] != right[2]}


def targets_by_overlap(times, duration, reference):
    result = np.zeros((len(times), 24), dtype=float)
    supported = _chord_reference(reference, duration)
    for j, start in enumerate(times):
        end = times[j+1] if j+1 < len(times) else duration
        for a, b, label in supported:
            overlap = min(end, b) - max(start, a)
            if overlap > 0:
                result[j, LABELS.index(label)] += overlap
    return result


def identity(pair, kind):
    return (pair["reference_time"], pair["before"], pair["after"]) if kind == "labelled" else (pair["reference_time"],)


def trace(before, after, kind):
    key = "change_pairs" if kind == "labelled" else "boundary_pairs"
    old = {identity(p, kind): p for p in before[key]}
    new = {identity(p, kind): p for p in after[key]}
    require(len(old) == len(before[key]) and len(new) == len(after[key]), "Unique exact reference identities")
    retained = sorted(set(old) & set(new))
    return {"original_count": len(old), "retained_count": len(retained),
            "lost": [old[k] for k in sorted(set(old)-set(new))],
            "new": [new[k] for k in sorted(set(new)-set(old))],
            "reassigned": [{"original": old[k], "edited": new[k]} for k in retained
                           if old[k]["prediction_time"] != new[k]["prediction_time"]]}


def flags(delta, stable, labelled, timing):
    missing = len(labelled["lost"]) + len(timing["lost"]) > 0
    failure = delta < -EPS or missing
    strong = not failure and stable < 0
    return {"isolated_strong_criterion": strong, "beneficial_and_preserving": strong,
            "preservation_failure": failure,
            "target_class": TARGETS[0] if strong else TARGETS[1] if failure else TARGETS[2],
            "duration_effect": "gain" if delta > EPS else "loss" if delta < -EPS else "numerically_equal",
            "duration_gain_but_identity_lost": delta > EPS and missing,
            "nonloss_duration_and_stable_reduction_but_identity_lost": delta >= -EPS and stable < 0 and missing,
            "duration_preserved": delta >= -EPS, "labelled_identities_preserved": not labelled["lost"],
            "timing_identities_preserved": not timing["lost"]}


def support_fields(target, times, duration, projection, row):
    lo, hi, a, b = (row[k] for k in ("event_start", "event_end_exclusive", "a_state", "b_state"))
    roles = {key: dict(events=0, cell_seconds=0., reference_support_seconds=0., A_seconds=0., B_seconds=0.,
                       P_seconds=0., binary_candidate_support_seconds=0.) for key in ("P_equals_A", "P_equals_B", "P_third")}
    ta = tb = total = n14b = n14p = outside = 0.
    disagreements = 0
    for j in range(lo, hi):
        p = int(np.argmax(projection[j]))
        values = target[j]
        key = "P_equals_A" if p == a else "P_equals_B" if p == b else "P_third"
        entry = roles[key]
        dt = float((times[j+1] if j+1 < len(times) else duration) - times[j])
        entry["events"] += 1; entry["cell_seconds"] += dt
        entry["reference_support_seconds"] += float(values.sum())
        entry["A_seconds"] += float(values[a]); entry["B_seconds"] += float(values[b]); entry["P_seconds"] += float(values[p])
        ta += float(values[a]); tb += float(values[b]); total += float(values.sum())
        if p != b:
            disagreements += 1
            entry["binary_candidate_support_seconds"] += float(values[b] + values[p])
            n14b += float(values[b]); n14p += float(values[p])
            outside += sum(float(values[k]) for k in range(24) if k not in (b, p))
    return {"middle_cell_seconds": float(times[hi] - times[lo]),
            "middle_reference_support_seconds": total, "middle_A_seconds": ta, "middle_B_seconds": tb,
            "middle_other_supported_seconds": total-ta-tb, "integrated_A_minus_B_seconds": ta-tb,
            "zero_middle_reference_support": total == 0., "n14_candidate_coverage": roles,
            "all_middle_delete_candidate_available": roles["P_equals_A"]["events"] == hi-lo,
            "n14_disagreement_events": disagreements, "n14_disagreement_B_seconds": n14b,
            "n14_disagreement_P_seconds": n14p, "n14_disagreement_outside_pair_reference_seconds": outside}


def legacy_check(old, effect, baseline):
    close(effect["correct_seconds_delta"], old["isolated_correct_seconds_delta"], "Legacy correct duration")
    for new, previous in (("stable_switches_delta", "isolated_stable_switches_delta"),
                          ("labelled_matches_delta", "isolated_change_matches_delta"),
                          ("timing_matches_delta", "isolated_boundary_matches_delta")):
        require(effect[new] == old[previous], "Legacy integer consequence")
    for kind, field, prefix in (("labelled", "isolated_match_trace", "change"), ("timing", "isolated_boundary_match_trace", "boundary")):
        saved = old[field]
        expected = effect[kind + "_trace"]
        require(saved["lost_reference_matches"] == expected["lost"] and saved["new_reference_matches"] == expected["new"], "Legacy exact lost/new IDs")
        previous = {identity(p, kind): p for p in saved["previous_matches"]}
        base = {identity(p, kind): p for p in baseline[prefix + "_pairs"]}
        require(set(previous) == set(base) and len(previous) == len(saved["previous_matches"]), "Legacy original IDs")
        missing = {identity(p, kind) for p in expected["lost"]}
        reassigned = {identity(p["original"], kind): p["edited"]["prediction_time"] for p in expected["reassigned"]}
        for key, pair in base.items():
            oldrow = previous[key]
            require(all(oldrow[k] == v for k, v in pair.items()), "Legacy original matched time")
            t = None if key in missing else reassigned.get(key, pair["prediction_time"])
            require(oldrow["new_prediction_time"] == t and oldrow["reference_still_matched"] == (t is not None)
                    and oldrow["same_prediction_retained"] == (t == pair["prediction_time"]), "Legacy complete reassignment")


def independent_summary(records):
    groups = defaultdict(list)
    for record in records:
        for level, name in (("dataset", record["dataset"]), ("population", record["population"]),
                            ("source_group", record["dataset"] + ":" + record["source_group"])):
            groups[level, name].append(record)
    rows = []
    for (level, name), members in sorted(groups.items()):
        actions = [a for record in members for a in record["actions"]]
        counts = Counter(a["target_class"] for a in actions)
        gates = []
        for eligible in (False, True):
            selected = [a for a in actions if a["old_gate"]["eligible"] == eligible]
            gates.append({"eligible": eligible, "actions": len(selected),
                          **{k: sum(a["target_class"] == k for a in selected) for k in TARGETS}})
        rows.append({"level": level, "name": name, "records": len(members), "actions": len(actions),
                     "no_ABA_records": sum(len(r["actions"]) == 0 for r in members),
                     "zero_support_records": sum(r["zero_reference_support"] for r in members),
                     **{k: counts[k] for k in TARGETS}, "by_old_gate": gates,
                     "zero_middle_support_actions": sum(a["zero_middle_reference_support"] for a in actions),
                     "duration_effects": {k: sum(a["duration_effect"] == k for a in actions) for k in ("gain", "loss", "numerically_equal")},
                     "duration_gain_but_identity_lost": sum(a["duration_gain_but_identity_lost"] for a in actions),
                     "nonloss_duration_and_stable_reduction_but_identity_lost": sum(a["nonloss_duration_and_stable_reduction_but_identity_lost"] for a in actions),
                     "adjacent_center_conflicts": sum(len(r["adjacent_center_conflicts"]) for r in members)})
    group_rows = [r for r in rows if r["level"] == "source_group"]
    leaveout = []
    for held in group_rows:
        peers = [g for g in group_rows if g["name"] != held["name"] and g["name"].split(":")[0] == held["name"].split(":")[0]]
        positive = sum(g[TARGETS[0]] > 0 for g in peers)
        negative = sum(g[TARGETS[1]] > 0 for g in peers)
        leaveout.append({"heldout_group": held["name"], "remaining_groups": len(peers),
                        "isolated_strong_support_groups": positive, "preservation_failure_support_groups": negative,
                        "isolated_strong_absent": positive == 0, "preservation_failure_absent": negative == 0})
    return {"rows": rows, "leave_one_source_group_out_support": leaveout,
            "combined_action_policy_evaluated": False, "classifier_fitted": False}


def audit_record(record, observed, arrays, reference, saved, old_documents, inputs):
    for key in ("id", "dataset", "population", "source_group", "duration"):
        require(record[key] == observed[key] == saved[key], "Record metadata/ownership: " + key)
    times = arrays["times"]
    states = np.argmax(arrays["E"], axis=1)
    require(np.array_equal(states, arrays["a"]) and len(times) == record["event_count"], "Original event evidence")
    original = original_intervals(times, states, record["duration"])
    supported = _chord_reference(reference["reference"], record["duration"])
    targets = targets_by_overlap(times, record["duration"], supported)
    oldtargets = inputs.arrays(path_of(record["target"]))["target_seconds"]
    target_delta = close(targets, oldtargets, "Full-cell mixed support")
    baseline = evaluate_intervals(supported, original, record["duration"], tolerance=.1, stable_margin=.1)
    compare_subset(reference["old_joint_metrics"], baseline, "Inherited original metrics")
    compare_subset(saved["baseline_metrics"], baseline, "Saved original metrics")
    require(saved["zero_reference_support"] == (baseline["scoreable_seconds"] == 0.)
            and saved["event_count"] == len(times), "Saved support/event denominator")
    for field in ("change_pairs", "boundary_pairs", "stable_switch_times"):
        require(reference["old_joint_metrics"][field] == baseline[field] == saved["baseline_metrics"][field], "Exact original identity/clock")
    cuts = [0] + [i for i in range(1, len(states)) if states[i] != states[i-1]] + ([len(states)] if len(states) else [])
    centres = [i for i in range(1, len(cuts)-2) if states[cuts[i-1]] == states[cuts[i+1]]]
    require([r["run_index"] for r in observed["abas"]] == centres
            and [r["run_index"] for r in saved["actions"]] == centres, "Full original ABA inventory")
    require(len(observed["runs"]) == len(cuts)-1, "Complete original run inventory")
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        run = observed["runs"][i]
        require((run["lo"], run["hi"], run["state"]) == (lo, hi, states[lo]), "Original run boundaries")
    if record["legacy_baseline"]:
        old = record["legacy_baseline"]
        oldarrays = inputs.arrays(path_of(old["evidence"]))
        require(np.array_equal(oldarrays["times"], times) and np.array_equal(np.argmax(oldarrays["neural"], axis=1), states), "Legacy original native path")
        close(oldarrays["projection"], arrays["P"], "Legacy original P", atol=1e-12)
        inputs.track(path_of(old["reference"])); inputs.track(path_of(old["prediction"]))
        require(_chord_reference(read_intervals(path_of(old["reference"])), record["duration"]) == supported, "Legacy exact reference")
        require(read_intervals(path_of(old["prediction"])) == original, "Legacy exact original intervals")
    actions, max_delta = [], 0.
    for row, result in zip(observed["abas"], saved["actions"]):
        i = row["run_index"]; lo, hi = cuts[i:i+2]
        a, b = int(states[cuts[i-1]]), int(states[lo])
        expected_geometry = {"id": record["id"], "run_index": i, "left_run_index": i-1, "right_run_index": i+1,
                             "event_start": lo, "event_end_exclusive": hi, "a_state": a, "b_state": b,
                             "a": LABELS[a], "b": LABELS[b], "start": float(times[lo]), "end": float(times[hi])}
        for key, value in expected_geometry.items():
            require(result[key] == value and (key == "id" or row[key] == value), "Exact action geometry: " + key)
        require(result["case_id"] == record["id"] + ":" + str(i), "Canonical case identity")
        edited = edit_interval(original, row["start"], row["end"], LABELS[a], LABELS[b])
        removed = boundaries(original) - boundaries(edited)
        require(boundaries(edited) <= boundaries(original) and removed == {(row["start"], LABELS[a], LABELS[b]), (row["end"], LABELS[b], LABELS[a])}, "Two original edges only")
        numeric_removed = [[t, LABELS.index(x), LABELS.index(y)] for t, x, y in sorted(removed)]
        require(result["removed_original_edges"] == numeric_removed and result["exact_edge_subset"] is True, "Recorded removed edges")
        after = evaluate_intervals(supported, edited, record["duration"], tolerance=.1, stable_margin=.1)
        effect = {"correct_seconds_delta": after["correct_seconds"] - baseline["correct_seconds"],
                  "stable_switches_delta": after["stable_switches"] - baseline["stable_switches"],
                  "labelled_matches_delta": after["change_matches"] - baseline["change_matches"],
                  "timing_matches_delta": after["boundary_matches"] - baseline["boundary_matches"],
                  "labelled_trace": trace(baseline, after, "labelled"), "timing_trace": trace(baseline, after, "timing")}
        max_delta = max(max_delta, close(result["correct_seconds_delta"], effect["correct_seconds_delta"], "Full action correct seconds"))
        for key in effect.keys()-{"correct_seconds_delta"}:
            require(result[key] == effect[key], "Exact consequence/identity field: " + key)
        newflags = flags(effect["correct_seconds_delta"], effect["stable_switches_delta"], effect["labelled_trace"], effect["timing_trace"])
        compare_subset(result, newflags, "Target classification")
        support = support_fields(targets, times, record["duration"], arrays["P"], row)
        compare_subset(result, support, "Mixed support and n14 candidate coverage")
        close(effect["correct_seconds_delta"], support["integrated_A_minus_B_seconds"], "Complete-output and identity integral")
        gate = {"eligible": row["eligible"], "anchors_agree": row["anchors_agree"], "inner_below_both": row["inner_below_both"],
                "full_state_operation": row["operation"], "full_state_output_state": row["output_state"]}
        require(result["old_gate"] == gate, "Original gate separate from deletion")
        anchor_argmax = all(int(np.argmax(observed["runs"][k]["projection_mean"])) == a for k in (i-1, i+1))
        below = row["middle_margin"] < min(row["left_margin"], row["right_margin"]) - 1e-12
        require(gate["anchors_agree"] == anchor_argmax and gate["inner_below_both"] == below
                and gate["eligible"] == (anchor_argmax and below), "Frozen original gate predicate")
        location = record["legacy_actions"].get(str(i))
        require(result["reuse_source"] == location and result["consequence_source"] == ("reused_verified" if location else "new_central_evaluation"), "Outcome origin")
        if location:
            old = old_documents[location["document"]]["aba_effects"][location["row_index"]]
            require(old["id"] == record["id"] and old["run_index"] == i and old["selected"] == gate["eligible"], "Legacy row identity/gate")
            for key in expected_geometry.keys()-{"id"}:
                require(old[key] == expected_geometry[key], "Legacy exact geometry")
            legacy_check(old, effect, baseline)
        actions.append({**expected_geometry, **effect, **newflags, **support, "old_gate": gate,
                        "reuse_source": location, "consequence_source": result["consequence_source"]})
    conflicts = [{"case_ids": [record["id"] + ":" + str(i), record["id"] + ":" + str(i+1)],
                  "center_run_indices": [i, i+1], "middle_anchor_overlap_run_indices": [i, i+1],
                  "removed_event_indices": [[cuts[i], cuts[i+1]], [cuts[i+1], cuts[i+2]]]}
                 for i in centres if i+1 in centres]
    require(saved["adjacent_center_conflicts"] == conflicts, "Original adjacent-centre conflict graph")
    require(saved["combined_actions_evaluated"] is False, "No combined edit")
    expected = {**{k: record[k] for k in ("id", "dataset", "population", "source_group", "duration")},
                "event_count": len(times), "zero_reference_support": baseline["scoreable_seconds"] == 0,
                "actions": actions, "adjacent_center_conflicts": conflicts}
    return expected, {"id": record["id"], "actions_recomputed": len(actions), "target_maxabs_difference": target_delta,
                      "correct_delta_maxabs_difference": max_delta, "all_identity_traces_exact": True}


def timer(path):
    values = dict(line.split("=", 1) for line in Path(path).read_text().splitlines() if "=" in line)
    require(set(values) in ({"elapsed_seconds", "max_rss_kib", "exit_status"},
                            {"elapsed_seconds", "user_seconds", "system_seconds", "max_rss_kib", "exit_status"}), "Known GNU timer schema")
    return {k: int(v) if k in ("max_rss_kib", "exit_status") else float(v) for k, v in values.items()}


def audit(study, output):
    started = time.perf_counter(); inputs = Inputs()
    inputs.track(Path(__file__))
    inputs.track(ROOT / "tests/test_whole_action_targets_audit.py")
    pretest = Path(__file__).with_name("whole_action_targets_audit_pre_execution_tests.json")
    if pretest.exists():
        test_evidence = inputs.read(pretest)
        require(test_evidence["status"] == "passed" and test_evidence["sources"][relative(Path(__file__))] == digest(Path(__file__))
                and test_evidence["sources"]["tests/test_whole_action_targets_audit.py"] == digest(ROOT / "tests/test_whole_action_targets_audit.py"), "Source-bound auditor tests")
    else:
        test_evidence = None
    frozen = inputs.read(study / "freeze.json")
    require(frozen["schema"] == "whole_action_targets_v2", "Frozen inventory schema")
    require(frozen["versions"] == {name: importlib.metadata.version(name) for name in frozen["versions"]}, "Frozen numerical environment")
    inputs.verify(frozen["sources"]); inputs.verify(frozen["inputs"])
    snapshots = {relative(study / "source_snapshot" / name) for name in frozen["sources"]}
    require(snapshots == {relative(p) for p in (study / "source_snapshot").rglob("*") if p.is_file()}, "Exact source snapshot set")
    for name, sha in frozen["sources"].items():
        inputs.track(study / "source_snapshot" / name, sha)
    manifest = inputs.read(study / "manifest.json", frozen["manifest_sha256"])
    parent = path_of(frozen["compatibility"]["parent_study"])
    prior = inputs.read(parent / "freeze.json", frozen["compatibility"]["parent_freeze_sha256"])
    require(prior["schema"] == "whole_action_targets_v1", "Preserved first attempt")
    inputs.verify(prior["sources"]); inputs.verify(prior["inputs"])
    for name, oldsha in prior["sources"].items():
        inputs.track(parent / "source_snapshot" / name, oldsha)
    failure = inputs.read(parent / "complete_failure.json", frozen["compatibility"]["failure_sha256"])
    require(failure["status"] == "failed" and failure["stage"] == "complete" and failure["error"] == "Baseline metric schema"
            and not any((parent / "records").rglob("*"))
            and not any((parent / name).exists() for name in ("targets_complete.json", "evaluation_complete.json", "summaries.json")), "R1 failure before any saved action outcome")
    require(frozen["compatibility"]["parent_completed_records"] == frozen["compatibility"]["parent_completed_action_outputs"] == 0, "R1 no outputs")
    complete = inputs.read(study / "targets_complete.json")
    evaluation = inputs.read(study / "evaluation_complete.json")
    sha = digest(study / "freeze.json")
    require(complete["status"] == evaluation["status"] == "complete"
            and complete["freeze_sha256"] == evaluation["freeze_sha256"] == sha
            and evaluation["targets_complete_sha256"] == digest(study / "targets_complete.json"), "Complete frozen stages")
    require(complete["new_model_fits"] == 0 and complete["new_predictions_persisted"] is False
            and complete["combined_actions_evaluated"] is False and evaluation["no_new_model_or_combined_action"] is True, "Bounded scope")
    expected_files = {relative(study / "records" / (r["id"] + ".json")) for r in manifest["records"]}
    require(expected_files == set(complete["artifacts"]) == {relative(p) for p in (study / "records").rglob("*") if p.is_file()}, "Complete exact record files")
    inputs.verify(complete["artifacts"]); inputs.verify(evaluation["artifacts"])
    require(set(evaluation["artifacts"]) == {relative(study / "summaries.json")}, "Exact summary artifact set")
    old_documents = {name: inputs.read(path_of(name)) for name in
                     {p["document"] for r in manifest["records"] for p in r["legacy_actions"].values()}}
    records, checks = [], []
    for index, record in enumerate(manifest["records"]):
        observed = inputs.read(path_of(record["original_runs"]))
        arrays = inputs.arrays(path_of(record["observation_npz"]))
        reference = inputs.read(path_of(record["reference"]))
        saved = inputs.read(study / "records" / (record["id"] + ".json"))
        result, checked = audit_record(record, observed, arrays, reference, saved, old_documents, inputs)
        records.append(result); checks.append(checked)
        if (index+1) % 40 == 0:
            print(f"Checked {index+1}/{len(manifest['records'])} records", flush=True)
    counts = dict(records=len(records), events=sum(r["event_count"] for r in records), abas=sum(len(r["actions"]) for r in records),
                  reused_actions=sum(a["reuse_source"] is not None for r in records for a in r["actions"]),
                  newly_evaluated_actions=sum(a["reuse_source"] is None for r in records for a in r["actions"]),
                  adjacent_center_conflicts=sum(len(r["adjacent_center_conflicts"]) for r in records),
                  zero_support_records=sum(r["zero_reference_support"] for r in records),
                  no_ABA_records=sum(not r["actions"] for r in records),
                  source_groups=len({(r["dataset"], r["source_group"]) for r in records}))
    require(counts == manifest["counts"] == complete["counts"], "Complete audit denominator")
    require(counts == dict(records=418, events=38567, abas=1955, reused_actions=922, newly_evaluated_actions=1033,
                           adjacent_center_conflicts=498, zero_support_records=26, no_ABA_records=122, source_groups=145), "Original fixed scope")
    summary = independent_summary(records)
    compare_subset(inputs.read(study / "summaries.json"), summary, "Independent aggregate/support inventory")
    require(len(summary["leave_one_source_group_out_support"]) == 145 and evaluation["source_groups"] == 145, "All145 groups")
    require(evaluation["records"] == 418 and evaluation["actions"] == 1955
            and Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Complete dataset denominators")
    payload = sum(path_of(p).stat().st_size for p in complete["artifacts"])
    require(payload == complete["artifact_payload_bytes"], "Measured target storage")
    costs = {}
    for stage in ("prepare", "complete", "evaluate"):
        path = study.parent / (study.name + "_" + stage + "_time.txt")
        inputs.track(path); values = timer(path)
        require(values["exit_status"] == 0, "Completed stage exit status")
        log = study.parent / (study.name + "_" + stage + ".log")
        inputs.track(log)
        costs[stage] = {"timer": relative(path), **values}
    parent_costs = {}
    for stage in ("prepare", "complete"):
        path = parent.parent / (parent.name + "_" + stage + "_time.txt")
        inputs.track(path); inputs.track(parent.parent / (parent.name + "_" + stage + ".log"))
        values = timer(path)
        require(values["exit_status"] == (0 if stage == "prepare" else 1), "R1 actual exit status")
        parent_costs[stage] = {"timer": relative(path), **values}
    tests = inputs.read(path_of(frozen["test_record"]))
    save(output / "checked_records.json", checks)
    save(output / "recomputed_summaries.json", summary)
    save(output / "input_hashes.json", inputs.hashes)
    result = {"status": "passed", "counts": counts, "source_sha256": digest(Path(__file__)), "study_freeze_sha256": sha,
              "all_1955_actions_recomputed": True, "central_reference_matcher_intentionally_shared": True,
              "producer_edit_target_trace_summary_kernels_used": False, "new_model_or_feature_inference": False,
              "joint_action_evaluation": False, "verified_files": len(inputs.hashes),
              "max_correct_delta_difference": max(c["correct_delta_maxabs_difference"] for c in checks),
              "max_target_difference": max(c["target_maxabs_difference"] for c in checks),
              "costs": {"new_producer_stages": costs, "new_producer_wall_seconds": sum(c["elapsed_seconds"] for c in costs.values()),
                        "preserved_R1_stages": parent_costs, "preserved_R1_wall_seconds": sum(c["elapsed_seconds"] for c in parent_costs.values()),
                        "R1_plus_R2_producer_wall_seconds": sum(c["elapsed_seconds"] for c in [*costs.values(), *parent_costs.values()]),
                        "producer_internal_stages_nested": {"prepare_seconds_before_freeze": frozen["prepare_seconds_before_freeze"],
                                                             "complete_seconds_before_marker": complete["internal_seconds_before_marker"],
                                                             "complete_phase_seconds_nested": complete["phases_seconds_nested"],
                                                             "evaluate_seconds_before_marker": evaluation["internal_seconds_before_marker"]},
                        "hash_seconds_within_audit": inputs.hash_seconds, "producer_source_bound_tests": tests,
                        "auditor_source_bound_tests": test_evidence,
                        "scope": "R1 and R2 target-inventory stages, including the preserved failure; inherited extraction/scoring and this audit's external timer are separate. Nested internal times are not added to GNU walls."},
              "artifact_payload_bytes": {"prepare_manifest_and_snapshots": (study / "manifest.json").stat().st_size + sum(path_of(p).stat().st_size for p in snapshots),
                                         "records": payload, "evaluation": sum(path_of(p).stat().st_size for p in evaluation["artifacts"])},
              "wall_seconds_before_final_write": time.perf_counter()-started}
    result["artifacts"] = {relative(p): digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    save(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/whole_action_targets_audit")
    args = parser.parse_args(); started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        result = audit(args.study.resolve(), args.output.resolve())
        print(json.dumps({k: result[k] for k in ("status", "counts", "verified_files", "wall_seconds_before_final_write")}), flush=True)
    except Exception as error:
        save(args.output / "run.json", {"status": "failed", "error": str(error), "traceback": traceback.format_exc(),
              "source_sha256": digest(Path(__file__)), "wall_seconds": time.perf_counter()-started})
        raise
