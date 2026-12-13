"""Independent audit of saved anchor observations and legacy action joins.

No observer/annotation kernels, network, decoder or candidate filter are run.
Original isolated actions are reconstructed only to verify their old metrics.
The inherited interval matcher and general IO from an earlier independent
audit are reused; this does not independently revalidate acoustic extraction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import re
import resource
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
import overlap_context_audit as io
from chordrec.strum_metrics import _chord_reference, evaluate_intervals

STUDY = ROOT / "results/whole_change/overlap_anchor"
OUT = ROOT / "results/whole_change/overlap_anchor_audit"
CONTROL = "fender_A2_major_10__ABA__m50__every_0.5"
LABELS = io.LABELS
P_RELATIONS = ("same_argmax", "different_argmax")
ALT = ("missing", "same", "flip_original_tied", "flip_original_below_top")
REF_FIELDS = ("ref_A_seconds", "ref_nonA_seconds", "reference_support_seconds", "unsupported_seconds",
              "stable_A_seconds", "stable_nonA_seconds", "stable_support_seconds", "nonstable_supported_seconds")
require, equal, arrays = io.require, io.equal, io.arrays
read, archive, track, sha, rel = io.read, io.archive, io.track, io.sha, io.rel


def ranking(values, target=None):
    values = np.asarray(values)
    order = sorted(range(24), key=lambda c: (-float(values[c]), c))
    winner, second = order[:2]
    top = [c for c in range(24) if values[c] == values[winner]]
    result = dict(winner=winner, runner=second, winner_score=float(values[winner]),
                  runner_score=float(values[second]), margin=float(values[winner]) - float(values[second]), top=top)
    if target is not None:
        positions = [j + 1 for j, c in enumerate(order) if values[c] == values[target]]
        result["target"] = dict(score=float(values[target]), ordinal_rank=order.index(target) + 1,
                                rank_interval=[min(positions), max(positions)])
    return result


def structure(times, path, duration, old):
    groups = []
    for j, c in enumerate(path):
        if not groups or groups[-1][2] != c:
            groups.append([j, j + 1, int(c)])
        else:
            groups[-1][1] = j + 1
    ends = np.asarray([*times[1:], duration]) if len(times) else np.empty(0)
    equal(old["event_times"], times.tolist(), "old_event_clock")
    equal(old["original_path"], path.tolist(), "old_original_path")
    equal(old["chord_labels"], LABELS, "old_class_order")
    require(len(groups) == len(old["runs"]), "old_run_count")
    centers = [k for k in range(1, len(groups) - 1) if groups[k - 1][2] == groups[k + 1][2]]
    equal([r["run_index"] for r in old["aba_rows"]], centers, "all_original_abas")
    runs, membership = [], np.empty(len(path), int)
    for k, (lo, hi, c) in enumerate(groups):
        raw = old["runs"][k]
        expected = dict(run_index=k, event_start=lo, event_end_exclusive=hi, event_count=hi - lo,
            start=float(times[lo]), end=float(ends[hi - 1]), duration_seconds=float(ends[hi - 1] - times[lo]),
            state=c, label=LABELS[c])
        for key, value in expected.items():
            equal(raw[key], value, "old_run:" + key)
        top = ranking(raw["projection_mean"])["winner"]
        equal(raw["projection_top1_state"], top, "old_run_projection_top")
        runs.append(dict(run_index=k, lo=lo, hi=hi, start=expected["start"], end=expected["end"],
            state=c, label=LABELS[c], event_count=hi - lo, duration_seconds=expected["duration_seconds"],
            anchor_for=[j for j in centers if abs(j - k) == 1], middle_for=[k] if k in centers else [],
            projection_mean=raw["projection_mean"], projection_top1_state=top, projection_top1_label=LABELS[top]))
        membership[lo:hi] = k
    abas = []
    for raw in old["aba_rows"]:
        k = raw["run_index"]
        aa = runs[k - 1]["state"]
        bb = runs[k]["state"]
        cc = runs[k]["projection_top1_state"]
        anchor_agree = runs[k - 1]["projection_top1_state"] == runs[k + 1]["projection_top1_state"] == aa
        below = raw["middle_margin"] < min(raw["left_margin"], raw["right_margin"]) - 1e-12
        eligible = anchor_agree and below
        op = "ineligible" if not eligible else "delete" if aa == cc else "relabel"
        for key, value in dict(a_state=aa, b_state=bb, a=LABELS[aa], b=LABELS[bb],
                anchors_agree=anchor_agree, inner_below_both=below, eligible=eligible, operation=op).items():
            equal(raw[key], value, "old_aba:" + key)
        abas.append({**raw, "center_run_index": k, "left_run": k - 1, "middle_run": k, "right_run": k + 1})
    for key, selected in (("eligible_run_indices", [r["run_index"] for r in abas if r["eligible"]]),
            ("deleted_run_indices", [r["run_index"] for r in abas if r["operation"] == "delete"]),
            ("relabelled_run_indices", [r["run_index"] for r in abas if r["operation"] == "relabel"]),
            ("vetoed_run_indices", [])):
        equal(old[key], selected, "old_action_inventory")
    return ends, membership, runs, abas


def observe_independently(record):
    if record["in_primary_natural_scope"]:
        data = archive(ROOT / record["observation_npz"])
        original_geometry = read(ROOT / record["observation_json"])
        times, e, p, alternative = (data[k] for k in ("times", "E", "P", "alternate_E"))
        available = data["alternate_available"]
    else:
        data = archive(ROOT / record["evidence"])
        times, e, p = (data[k] for k in ("times", "neural", "projection"))
        alternative, available = np.zeros_like(e), np.zeros(len(times), bool)
        original_geometry = [dict(id=record["id"], event_index=j, time=float(t), a=int(np.argmax(e[j])),
            b=int(np.argmax(p[j])), z=None, geometry_group="no_alternate", core=False,
            alternate_missing_reason=record["alternate_missing_reason"]) for j, t in enumerate(times)]
    require(len(times) == record["event_count"], "inherited_event_count")
    a, b = np.argmax(e, axis=1), np.argmax(p, axis=1)
    old = read(ROOT / record["old_observables"])["full_state_relabel"]
    ends, member, runs, abas = structure(times, a, record["duration"], old)
    for run in runs:
        lo, hi = run["lo"], run["hi"]
        w = ends[lo:hi] - times[lo:hi]
        if w.sum() > 0:
            # Historical memory-layout verification bound, never a decision rule.
            mean = np.sum(np.asarray(p[lo:hi], dtype=float) * w[:, None], axis=0) / w.sum()
            arrays(mean, run["projection_mean"], "old_run_pooling", tolerance=1e-12, dtype=False)
    events = []
    for j, geom in enumerate(original_geometry):
        aa, bb = int(a[j]), int(b[j])
        z = int(np.argmax(alternative[j])) if available[j] else None
        er, pr = ranking(e[j], z), ranking(p[j], z)
        ar = ranking(alternative[j]) if available[j] else None
        in_top = aa in ar["top"] if ar is not None else None
        status = "missing" if z is None else "same" if z == aa else "flip_original_tied" if in_top else "flip_original_below_top"
        equal((geom["a"], geom["b"], geom["z"]), (aa, bb, z), "inherited_candidate_mapping")
        run = runs[int(member[j])]
        row = dict(id=record["id"], dataset=record["dataset"], source_group=record["source_group"],
            event_index=j, run_index=run["run_index"], time=float(times[j]), end=float(ends[j]),
            cell_seconds=float(ends[j] - times[j]), a=aa, b=bb, z=z,
            a_label=LABELS[aa], b_label=LABELS[bb], z_label=LABELS[z] if z is not None else None,
            geometry_group=geom["geometry_group"], core=bool(geom["core"]), alternate_available=bool(available[j]),
            alternate_missing_reason=None if available[j] else geom.get("alternate_missing_reason", "no_alternate_in_original_segment_geometry"),
            is_anchor=bool(run["anchor_for"]), is_middle=bool(run["middle_for"]),
            E_runner_up=er["runner"], P_runner_up=pr["runner"],
            E_runner_up_label=LABELS[er["runner"]], P_runner_up_label=LABELS[pr["runner"]],
            E_winner_score=er["winner_score"], P_winner_score=pr["winner_score"],
            E_runner_up_score=er["runner_score"], P_runner_up_score=pr["runner_score"],
            E_winner_margin=er["margin"], P_winner_margin=pr["margin"],
            P_a_signed_margin=float(p[j, aa]) - max(float(p[j, c]) for c in range(24) if c != aa),
            E_top_ties=len(er["top"]), P_top_ties=len(pr["top"]), E_top_states=er["top"], P_top_states=pr["top"],
            alternate_top_states=ar["top"] if ar else None, alternate_top_ties=len(ar["top"]) if ar else None,
            P_a_is_top=aa in pr["top"], alternate_a_is_top=in_top,
            P_relation="same_argmax" if aa == bb else "different_argmax", alt_status=status,
            z_in_E=er.get("target"), z_in_P=pr.get("target"))
        for key in ("global_frame", "selected_segment", "selected_local_frame", "alternate_segment", "alternate_local_frame",
                    "selected_local_complete", "alternate_local_complete", "real_frontend_complete",
                    "selected_context_padding_samples", "alternate_context_padding_samples", "frame_outside_true_crop",
                    "dropped_endpoint_views", "seam_distance_frames"):
            if key in geom:
                row[key] = geom[key]
        events.append(row)
    result = {k: record[k] for k in ("id", "dataset", "population", "source_group", "in_primary_natural_scope")}
    result.update(duration=record["duration"], events=events, runs=runs, abas=abas,
        counts=dict(events=len(events), runs=len(runs), abas=len(abas), eligible_abas=sum(r["eligible"] for r in abas),
            unique_anchor_events=sum(r["is_anchor"] for r in events), unique_middle_events=sum(r["is_middle"] for r in events),
            alternate_available=int(sum(available)), alt_status={s: sum(r["alt_status"] == s for r in events) for s in ALT}))
    return result, times, a


def overlaps(times, duration, reference, margin):
    result = np.zeros((len(times), 24))
    # The inherited normalization is shared; intersection arithmetic is independent.
    ref = _chord_reference(reference, duration)
    for j, (start, end) in enumerate(zip(times, [*times[1:], duration])):
        for lo, hi, label in ref:
            left, right = max(start, lo + margin), min(end, hi - margin)
            if right > left:
                result[j, LABELS.index(label)] += right - left
    return result


def q(values):
    values = [v for v in values if v is not None]
    return np.percentile(values, [25, 50, 75]).tolist() if values else None


def stats(members, distributions=True):
    available = [r for r in members if r["alternate_available"]]
    flip = [r for r in members if r["alt_status"] in ("flip_original_tied", "flip_original_below_top")]
    total_d = sum(r["cell_seconds"] for r in members)
    available_d = sum(r["cell_seconds"] for r in available)
    result = dict(events=len(members), records=len({r["id"] for r in members}),
        runs=len({(r["id"], r["run_index"]) for r in members}), source_groups=len({r["source_group"] for r in members}),
        cell_seconds=total_d, alternate_events=len(available), alternate_cell_seconds=available_d,
        alternate_event_coverage=len(available) / len(members) if members else None,
        alternate_cell_coverage=available_d / total_d if total_d else None,
        flip_events=len(flip), strict_flip_events=sum(r["alt_status"] == "flip_original_below_top" for r in members),
        flip_fraction_of_available_events=len(flip) / len(available) if available else None,
        flip_cell_fraction_of_available_seconds=sum(r["cell_seconds"] for r in flip) / available_d if available_d else None,
        P_original_class_still_top_events=sum(r["P_a_is_top"] for r in members),
        alternate_original_class_still_top_events=sum(r["alternate_a_is_top"] is True for r in members),
        zero_support_cells=sum(r["zero_support"] for r in members), mixed_cells=sum(r["mixed_cell"] for r in members),
        **{key: sum(r[key] for r in members) for key in REF_FIELDS})
    if distributions:
        result["distributions"] = {k: q([r[k] for r in members]) for k in ("E_winner_margin", "P_winner_margin", "P_a_signed_margin")}
        for name in ("z_in_E", "z_in_P"):
            items = [r[name] for r in members if r[name] is not None]
            result["distributions"][name] = dict(events=len(items), score_quartiles=q([r["score"] for r in items]),
                ordinal_rank_quartiles=q([r["ordinal_rank"] for r in items]),
                rank_lower_quartiles=q([r["rank_interval"][0] for r in items]), rank_upper_quartiles=q([r["rank_interval"][1] for r in items]))
    return result


def categories(members, distributions=True):
    buckets = {(p, s): [] for p in P_RELATIONS for s in ALT}
    for r in members:
        buckets[r["P_relation"], r["alt_status"]].append(r)
    return dict(total=stats(members, distributions), categories=[dict(P_relation=p, alt_status=s, **stats(v, distributions))
                for (p, s), v in buckets.items()])


def flags(action):
    value, switches = action["correct_seconds_delta"], action["stable_switches_delta"]
    l, t = len(action["labelled_trace"]["lost"]), len(action["timing_trace"]["lost"])
    safe = value >= -1e-9 and l == t == 0
    return dict(duration_effect="increase" if value > 1e-9 else "decrease" if value < -1e-9 else "numerical_zero",
        stable_effect="decrease" if switches < 0 else "increase" if switches > 0 else "unchanged",
        labelled_identities_lost=l, timing_identities_lost=t, preserved_duration_and_old_identities=safe,
        stable_switch_reduction=switches < 0, isolated_strong_criterion=safe and switches < 0)


def trace(previous, current, field):
    def key(r):
        return (r["reference_time"], r["before"], r["after"]) if field == "change" else (r["reference_time"],)
    before = {key(r): r for r in previous[field + "_pairs"]}
    after = {key(r): r for r in current[field + "_pairs"]}
    common = sorted(before.keys() & after.keys())
    return dict(original_count=len(before), retained_count=len(common),
        lost=[before[k] for k in sorted(before.keys() - after.keys())], new=[after[k] for k in sorted(after.keys() - before.keys())],
        reassigned=[dict(original=before[k], edited=after[k]) for k in common if before[k]["prediction_time"] != after[k]["prediction_time"]],
        previous_matches=[{**before[k], "reference_still_matched": k in after,
            "new_prediction_time": after[k]["prediction_time"] if k in after else None} for k in sorted(before)])


def annotate_independently(record, observed, times, path):
    doc = copy.deepcopy(observed)
    ref = read(ROOT / record["reference"])
    equal(ref["id"], record["id"], "reference_identity")
    equal(ref["old_joint_metrics"]["stable_margin_seconds"], .1, "stable_definition")
    target = overlaps(times, record["duration"], ref["reference"], 0.)
    stable = overlaps(times, record["duration"], ref["reference"], .1)
    arrays(target, archive(ROOT / record["target"])["target_seconds"], "inherited_targets", tolerance=1e-12)
    for j, r in enumerate(doc["events"]):
        support, inner = float(target[j].sum()), float(stable[j].sum())
        own, own_inner = float(target[j, r["a"]]), float(stable[j, r["a"]])
        r.update(ref_A_seconds=own, ref_nonA_seconds=max(0., support - own), reference_support_seconds=support,
            unsupported_seconds=max(0., r["cell_seconds"] - support), stable_A_seconds=own_inner,
            stable_nonA_seconds=max(0., inner - own_inner), stable_support_seconds=inner,
            nonstable_supported_seconds=max(0., support - inner), ref_P_seconds=float(target[j, r["b"]]),
            ref_alternate_seconds=float(target[j, r["z"]]) if r["z"] is not None else None,
            zero_support=support == 0., mixed_cell=np.count_nonzero(target[j]) > 1)
        require(abs(r["cell_seconds"] - support - r["unsupported_seconds"]) <= 1e-9, "full_reference_partition")
        require(abs(support - inner - r["nonstable_supported_seconds"]) <= 1e-9, "stable_reference_partition")
    for run in doc["runs"]:
        members = doc["events"][run["lo"]:run["hi"]]
        run["views"] = {v: categories(members if v == "all" else [r for r in members if r["core"]]) for v in ("all", "core")}
    old_actions = read(ROOT / record["old_isolated_actions"])
    require(isinstance(old_actions, list), "old_action_file_is_per_record_list")
    require(all(r.get("id", record["id"]) == record["id"] for r in old_actions), "old_action_record_binding")
    cases = []
    baseline = evaluate_intervals(ref["reference"], io.original_intervals(times, path, record["duration"]), record["duration"], tolerance=.1, stable_margin=.1) if old_actions else None
    for action in old_actions:
        k = action["run_index"]
        run = doc["runs"][k]
        require(k in [r["run_index"] for r in doc["abas"] if r["eligible"]], "legacy_action_is_eligible")
        edited_path = path.copy()
        replacement = action["b"] if action["operation"] == "veto" else action["c"]
        edited_path[run["lo"]:run["hi"]] = LABELS.index(replacement)
        metric = evaluate_intervals(ref["reference"], io.original_intervals(times, edited_path, record["duration"]),
                                    record["duration"], tolerance=.1, stable_margin=.1)
        equal(metric, action["metrics"], "old_isolated_metrics", 1e-9)
        for key, value in dict(correct_seconds_delta=metric["correct_seconds"] - baseline["correct_seconds"],
                stable_switches_delta=metric["stable_switches"] - baseline["stable_switches"],
                labelled_matches_delta=metric["change_matches"] - baseline["change_matches"],
                timing_matches_delta=metric["boundary_matches"] - baseline["boundary_matches"],
                labelled_trace=trace(baseline, metric, "change"), timing_trace=trace(baseline, metric, "boundary")).items():
            equal(action[key], value, "old_action_vector:" + key, 1e-9)
        if action["method"] != "full_state_relabel":
            continue
        require(action["a"] == doc["runs"][k - 1]["label"] == doc["runs"][k + 1]["label"]
                and action["b"] == run["label"] and action["start"] == run["start"] and action["end"] == run["end"], "old_action_geometry")
        cases.append(dict(id=record["id"], dataset=record["dataset"], population=record["population"],
            source_group=record["source_group"], in_primary_natural_scope=record["in_primary_natural_scope"], run_index=k,
            operation=action["operation"], action_id_binding="row_and_record_file" if "id" in action else "record_file",
            original_action=action, flags=flags(action), other_branch_actions=[a for a in old_actions if a["run_index"] == k and a["method"] != "full_state_relabel"],
            roles={role: {name: doc["runs"][index][name] for name in ("run_index", "state", "start", "end", "views")}
                   for role, index in (("left", k - 1), ("middle", k), ("right", k + 1))}))
    doc.update(actions=cases, legacy_actions=old_actions, stable_margin_seconds=.1, old_joint_metrics=ref["old_joint_metrics"])
    return doc


def check_summary(documents, saved):
    natural = [doc for doc in documents if doc["in_primary_natural_scope"]]
    events = [r for doc in natural for r in doc["events"]]
    buckets, group_buckets = {}, {}
    datasets = sorted({doc["dataset"] for doc in natural})
    for dataset in datasets:
        for view in ("all", "core"):
            for role in ("anchor", "middle"):
                for p in P_RELATIONS:
                    for alt in ALT:
                        buckets[dataset, view, role, p, alt] = []
                for group in sorted({doc["source_group"] for doc in natural if doc["dataset"] == dataset}):
                    group_buckets[dataset, view, role, group] = []
    for r in events:
        for view in (["all", "core"] if r["core"] else ["all"]):
            for role in ("anchor", "middle"):
                if r["is_" + role]:
                    buckets[r["dataset"], view, role, r["P_relation"], r["alt_status"]].append(r)
                    group_buckets[r["dataset"], view, role, r["source_group"]].append(r)
    require(len(saved["rows"]) == len(buckets) == 64, "64_unique_role_rows")
    seen = set()
    for row in saved["rows"]:
        meta = ("dataset", "view", "role", "P_relation", "alt_status")
        key = tuple(row[k] for k in meta)
        require(key in buckets and key not in seen, "primary_unique_strata")
        seen.add(key)
        equal({k: v for k, v in row.items() if k not in meta}, stats(buckets[key]), "primary_stats", 1e-9)
    require(len(saved["group_rows"]) == len(group_buckets) == 580, "580_source_group_rows")
    seen = set()
    for row in saved["group_rows"]:
        meta = ("dataset", "view", "role", "source_group")
        key = tuple(row[k] for k in meta)
        require(key in group_buckets and key not in seen, "group_unique_strata")
        seen.add(key)
        equal({k: v for k, v in row.items() if k not in meta}, categories(group_buckets[key], False), "group_stats", 1e-9)
    inventory = []
    for dataset in datasets:
        docs = [d for d in natural if d["dataset"] == dataset]
        for view in ("all", "core"):
            selected = [r for r in events if r["dataset"] == dataset and (view == "all" or r["core"])]
            anchors, middles = [r for r in selected if r["is_anchor"]], [r for r in selected if r["is_middle"]]
            inventory.append(dict(dataset=dataset, view=view, records_in_inventory=len(docs),
                source_groups_in_inventory=len({d["source_group"] for d in docs}),
                native_runs=sum(len(d["runs"]) for d in docs), native_ABAs=sum(len(d["abas"]) for d in docs),
                eligible_ABAs=sum(r["eligible"] for d in docs for r in d["abas"]),
                observed_events=len(selected), anchor_events=len(anchors), middle_events=len(middles),
                both_role_events=sum(r["is_anchor"] and r["is_middle"] for r in selected),
                anchor_runs=len({(r["id"], r["run_index"]) for r in anchors}),
                middle_runs=len({(r["id"], r["run_index"]) for r in middles}), all_events=stats(selected, False)))
    equal(saved["inventory"], inventory, "inventory_opportunities", 1e-9)
    expected_roles = {}
    for d in natural:
        for aba in d["abas"]:
            k = aba["run_index"]
            for role, index in (("left", k - 1), ("middle", k), ("right", k + 1)):
                run = d["runs"][index]
                for view in ("all", "core"):
                    expected_roles[d["id"], k, role, view] = dict(id=d["id"], dataset=d["dataset"], source_group=d["source_group"],
                        ABA_center_run_index=k, eligible=aba["eligible"], role=role, run_index=index, view=view,
                        **run["views"][view]["total"])
    require(len(saved["aba_role_rows"]) == len(expected_roles), "all_ABA_role_occurrences")
    seen = set()
    for row in saved["aba_role_rows"]:
        key = row["id"], row["ABA_center_run_index"], row["role"], row["view"]
        require(key in expected_roles and key not in seen, "unique_ABA_role_occurrence")
        seen.add(key)
        equal(row, expected_roles[key], "ABA_role_opportunities", 1e-9)
    expected_actions = [a for d in documents for a in d["actions"]]
    equal(saved["action_rows"], expected_actions, "all_old_action_cases", 1e-9)
    case_keys = {(a["id"], a["run_index"]) for a in expected_actions}
    eligible_keys = {(d["id"], a["run_index"]) for d in documents for a in d["abas"] if a["eligible"]}
    require(len(expected_actions) == len(case_keys) == 37 and case_keys == eligible_keys, "eligible_equals_all37_actions")
    require(sum(a["in_primary_natural_scope"] for a in expected_actions) == 36, "36_natural_actions")
    inventory_actions = []
    for dataset in sorted({a["dataset"] for a in expected_actions}):
        for operation in sorted({a["operation"] for a in expected_actions if a["dataset"] == dataset}):
            members = [a for a in expected_actions if a["dataset"] == dataset and a["operation"] == operation]
            inventory_actions.append(dict(dataset=dataset, operation=operation, cases=len(members),
                duration_effects=dict(Counter(a["flags"]["duration_effect"] for a in members)),
                stable_effects=dict(Counter(a["flags"]["stable_effect"] for a in members)),
                cases_losing_labelled_identities=sum(a["flags"]["labelled_identities_lost"] > 0 for a in members),
                cases_losing_timing_identities=sum(a["flags"]["timing_identities_lost"] > 0 for a in members),
                isolated_strong_criterion_cases=sum(a["flags"]["isolated_strong_criterion"] for a in members)))
    equal(saved["action_inventory"], inventory_actions, "old_action_inventory")
    equal(saved["supplementary_records"], [dict(id=d["id"], events=len(d["events"]), runs=len(d["runs"]),
        ABAs=len(d["abas"]), actions=len(d["actions"])) for d in documents if not d["in_primary_natural_scope"]], "legacy_supplementary_scope")
    return dict(primary_rows=64, source_group_rows=580, ABA_role_rows=len(expected_roles), old_action_cases=37)


def timer(stage):
    path = ROOT / f"results/whole_change/overlap_anchor_{stage}_time.txt"
    track(path)
    text = path.read_text()
    output = dict(path=rel(path), user_seconds=None, system_seconds=None)
    for field, name in (("wall_seconds", "elapsed_seconds"), ("peak_rss_kib", "max_rss_kib"), ("exit_status", "exit_status")):
        values = re.findall(r"^" + name + r"=(\S+)\s*$", text, re.MULTILINE)
        require(len(values) == 1, "one_stage_timer_value")
        output[field] = float(values[0])
    require(output["exit_status"] == 0, "successful_stage_process")
    return output


def run(study):
    frozen, manifest = read(study / "freeze.json"), read(study / "manifest.json")
    equal(frozen["schema"], "overlap_anchor_freeze_v1", "freeze_schema")
    equal(manifest["schema"], "overlap_anchor_manifest_v1", "manifest_schema")
    track(study / "manifest.json", frozen["manifest_sha256"])
    require(frozen["target_reference_or_outcome_contents_read"] is False, "prepare_semantic_barrier")
    for mapping in (frozen["inputs"], frozen["sources"]):
        for name, expected in mapping.items():
            track(ROOT / name, expected)
    for name, expected in frozen["sources"].items():
        track(study / "source_snapshot" / name, expected)
    track(__file__)
    track(HERE / "overlap_context_audit.py")
    records = manifest["records"]
    ids = [r["id"] for r in records]
    require(len(ids) == len(set(ids)) == 419, "419_unique_records")
    natural = [r for r in records if r["in_primary_natural_scope"]]
    require(len(natural) == 418 and len({(r["dataset"], r["source_group"]) for r in natural}) == 145, "natural_records_groups")
    require([r["id"] for r in records if not r["in_primary_natural_scope"]] == [CONTROL], "fixed_legacy_record")
    equal(dict(Counter(r["dataset"] for r in natural)), dict(klangio=162, idmt=256), "natural_datasets")
    require(sum(r["zero_reference_support_inherited"] for r in natural) == 26, "zero_reference_records")
    observation = read(study / "observations_complete.json")
    annotation = read(study / "annotation_complete.json")
    require(not (study / "observation_failure.json").exists(), "no_observation_failure")
    require(observation["status"] == "complete" and observation["target_reference_or_outcome_contents_read"] is False
            and observation["new_prediction_paths"] is False, "observation_barrier")
    require(annotation["new_prediction_paths"] is False and annotation["learner_fitted"] is False
            and annotation["veto_evaluated"] is False, "annotation_is_descriptive")
    equal(annotation["observations_complete_sha256"], sha(study / "observations_complete.json"), "annotation_barrier_binding")
    for marker in (observation, annotation):
        equal(marker["freeze_sha256"], sha(study / "freeze.json"), "stage_freeze_binding")
    equal(observation["manifest_sha256"], frozen["manifest_sha256"], "observation_manifest_binding")
    equal([r["id"] for r in observation["records"]], ids, "observation_record_order")
    storage = {}
    for directory, marker in (("observations", observation), ("annotations", annotation)):
        expected = {rel(study / directory / (ident + ".json")) for ident in ids}
        if directory == "annotations":
            expected.add(rel(study / directory / "summaries.json"))
        actual = {rel(p) for p in (study / directory).rglob("*") if p.is_file()}
        require(set(marker["artifacts"]) == expected == actual, "complete_stage_artifacts")
        for name, digest in marker["artifacts"].items():
            track(ROOT / name, digest)
        storage[directory] = dict(files=len(expected), bytes=sum((ROOT / name).stat().st_size for name in expected))
    documents, totals = [], Counter()
    per_record = []
    for record, indexed in zip(records, observation["records"]):
        for key in ("target", "reference", "old_observables", "old_isolated_actions"):
            equal(frozen["inputs"][record[key]], record[key + "_sha256"], "record_input_binding")
        observed, times, path = observe_independently(record)
        equal(observed, read(study / "observations" / (record["id"] + ".json")), "complete_observation_record")
        equal(indexed, {"id": record["id"], **observed["counts"]}, "record_marker_counts")
        for k in ("events", "runs", "abas", "eligible_abas"):
            totals[k] += observed["counts"][k]
        annotated = annotate_independently(record, observed, times, path)
        equal(annotated, read(study / "annotations" / (record["id"] + ".json")), "complete_annotation_record", 1e-9)
        documents.append(annotated)
        per_record.append(dict(id=record["id"], events=len(times), runs=len(observed["runs"]), abas=len(observed["abas"]),
                               primary_cases=len(annotated["actions"]), old_branch_rows=len(annotated["legacy_actions"])))
    equal(dict(totals), observation["totals"], "observation_total_inventory")
    require(totals["events"] == 38574 and totals["eligible_abas"] == 37, "events_and_actions_inventory")
    equal(annotation["records"], 419, "annotation_record_count")
    equal(annotation["events"], totals["events"], "annotation_event_count")
    equal(annotation["natural_events"], sum(len(d["events"]) for d in documents if d["in_primary_natural_scope"]), "natural_event_count")
    table_counts = check_summary(documents, read(study / "annotations/summaries.json"))
    costs = {}
    for stage, marker, record_field, wall_field in (("observe", observation, "load_observe_write_seconds", "internal_seconds_before_marker_write"),
            ("annotate", annotation, "seconds_including_io", "wall_seconds")):
        require(len(marker["costs"]) == 419 and {r["id"] for r in marker["costs"]} == set(ids), "all_record_costs")
        per_record_seconds = sum(sum(r[k] for k in ("load_seconds", "observation_and_consistency_seconds", "write_seconds"))
                                 if stage == "observe" else r[record_field] for r in marker["costs"])
        validators = marker["pre_validation_seconds_nested"] + marker["post_validation_seconds_nested"]
        require(per_record_seconds + validators <= marker[wall_field] + 1e-6, "nested_costs_not_double_counted")
        costs[stage] = dict(internal_seconds=marker[wall_field], nested_record_seconds=per_record_seconds,
                            nested_validation_seconds=validators, external=timer(stage))
    costs["prepare"] = dict(internal_seconds_before_freeze_write=frozen["prepare_internal_seconds_before_freeze_write"], external=timer("prepare"))
    stage_total = sum(c["external"]["wall_seconds"] for c in costs.values())
    return dict(status="passed", counts=dict(records=419, natural_records=418, groups=145, zero_reference_records=26,
                    **dict(totals), **table_counts), record_checks=per_record, costs=costs, stage_wall_seconds_sum=stage_total,
        failed_stage_attempts=0, storage=dict(stages=storage, bytes=sum(r["bytes"] for r in storage.values()),
            scope="Apparent observation/annotation artifact bytes; excludes prior inputs, source snapshots, logs, completion markers and audit outputs."),
        checks=dict(io.CHECKS), hashed_paths=len(io.LEDGER), audit_source_sha256=sha(__file__),
        scope="Reconstructed unique runs, roles, full-score rankings/ties, context categories and every reference partition and table. Verified all old isolated branches, metrics and individual match traces using the inherited central matcher and normalization. Original geometry is inherited from the already audited n16 observations. No new recognizer, veto, acoustic extraction or neural inference." )


def self_test():
    values = np.zeros(24)
    values[[2, 7, 10]] = .8
    rank = ranking(values, 7)
    equal(rank["top"], [2, 7, 10], "selftest_ties")
    equal(rank["target"], dict(score=.8, ordinal_rank=2, rank_interval=[1, 3]), "selftest_rank")
    target = overlaps([.2, .4, .6, .8], 1., [(0., .5, "F:maj"), (.5, 1., "F:maj")], .1)
    arrays(target[:, 5], [.2, .2, .2, .1], "selftest_stable_merge", tolerance=1e-15, dtype=False)
    effect = flags(dict(correct_seconds_delta=1., stable_switches_delta=-2,
                        labelled_trace={"lost": []}, timing_trace={"lost": [1]}))
    require(not effect["isolated_strong_criterion"] and effect["duration_effect"] == "increase", "selftest_old_identity_loss")
    print("Independent synthetic audit checks passed; no study data read.")


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    try:
        result = run(args.study)
    except Exception as error:
        result = dict(status="failed", exception=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        raise
    finally:
        result.update(audit_wall_seconds=time.perf_counter() - started,
                      audit_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        for name, value in (("run.json", result), ("inputs.json", io.LEDGER)):
            with (args.output / name).open("x") as stream:
                json.dump(clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
    print(json.dumps(clean({k: result[k] for k in ("status", "counts", "hashed_paths", "audit_wall_seconds")})))


if __name__ == "__main__":
    main()
