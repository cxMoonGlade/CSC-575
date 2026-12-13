"""Attach fixed references and old action traces to complete anchor observations."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STUDY = ROOT / "results/whole_change/overlap_anchor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from chordrec.model import LABELS
from chordrec.strum_metrics import _chord_reference

EPS = 1e-9
ALT_STATUSES = ("missing", "same", "flip_original_tied", "flip_original_below_top")
P_RELATIONS = ("same_argmax", "different_argmax")
REF_FIELDS = ("ref_A_seconds", "ref_nonA_seconds", "reference_support_seconds",
              "unsupported_seconds", "stable_A_seconds", "stable_nonA_seconds",
              "stable_support_seconds", "nonstable_supported_seconds")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def cell_targets(times, duration, reference, margin=0.):
    """Integrate inherited normalized reference spans over original event cells."""
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not np.isfinite(times).all() or not np.isfinite(duration)
            or duration <= 0 or not np.isfinite(margin) or margin < 0
            or np.any(times < 0) or np.any(times >= duration) or np.any(np.diff(times) < 0)):
        raise ValueError("Invalid original event clock")
    ends = np.r_[times[1:], duration] if len(times) else np.empty(0)
    output = np.zeros((len(times), 24), dtype=float)
    for start, end, label in _chord_reference(reference, duration):
        start, end = start + margin, end - margin
        if end <= start:
            continue
        state = LABELS.index(label)
        output[:, state] += np.maximum(0., np.minimum(ends, end) - np.maximum(times, start))
    return output


def quartiles(values):
    present = [value for value in values if value is not None]
    return np.quantile(present, [.25, .5, .75], method="linear").tolist() if present else None


def relation_summary(rows, distributions=True):
    """Keep opportunities, reference amounts and ambiguity separate."""
    available = [row for row in rows if row["alternate_available"]]
    flips = [row for row in available if row["alt_status"].startswith("flip_")]
    strict = [row for row in available if row["alt_status"] == "flip_original_below_top"]
    cell_seconds = sum(row["cell_seconds"] for row in rows)
    alternate_seconds = sum(row["cell_seconds"] for row in available)
    value = {"events": len(rows), "records": len({r["id"] for r in rows}),
             "runs": len({(r["id"], r["run_index"]) for r in rows}),
             "source_groups": len({r["source_group"] for r in rows}),
             "cell_seconds": cell_seconds, "alternate_events": len(available),
             "alternate_cell_seconds": alternate_seconds,
             "alternate_event_coverage": len(available) / len(rows) if rows else None,
             "alternate_cell_coverage": alternate_seconds / cell_seconds if cell_seconds else None,
             "flip_events": len(flips), "strict_flip_events": len(strict),
             "flip_fraction_of_available_events": len(flips) / len(available) if available else None,
             "flip_cell_fraction_of_available_seconds": sum(r["cell_seconds"] for r in flips) / alternate_seconds
             if alternate_seconds else None,
             "P_original_class_still_top_events": sum(r["P_a_is_top"] for r in rows),
             "alternate_original_class_still_top_events": sum(r["alternate_a_is_top"] is True for r in rows),
             "zero_support_cells": sum(r["zero_support"] for r in rows),
             "mixed_cells": sum(r["mixed_cell"] for r in rows),
             **{key: sum(row[key] for row in rows) for key in REF_FIELDS}}
    if distributions:
        value["distributions"] = {key: quartiles([r[key] for r in rows])
                                  for key in ("E_winner_margin", "P_winner_margin", "P_a_signed_margin")}
        for key in ("z_in_E", "z_in_P"):
            entries = [r[key] for r in rows if r[key] is not None]
            value["distributions"][key] = {
                "events": len(entries), "score_quartiles": quartiles([r["score"] for r in entries]),
                "ordinal_rank_quartiles": quartiles([r["ordinal_rank"] for r in entries]),
                "rank_lower_quartiles": quartiles([r["rank_interval"][0] for r in entries]),
                "rank_upper_quartiles": quartiles([r["rank_interval"][1] for r in entries])}
    return value


def categorized_summary(rows, distributions=True):
    return {"total": relation_summary(rows, distributions), "categories": [
        {"P_relation": p, "alt_status": alt,
         **relation_summary([r for r in rows if r["P_relation"] == p and r["alt_status"] == alt], distributions)}
        for p in P_RELATIONS for alt in ALT_STATUSES]}


def action_flags(action):
    delta = float(action["correct_seconds_delta"])
    stable_delta = int(action["stable_switches_delta"])
    labelled_lost = len(action["labelled_trace"]["lost"])
    timing_lost = len(action["timing_trace"]["lost"])
    preserved = delta >= -EPS and not labelled_lost and not timing_lost
    return {"duration_effect": "increase" if delta > EPS else "decrease" if delta < -EPS else "numerical_zero",
            "stable_effect": "decrease" if stable_delta < 0 else "increase" if stable_delta > 0 else "unchanged",
            "labelled_identities_lost": labelled_lost, "timing_identities_lost": timing_lost,
            "preserved_duration_and_old_identities": bool(preserved),
            "stable_switch_reduction": stable_delta < 0,
            "isolated_strong_criterion": bool(preserved and stable_delta < 0)}


def annotate_record(observed, target_seconds, reference_info, actions):
    document = copy.deepcopy(observed)
    events, runs = document["events"], document["runs"]
    aba_by_index = {row["run_index"]: row for row in document["abas"]}
    if len(aba_by_index) != len(document["abas"]):
        raise ValueError("Duplicate original ABA identity")
    if reference_info["id"] != document["id"]:
        raise ValueError("Reference identity differs")
    if not isinstance(actions, list) or any(action.get("id", document["id"]) != document["id"] for action in actions):
        raise ValueError("Old action belongs to another recording")
    targets = np.asarray(target_seconds, dtype=float)
    if targets.shape != (len(events), 24) or not np.isfinite(targets).all() or np.any(targets < 0):
        raise ValueError("Invalid inherited mixed-cell target array")
    times = np.array([row["time"] for row in events])
    rebuilt = cell_targets(times, document["duration"], reference_info["reference"])
    if not np.allclose(rebuilt, targets, rtol=0, atol=EPS):
        raise ValueError("Inherited targets and original reference cells disagree")
    margin = reference_info["old_joint_metrics"]["stable_margin_seconds"]
    if margin != .1:
        raise ValueError("Original stable-interior definition changed")
    stable = cell_targets(times, document["duration"], reference_info["reference"], margin)
    if np.any(stable > targets + EPS):
        raise ValueError("Stable reference support exceeds full support")
    for j, row in enumerate(events):
        end = times[j + 1] if j + 1 < len(times) else document["duration"]
        if (row["event_index"] != j or row["time"] != times[j] or row["end"] != end
                or abs(row["cell_seconds"] - (end - times[j])) > EPS):
            raise ValueError("Original event cell changed")
        support, inner = float(targets[j].sum()), float(stable[j].sum())
        aa = int(row["a"])
        own, stable_own = float(targets[j, aa]), float(stable[j, aa])
        unsupported = row["cell_seconds"] - support
        if unsupported < -EPS or support - inner < -EPS:
            raise ValueError("Reference partition exceeds the original cell")
        row.update(id=document["id"], dataset=document["dataset"], source_group=document["source_group"],
                   ref_A_seconds=own, ref_nonA_seconds=max(0., support - own),
                   reference_support_seconds=support, unsupported_seconds=max(0., unsupported),
                   stable_A_seconds=stable_own, stable_nonA_seconds=max(0., inner - stable_own),
                   stable_support_seconds=inner, nonstable_supported_seconds=max(0., support - inner),
                   ref_P_seconds=float(targets[j, row["b"]]),
                   ref_alternate_seconds=float(targets[j, row["z"]]) if row["z"] is not None else None,
                   zero_support=support == 0, mixed_cell=int(np.count_nonzero(targets[j])) > 1)
    previous_hi = 0
    for k, run in enumerate(runs):
        if (run["run_index"] != k or run["lo"] != previous_hi
                or not 0 <= run["lo"] < run["hi"] <= len(events)):
            raise ValueError("Invalid unique run indices")
        members = events[run["lo"]:run["hi"]]
        if any(row["run_index"] != k or row["a"] != run["state"] for row in members):
            raise ValueError("Original event-to-run identity differs")
        if (run["start"] != members[0]["time"] or run["end"] != members[-1]["end"]
                or run["label"] != LABELS[run["state"]]):
            raise ValueError("Original run bounds or label differ")
        previous_hi = run["hi"]
        run["views"] = {view: categorized_summary(members if view == "all" else [r for r in members if r["core"]])
                        for view in ("all", "core")}
    if previous_hi != len(events):
        raise ValueError("Original runs do not cover all native events")
    cases, seen = [], set()
    for action in actions:
        if action["method"] != "full_state_relabel":
            continue
        k = int(action["run_index"])
        if k in seen or not 0 < k < len(runs) - 1:
            raise ValueError("Duplicate or invalid old full-state action")
        if k not in aba_by_index or not aba_by_index[k]["eligible"]:
            raise ValueError("Old full-state action lacks its original eligible ABA")
        if "operation" in aba_by_index[k] and action["operation"] != aba_by_index[k]["operation"]:
            raise ValueError("Old full-state branch differs from its original observable")
        seen.add(k)
        left, middle, right = runs[k - 1:k + 2]
        if (left["state"] != right["state"] or left["state"] == middle["state"]
                or abs(action["start"] - middle["start"]) > EPS
                or abs(action["end"] - middle["end"]) > EPS
                or action["a"] != left["label"] or action["b"] != middle["label"]):
            raise ValueError("Old action is not the same original ABA")
        cases.append({"id": document["id"], "dataset": document["dataset"],
                      "population": document["population"], "source_group": document["source_group"],
                      "in_primary_natural_scope": document["in_primary_natural_scope"],
                      "run_index": k, "operation": action["operation"],
                      "action_id_binding": "row_and_record_file" if "id" in action else "record_file",
                      "original_action": copy.deepcopy(action), "flags": action_flags(action),
                      "other_branch_actions": [copy.deepcopy(a) for a in actions if a["run_index"] == k and a["method"] != "full_state_relabel"],
                      "roles": {name: {"run_index": run["run_index"], "state": run["state"],
                                       "start": run["start"], "end": run["end"], "views": run["views"]}
                                for name, run in (("left", left), ("middle", middle), ("right", right))}})
    document["actions"] = cases
    document["legacy_actions"] = copy.deepcopy(actions)
    document["stable_margin_seconds"] = margin
    document["old_joint_metrics"] = copy.deepcopy(reference_info["old_joint_metrics"])
    return document


def summarize(documents):
    natural = [doc for doc in documents if doc["in_primary_natural_scope"]]
    inventory, rows, group_rows, role_rows = [], [], [], []
    for dataset in sorted({doc["dataset"] for doc in natural}):
        docs = [doc for doc in natural if doc["dataset"] == dataset]
        all_events = [row for doc in docs for row in doc["events"]]
        for view in ("all", "core"):
            data = all_events if view == "all" else [r for r in all_events if r["core"]]
            anchors = [r for r in data if r["is_anchor"]]
            middles = [r for r in data if r["is_middle"]]
            inventory.append({"dataset": dataset, "view": view, "records_in_inventory": len(docs),
                              "source_groups_in_inventory": len({doc["source_group"] for doc in docs}),
                              "native_runs": sum(len(doc["runs"]) for doc in docs),
                              "native_ABAs": sum(len(doc["abas"]) for doc in docs),
                              "eligible_ABAs": sum(bool(a["eligible"]) for doc in docs for a in doc["abas"]),
                              "observed_events": len(data), "anchor_events": len(anchors),
                              "middle_events": len(middles), "both_role_events": sum(r["is_anchor"] and r["is_middle"] for r in data),
                              "anchor_runs": len({(r["id"], r["run_index"]) for r in anchors}),
                              "middle_runs": len({(r["id"], r["run_index"]) for r in middles}),
                              "all_events": relation_summary(data, False)})
            for role, members in (("anchor", anchors), ("middle", middles)):
                for p in P_RELATIONS:
                    for alt in ALT_STATUSES:
                        selected = [r for r in members if r["P_relation"] == p and r["alt_status"] == alt]
                        rows.append({"dataset": dataset, "view": view, "role": role,
                                     "P_relation": p, "alt_status": alt, **relation_summary(selected)})
                for group in sorted({doc["source_group"] for doc in docs}):
                    selected = [r for r in members if r["source_group"] == group]
                    group_rows.append({"dataset": dataset, "view": view, "role": role, "source_group": group,
                                       **categorized_summary(selected, False)})
        for doc in docs:
            for aba in doc["abas"]:
                k = aba["run_index"]
                for role, run_index in (("left", k - 1), ("middle", k), ("right", k + 1)):
                    run = doc["runs"][run_index]
                    for view in ("all", "core"):
                        role_rows.append({"id": doc["id"], "dataset": dataset, "source_group": doc["source_group"],
                                          "ABA_center_run_index": k, "eligible": aba["eligible"], "role": role,
                                          "run_index": run_index, "view": view,
                                          **run["views"][view]["total"]})
    actions = [action for doc in documents for action in doc["actions"]]
    action_inventory = [{"dataset": dataset, "operation": operation, "cases": len(group),
                         "duration_effects": dict(Counter(a["flags"]["duration_effect"] for a in group)),
                         "stable_effects": dict(Counter(a["flags"]["stable_effect"] for a in group)),
                         "cases_losing_labelled_identities": sum(a["flags"]["labelled_identities_lost"] > 0 for a in group),
                         "cases_losing_timing_identities": sum(a["flags"]["timing_identities_lost"] > 0 for a in group),
                         "isolated_strong_criterion_cases": sum(a["flags"]["isolated_strong_criterion"] for a in group)}
                        for dataset in sorted({a["dataset"] for a in actions})
                        for operation in sorted({a["operation"] for a in actions if a["dataset"] == dataset})
                        if (group := [a for a in actions if a["dataset"] == dataset and a["operation"] == operation])]
    return {"inventory": inventory, "rows": rows, "group_rows": group_rows, "aba_role_rows": role_rows,
            "action_rows": actions, "action_inventory": action_inventory,
            "supplementary_records": [{"id": doc["id"], "events": len(doc["events"]), "runs": len(doc["runs"]),
                                        "ABAs": len(doc["abas"]), "actions": len(doc["actions"])}
                                      for doc in documents if not doc["in_primary_natural_scope"]],
            "scope": "Natural anchor and middle tables each use unique events; their memberships overlap. ABA roles repeat shared runs. Old isolated action outcomes are unchanged; no new prediction or veto is evaluated."}


def annotate(study=STUDY):
    from overlap_anchor_observe import completed_observations
    started = time.perf_counter()
    study = Path(study).resolve()
    manifest, marker = completed_observations(study)
    frozen_inputs = read(study / "freeze.json")["inputs"]
    for record in manifest["records"]:
        for key in ("target", "reference", "old_isolated_actions"):
            name = record[key]
            if name not in frozen_inputs or digest(ROOT / name) != frozen_inputs[name]:
                raise ValueError(f"Unbound or changed annotation input: {name}")
    folder = study / "annotations"
    folder.mkdir()
    validated_seconds = time.perf_counter() - started
    documents, costs, cache, artifacts = [], [], {}, []
    for record in manifest["records"]:
        tick = time.perf_counter()
        observed = read(study / "observations" / (record["id"] + ".json"))
        if observed["id"] != record["id"] or len(observed["events"]) != record["event_count"]:
            raise ValueError("Observation inventory changed")
        with np.load(ROOT / record["target"], allow_pickle=False) as data:
            target = data["target_seconds"]
        reference = read(ROOT / record["reference"])
        name = record["old_isolated_actions"]
        if name not in cache:
            cache[name] = read(ROOT / name)
        old = cache[name]
        document = annotate_record(observed, target, reference, old)
        path = folder / (record["id"] + ".json")
        save(path, document)
        artifacts.append(path)
        documents.append(document)
        costs.append({"id": record["id"], "seconds_including_io": time.perf_counter() - tick})
    summary = summarize(documents)
    cases = summary["action_rows"]
    case_ids = {(r["id"], r["run_index"]) for r in cases}
    eligible_ids = {(doc["id"], aba["run_index"]) for doc in documents for aba in doc["abas"] if aba["eligible"]}
    if (len(cases) != 37 or len(case_ids) != 37 or case_ids != eligible_ids
            or sum(r["in_primary_natural_scope"] for r in cases) != 36 or len(summary["rows"]) != 64):
        raise ValueError("The complete inherited action chain or primary table inventory differs")
    save(folder / "summaries.json", summary)
    artifacts.append(folder / "summaries.json")
    tick = time.perf_counter()
    frozen = read(study / "freeze.json")
    for mapping in (frozen["inputs"], frozen["sources"]):
        for name, expected in mapping.items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Frozen bytes changed during annotation: {name}")
    post_validation_seconds = time.perf_counter() - tick
    save(study / "annotation_complete.json", {"records": len(documents),
         "events": sum(len(doc["events"]) for doc in documents), "natural_records": 418,
         "natural_events": sum(len(doc["events"]) for doc in documents if doc["in_primary_natural_scope"]),
         "old_full_state_cases": 37, "primary_rows": 64,
         "freeze_sha256": digest(study / "freeze.json"),
         "observations_complete_sha256": digest(study / "observations_complete.json"),
         "artifacts": {relative(path): digest(path) for path in artifacts}, "costs": costs,
         "pre_validation_seconds_nested": validated_seconds,
         "post_validation_seconds_nested": post_validation_seconds,
         "wall_seconds": time.perf_counter() - started,
         "new_prediction_paths": False, "learner_fitted": False, "veto_evaluated": False})
    print(json.dumps({"records": len(documents), "old_full_state_cases": len(cases), "primary_rows": len(summary["rows"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    args = parser.parse_args()
    annotate(args.study)


if __name__ == "__main__":
    main()
