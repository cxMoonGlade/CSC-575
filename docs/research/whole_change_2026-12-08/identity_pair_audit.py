"""Independent completed-result audit; no audio extraction or new prediction.

Shared helpers come from the earlier independent audit, never the producer.
Score ranks use the audited original arithmetic; alternate algebra checks its
numeric values without redefining near-ties through a different reduction order.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import importlib.metadata
import itertools
import json
from pathlib import Path
import re
import resource
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import anchor_temporal_audit as independent
from chordrec.model import LABELS, chord_templates
from chordrec.run import read_intervals

STUDY = ROOT / "results/whole_change/identity_pair"
OUT = ROOT / "results/whole_change/identity_pair_audit"
ANCHOR = ROOT / "results/whole_change/anchor_temporal"
EPS = 1e-12
SCORES = ("N", "S", "R", "Q")
CATEGORIES = ("matched_reference_change", "stable_interior", "unmatched_nonstable", "outside_reference")
STAY = np.eye(24, dtype=bool)
require, compare, array_compare = independent.require, independent.compare, independent.array_compare
read, track, sha, rel, quantiles = independent.read, independent.track, independent.sha, independent.rel, independent.quantiles


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def top_and_rank(matrix, target):
    values = sorted(float(x) for x in matrix.flat)
    top = matrix >= values[-1] - EPS
    a, b = float(np.max(matrix[~STAY])), float(np.max(matrix[STAY]))
    summary = dict(maximum=values[-1], maximum_change=a, maximum_stay=b, change_minus_stay=a - b,
                   preference="strict_change" if a > b + EPS else "strict_stay" if b > a + EPS else "tie",
                   top_size=int(top.sum()), top_change_count=int(top[~STAY].sum()), top_stay_count=int(top[STAY].sum()))
    rank = dict(target_score=None, best_rank=None, worst_rank=None, target_in_top=None, unique_correct=None)
    if target is not None:
        value = float(matrix[tuple(target)])
        rank = dict(target_score=value, best_rank=1 + len(values) - bisect_right(values, value + EPS),
                    worst_rank=len(values) - bisect_left(values, value - EPS), target_in_top=bool(top[tuple(target)]),
                    unique_correct=bool(top[tuple(target)] and top.sum() == 1))
    return summary, rank, top


def coverage(ref, start, end, label):
    support = sum(max(0., min(end, b) - max(start, a)) for a, b, _ in ref)
    target = None if label is None else sum(max(0., min(end, b) - max(start, a)) for a, b, c in ref if c == label)
    duration = float(end - start)
    return dict(start=float(start), end=float(end), duration_seconds=duration, target_label=label,
                target_label_seconds=target, target_label_fraction=target / duration if target is not None else None,
                scoreable_seconds=support, scoreable_fraction=support / duration)


def targets(times, path, duration, attached, structure):
    changes = {r["matched_event_edge_index"]: r for r in attached["reference_changes"] if r["matched_event_edge_index"] is not None}
    ref, ends = attached["normalized_reference"], structure["ends"]
    rows = []
    for edge, category in enumerate(attached["edge_categories"]):
        labels, change = [None, None], None
        t = float(times[edge + 1])
        if category == "matched_reference_change":
            change = changes[edge]
            labels = change["reference_id"][1:]
        elif category == "stable_interior":
            matches = [c for a, b, c in ref if a + .1 + 1e-9 < t < b - .1 - 1e-9]
            require(len(matches) == 1, "stable target identity")
            labels = matches * 2
        target = [LABELS.index(c) for c in labels] if labels[0] is not None else None
        joint = [int(path[edge]), int(path[edge + 1])]
        rows.append(dict(edge_index=edge, time=t, reference_category=category, target_pair=target,
             target_labels=labels if target is not None else None, reference_id=change["reference_id"] if change else None,
             original_labelled_identity_matched=change["original_labelled_identity_matched"] if change else None,
             original_timing_identity_matched=change["original_timing_identity_matched"] if change else None,
             joint_pair=joint, joint_labels=[LABELS[c] for c in joint],
             joint_before_matches_target=joint[0] == target[0] if target is not None else None,
             joint_after_matches_target=joint[1] == target[1] if target is not None else None,
             original_edge_type="internal" if joint[0] == joint[1] else "run_boundary",
             before_run_index=structure["cell_run_index"][edge], after_run_index=structure["cell_run_index"][edge + 1],
             left_cell=coverage(ref, times[edge], ends[edge], labels[0]),
             right_cell=coverage(ref, times[edge + 1], ends[edge + 1], labels[1])))
    return rows


def comparison(scores, baseline, known):
    q, b = scores["Q"], scores[baseline]
    return dict(best_rank_delta=q["best_rank"] - b["best_rank"] if known else None,
                worst_rank_delta=q["worst_rank"] - b["worst_rank"] if known else None,
                Q_in_top=q["target_in_top"], other_in_top=b["target_in_top"],
                Q_unique=q["unique_correct"], other_unique=b["unique_correct"],
                top_size_delta=q["top_size"] - b["top_size"], preference_transition=b["preference"] + "_to_" + q["preference"])


def summary(keys, values):
    known = [v for v in values if v["target_pair"] is not None]
    result = dict(zip(("scope", "population", "group", "original_edge_type", "reference_category"), keys))
    result.update(total=len(values), target_known=len(known), target_missing=len(values) - len(known), scores={}, comparisons={})
    for name in SCORES:
        all_scores, targeted = [r["scores"][name] for r in values], [r["scores"][name] for r in known]
        hits = sum(v["target_in_top"] for v in targeted)
        unique = sum(v["unique_correct"] for v in targeted)
        result["scores"][name] = dict(top_set_coverage_count=hits, unique_correct_count=unique,
            ambiguous_correct_count=hits - unique, excluded_target_count=len(known) - hits,
            top_set_coverage_fraction=hits / len(known) if known else None,
            unique_correct_fraction=unique / len(known) if known else None,
            best_rank=quantiles([v["best_rank"] for v in all_scores]), worst_rank=quantiles([v["worst_rank"] for v in all_scores]),
            top_size=quantiles([v["top_size"] for v in all_scores]),
            **{k: sum(v["preference"] == k for v in all_scores) for k in ("strict_change", "strict_stay", "tie")})
    for other in ("R", "S", "N"):
        all_comparisons, compared = [v["comparisons"][other] for v in values], [v["comparisons"][other] for v in known]
        item = {k: quantiles([v[k] for v in all_comparisons]) for k in ("best_rank_delta", "worst_rank_delta", "top_size_delta")}
        item["preference_transitions"] = dict(Counter(v["preference_transition"] for v in all_comparisons))
        for rank in ("best", "worst"):
            differences = [v[f"{rank}_rank_delta"] for v in compared]
            item.update({f"{rank}_improved": sum(x < 0 for x in differences), f"{rank}_unchanged": sum(x == 0 for x in differences), f"{rank}_worsened": sum(x > 0 for x in differences)})
        for q, o, label in ((True, False, "Q_only"), (False, True, "other_only"), (True, True, "both"), (False, False, "neither")):
            item[label + "_top"] = sum(v["Q_in_top"] == q and v["other_in_top"] == o for v in compared)
            item[label + "_unique"] = sum(v["Q_unique"] == q and v["other_unique"] == o for v in compared)
        result["comparisons"][other] = item
    result["cell_coverage"] = {side: {name: quantiles([r[side][name] for r in values])
        for name in ("target_label_seconds", "target_label_fraction", "scoreable_seconds", "scoreable_fraction")}
        for side in ("left_cell", "right_cell")}
    result["joint_before_matches_target"] = dict(correct=sum(r["joint_before_matches_target"] for r in known), wrong=sum(not r["joint_before_matches_target"] for r in known))
    return result


def process_time(stage):
    path = ROOT / f"results/whole_change/identity_pair_{stage}_process_time.txt"
    track(path)
    text = path.read_text()
    patterns = dict(user_seconds=r"User time \(seconds\)", system_seconds=r"System time \(seconds\)",
                    peak_rss_kib=r"Maximum resident set size \(kbytes\)", exit_status=r"Exit status",
                    wall_seconds=r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\)")
    result = {"path": rel(path)}
    for name, pattern in patterns.items():
        matches = re.findall(r"^\s*" + pattern + r":\s*(\S+)\s*$", text, re.MULTILINE)
        require(len(matches) == 1, f"unique timer:{stage}:{name}")
        pieces = matches[0].split(":")
        result[name] = sum(float(p) * 60 ** i for i, p in enumerate(reversed(pieces)))
        require(np.isfinite(result[name]) and result[name] >= 0, f"timer finite:{stage}")
    require(result["exit_status"] == 0 and f"identity_pair_diagnostic.py {stage}" in text, f"complete process timer:{stage}")
    return result


def audit():
    frozen, manifest = read(STUDY / "freeze.json"), read(STUDY / "manifest.json")
    observation, annotation = read(STUDY / "observation_complete.json"), read(STUDY / "annotation_complete.json")
    freeze_hash = sha(STUDY / "freeze.json")
    for marker in (observation, annotation):
        require(marker["status"] == "complete" and marker["freeze_sha256"] == freeze_hash, "complete freeze barrier")
    require(annotation["observation_complete_sha256"] == sha(STUDY / "observation_complete.json"), "complete observation binding")
    require(observation["reference_contents_read"] is False, "observation/reference separation assertion")
    for key in ("sources", "inputs", "evidence_inputs", "annotation_inputs"):
        for name, expected in frozen[key].items():
            track(ROOT / name, expected)
    for name, expected in frozen["sources"].items():
        track(STUDY / "source_snapshot" / name, expected)
    for name, version in frozen["versions"].items():
        require(importlib.metadata.version(name) == version, f"package:{name}")
    for directory, marker in (("observations", observation), ("annotations", annotation)):
        require({rel(p) for p in (STUDY / directory).rglob("*") if p.is_file()} == set(marker["artifacts"]), f"complete artifact inventory:{directory}")
        for name, expected in marker["artifacts"].items():
            track(ROOT / name, expected)
    records = {r["id"]: r for r in manifest["records"]}
    index = {r["id"]: r for r in observation["records"]}
    require(len(records) == len(manifest["records"]) == len(index) == len(observation["records"]) == 1122 and records.keys() == index.keys(), "unique all records")
    origin = read(ANCHOR / "manifest.json")
    evaluations = {r["id"]: r for r in origin["evaluation_records"]}
    original_records = {r["id"]: r for r in origin["records"]}
    require(records.keys() == original_records.keys(), "entire original inventory")
    for ident, record in records.items():
        compare({k: record[k] for k in ("population", "source_group", "dataset", "channel", "piece_id", "tempo", "construction_source_pair", "duration", "evidence", "evidence_sha256")},
                {k: original_records[ident][k] for k in ("population", "source_group", "dataset", "channel", "piece_id", "tempo", "construction_source_pair", "duration", "evidence", "evidence_sha256")}, f"record origin:{ident}")
    tg = read(STUDY / "template_geometry.json")
    t = chord_templates()
    difference = t[None, :, :] - t[:, None, :]
    norms = np.asarray(tg["squared_norms"], float)
    array_compare(norms, np.sum(difference ** 2, axis=-1), "template_squared_norm")
    compare(tg["labels"], list(LABELS[:24]), "label order")
    require(tg["epsilon"] == EPS and len(tg["groups"]) == 505, "fixed aliases/tolerance")
    integer_differences = np.rint(difference * np.sqrt(3)).astype(int)
    aliases = defaultdict(list)
    for a in range(24):
        for b in range(24):
            aliases[tuple(integer_differences[a, b])].append((a, b))
    for group in tg["groups"]:
        compare(group["pairs"], aliases[tuple(group["integer_incidence_difference"])], "exact structural alias group")
        for a, b in group["pairs"]:
            require(tg["pair_to_group"][a][b] == group["group_id"], "pair/group map")
    left_inverse = np.linalg.solve(t.T @ t, t.T)
    array_compare(left_inverse @ t, np.eye(12), "template_left_inverse")
    groups, all_counts = {}, Counter(records=len(records))
    category_counts, action_counts = Counter(), Counter()
    zero_support = known = old_actions = 0
    print(json.dumps({"stage": "hashes", "unique_files": len(independent.INPUTS)}), flush=True)
    for number, (ident, record) in enumerate(records.items(), 1):
        source = index[ident]
        require(source["events"] == record["event_count"] and source["edges"] == max(0, record["event_count"] - 1), f"index counts:{ident}")
        for key, filename in (("archive", "evidence.npz"), ("metadata", "edges.json")):
            require(source[key] == rel(STUDY / "observations" / ident / filename) and source[key] in observation["artifacts"], f"own artifacts:{ident}")
        with np.load(ROOT / source["archive"], allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        with np.load(ROOT / record["evidence"], allow_pickle=False) as z:
            for own, prior in (("times", "times"), ("neural", "neural"), ("projection", "projection"), ("path", "path_joint_model")):
                require(np.array_equal(arrays[own], z[prior]), f"exact original inputs:{ident}:{own}")
        times, path, neural, projection = (arrays[k] for k in ("times", "path", "neural", "projection"))
        n = max(0, len(times) - 1)
        require(arrays["top_masks"].shape == (4, n, 24, 24) and arrays["top_masks"].dtype == bool, f"all top masks:{ident}")
        require(np.array_equal(arrays["delta"], np.diff(projection, axis=0)), f"saved delta:{ident}")
        require(np.array_equal(path, np.argmax(neural, axis=1)), f"original argmax:{ident}")
        all_counts.update(events=len(times), edges=n)
        structure = independent.structure(times, path, record["duration"])
        annotated = read(STUDY / "annotations/records" / f"{ident}.json")
        observed = read(ROOT / source["metadata"])
        old = read(ROOT / record["annotation"])
        evaluation = evaluations[ident]
        track(ROOT / evaluation["reference"])
        reference = read_intervals(ROOT / evaluation["reference"])
        metrics = read(ROOT / evaluation["old_metrics"])["joint_model"]
        attached = independent.reference_attachment(times, structure, reference, record["duration"], metrics)
        compare({k: old["reference_attachment"][k] for k in attached}, attached, f"independent all-edge reference match:{ident}")
        rows = targets(times, path, record["duration"], attached, structure)
        require(len(rows) == len(observed["edges"]) == len(annotated["edges"]) == n, f"all edge rows:{ident}")
        compare(observed["score_order"], list(SCORES), f"score order:{ident}")
        require(observed["reference_contents_read"] is False, f"observation content flag:{ident}")
        delta = arrays["delta"]
        dx = delta @ left_inverse.T
        array_compare(dx @ t.T, delta, f"delta_projection_reconstruction:{ident}")
        canonical = {"N": neural[:-1, :, None] + neural[1:, None, :], "S": projection[:-1, :, None] + projection[1:, None, :]}
        canonical["R"] = np.asarray([np.subtract.outer(d, d).T for d in delta]).reshape(n, 24, 24)
        canonical["Q"] = 2 * canonical["R"] - norms[None, :, :]
        array_compare(canonical["R"], canonical["S"] - canonical["S"].transpose(0, 2, 1), f"R_forward_minus_reverse:{ident}")
        residual_q = -np.sum((dx[:, None, None, :] - difference[None, :, :, :]) ** 2, axis=-1) + np.sum(dx ** 2, axis=-1)[:, None, None]
        array_compare(canonical["Q"], residual_q, f"Q_residual_reconstruction:{ident}")
        spread = {"R": 0., "Q": 0.}
        for pairs in aliases.values():
            a, b = np.asarray(pairs).T
            for name in ("R", "Q"):
                width = float(np.max(np.ptp(canonical[name][:, a, b], axis=1))) if n else 0.
                spread[name] = max(spread[name], width)
                require(width <= EPS, f"structural aliases:{ident}:{name}")
        compare(observed["alias_max_spread"], spread, f"alias spreads:{ident}")
        for name in ("R", "Q"):
            require(np.all(canonical[name][:, STAY] == 0), f"24 exact stay scores:{ident}:{name}")
        for i, row in enumerate(rows):
            row.update(id=ident, population=record["population"], source_group=record["source_group"], scores={})
            expected_observed_scores = {}
            for j, name in enumerate(SCORES):
                obs_summary, joint_rank, mask = top_and_rank(canonical[name][i], row["joint_pair"])
                expected_observed_scores[name] = {**obs_summary, "joint_pair_ranking": joint_rank}
                _, target_rank, _ = top_and_rank(canonical[name][i], row["target_pair"])
                row["scores"][name] = {**expected_observed_scores[name], **target_rank}
                require(np.array_equal(mask, arrays["top_masks"][j, i]), f"complete top set:{ident}:{i}:{name}")
            r = canonical["R"][i][~STAY]
            rcounts = dict(positive=int(np.sum(r > EPS)), negative=int(np.sum(r < -EPS)), numerical_zero=int(np.sum(np.abs(r) <= EPS)))
            require(rcounts["positive"] == rcounts["negative"] and sum(rcounts.values()) == 552, f"relative sign counts:{ident}:{i}")
            expected_observed = {k: row[k] for k in ("edge_index", "time", "joint_pair", "original_edge_type")}
            expected_observed.update(scores=expected_observed_scores, R_offdiagonal_counts=rcounts)
            compare(observed["edges"][i], expected_observed, f"observed scores:{ident}:{i}")
            row["R_offdiagonal_counts"] = rcounts
            row["comparisons"] = {other: comparison(row["scores"], other, row["target_pair"] is not None) for other in ("R", "S", "N")}
            compare(annotated["edges"][i], row, f"annotated scores and targets:{ident}:{i}")
            known += int(row["target_pair"] is not None)
            category_counts[row["reference_category"]] += 1
        for scope, group in (("population", record["population"]), ("record", ident), ("source_group", record["source_group"])):
            for kind, category in itertools.product(("internal", "run_boundary"), CATEGORIES):
                groups.setdefault((scope, record["population"], group, kind, category), [])
            for row in rows:
                groups[scope, record["population"], group, row["original_edge_type"], row["reference_category"]].append(row)
        expected_actions = defaultdict(list)
        retained = ("method", "run_index", "a", "b", "c", "operation", "correct_seconds_delta", "stable_switches_delta", "labelled_matches_delta", "timing_matches_delta", "labelled_identities_preserved", "timing_identities_preserved", "labelled_trace", "timing_trace")
        for action in old["old_isolated_actions"]:
            expected_actions[str(action["run_index"])].append({k: action[k] for k in retained if k in action})
            action_counts[action.get("method", "unspecified")] += 1
        compare(annotated["old_action_cases"], dict(expected_actions), f"all old actions:{ident}")
        compare(annotated["runs"], structure["runs"], f"original runs:{ident}")
        require(annotated["annotation_source"] == record["annotation"] and annotated["annotation_sha256"] == record["annotation_sha256"], f"annotation provenance:{ident}")
        require(annotated["zero_reference_support"] == attached["zero_reference_support"], f"zero support:{ident}")
        zero_support += int(attached["zero_reference_support"])
        old_actions += len(expected_actions)
        if number % 100 == 0:
            print(json.dumps({"stage": "numeric_reference", "files": number}), flush=True)
    compare(dict(all_counts), manifest["counts"], "all original counts")
    compare(observation["counts"], dict(all_counts), "observation counts")
    require(zero_support == 26 and old_actions == 37, "all zero support and 37 prior actions")
    expected_counts = {**dict(all_counts), "target_known": known, "target_missing": all_counts["edges"] - known, "zero_support_records": zero_support, "old_action_cases": old_actions}
    compare(annotation["counts"], expected_counts, "annotation counts")
    summaries = read(STUDY / "annotations/summaries.json")
    require(len(summaries) == len(groups), "all nonempty and empty summary groups")
    fields = ("scope", "population", "group", "original_edge_type", "reference_category")
    for actual in summaries:
        key = tuple(actual[k] for k in fields)
        require(key in groups, "unique summary group")
        compare(actual, summary(key, groups.pop(key)), f"fixed summary:{key}")
    require(not groups, "no omitted summaries")
    timers = {stage: process_time(stage) for stage in ("prepare", "observe", "annotate")}
    walls = dict(prepare=frozen["internal_seconds_before_freeze_write"], observe=observation["internal_seconds_before_marker_write"], annotate=annotation["internal_seconds_before_marker_write"])
    for stage in timers:
        require(0 < walls[stage] <= timers[stage]["wall_seconds"] + .02, f"whole process timer covers stage:{stage}")
    for stage, directory in (("observe", "observations"), ("annotate", "annotations")):
        cost = read(STUDY / directory / "costs.json")
        require(len(cost["records"]) == 1122 and {r["id"] for r in cost["records"]} == records.keys(), f"all record costs:{stage}")
        for r in cost["records"]:
            phases = [v for k, v in r.items() if k.endswith("_seconds")]
            require(all(v >= 0 for v in phases) and sum(phases) <= r["internal_record_seconds_nested"], f"record cost containment:{stage}:{r['id']}")
        phase_sum = sum(r["internal_record_seconds_nested"] for r in cost["records"]) + sum(v for k, v in cost.items() if k.endswith("_seconds"))
        require(phase_sum <= walls[stage], f"stage cost containment:{stage}")
    for name, expected in list(independent.INPUTS.items()):
        require(sha(ROOT / name) == expected, f"input changed during audit:{name}")
    return dict(status="passed", freeze_sha256=freeze_hash, counts=expected_counts, summary_rows=len(summaries),
                reference_edge_categories=dict(category_counts), old_action_rows_by_method=dict(action_counts),
                maximum_absolute_numeric_differences=dict(independent.MAX), checked=dict(independent.CHECKS),
                input_files=len(independent.INPUTS), diagnostic_process_costs=timers, diagnostic_internal_walls=walls,
                scope="All cached original E/P inputs, 576 pairs on all own-grid edges, complete top sets, interval ranks, structural aliases, 24 stay scores, reference matching and pooling coverage, fixed summaries, old actions and costs.",
                independent_algebra="R=S-S^T; delta_m=(T^T T)^(-1)T^T D; Q=-||delta_m-delta_T||^2+||delta_m||^2. Alternate algebra is verified within 1e-12, never substituted to perturb numerical tie definitions.",
                limits=["The inherited central reference matcher is intentionally reused; references are not acoustically readjudicated.",
                        "No FFT, model inference, feature extraction, path decoding or real-data scale selection was performed.",
                        "Input dependency groups and previously documented historical cache boundaries remain unchanged."])


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    track(__file__)
    track(Path(independent.__file__))
    try:
        with threadpool_limits(limits=1):
            result = audit()
        result.update(audit_internal_seconds_before_output=time.perf_counter() - started,
                      audit_source_sha256=sha(__file__), peak_rss_kib_before_output=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save("inputs.json", independent.INPUTS)
        save("run.json", result)
        print(json.dumps(result, sort_keys=True), flush=True)
    except BaseException as error:
        save("inputs_before_failure.json", independent.INPUTS)
        save("failure.json", dict(status="failed", error=repr(error), traceback=traceback.format_exc(),
             elapsed_seconds=time.perf_counter() - started, audit_source_sha256=sha(__file__),
             checked=dict(independent.CHECKS), maximum_absolute_numeric_differences=dict(independent.MAX)))
        raise


if __name__ == "__main__":
    main()
