"""Independent audit of a completed grouped calibration study; never refit.

Reuses only general helpers from an earlier independent audit and the inherited
interval evaluator. The producer's loss, prediction and aggregation functions
are not imported. Per-model training exclusion is checked explicitly; global
reference blindness is neither required nor claimed for cross-fitting.
"""
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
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
sys.path[:0] = [str(ROOT), str(HERE)]
import anchor_temporal_audit as independent
from chordrec.run import read_intervals
from chordrec.model import LABELS
from chordrec.strum_metrics import evaluate_intervals

STUDY = ROOT / "results/whole_change/grouped_identity"
OUT = ROOT / "results/whole_change/grouped_identity_audit"
METHODS = ("E_only", "P_only", "E_plus_P")
ACTIVE = {"E_only": [0], "P_only": [1], "E_plus_P": [0, 1]}
FIELDS = ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches", "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count")
require, compare, array_compare = independent.require, independent.compare, independent.array_compare
read, track, sha, rel = independent.read, independent.track, independent.sha, independent.rel


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def ratio(a, b):
    return float(a / b) if b > 0 else None


def intervals(times, path, duration):
    if not len(times):
        return [(0., float(duration), "N")]
    runs = independent.structure(times, path, duration)["runs"]
    return ([(0., float(times[0]), "N")] if times[0] > 0 else []) + [(r["start"], r["end"], r["label"]) for r in runs]


def targets(times, reference, duration):
    ends = [*times[1:], duration]
    result = np.zeros((len(times), 24))
    for j, (start, end) in enumerate(zip(times, ends)):
        for a, b, label in reference:
            result[j, LABELS.index(label)] += max(0., min(end, b) - max(start, a))
    prefix = float(times[0]) if len(times) else duration
    prefix_support = sum(max(0., min(prefix, b) - max(0., a)) for a, b, _ in reference)
    full = sum(b - a for a, b, _ in reference)
    require(abs(result.sum() + prefix_support - full) <= 1e-9, "complete event/prefix reference partition")
    return result, dict(event_support_seconds=float(result.sum()), prefix_seconds=prefix,
                        prefix_support_seconds=prefix_support, full_support_seconds=full,
                        zero_support_cells=int(np.sum(result.sum(axis=1) == 0)),
                        mixed_cells=int(np.sum(np.sum(result > 0, axis=1) > 1)))


def probabilities(e, p, beta):
    logits = beta[0] * e + beta[1] * p
    # Independent stable reduction, rather than scipy.special.logsumexp.
    maximum = np.max(logits, axis=1, keepdims=True)
    normalizer = maximum + np.log(np.sum(np.exp(logits - maximum), axis=1, keepdims=True))
    logp = logits - normalizer
    path = np.argmax(logits, axis=1)
    ties = np.sum(logits == maximum, axis=1)
    return path, logp, ties


def traces(original, current, prefix):
    def identity(row):
        return (row["reference_time"], row["before"], row["after"]) if prefix == "change" else (row["reference_time"],)
    old = {identity(r): r for r in original[prefix + "_pairs"]}
    new = {identity(r): r for r in current[prefix + "_pairs"]}
    common = sorted(old.keys() & new.keys())
    return dict(original_count=len(old), retained_count=len(common),
                lost=[old[k] for k in sorted(old.keys() - new.keys())],
                new=[new[k] for k in sorted(new.keys() - old.keys())],
                reassigned=[dict(original=old[k], edited=new[k]) for k in common if old[k]["prediction_time"] != new[k]["prediction_time"]],
                previous_matches=[{**old[k], "reference_still_matched": k in new,
                                   "new_prediction_time": new[k]["prediction_time"] if k in new else None} for k in sorted(old)])


def metric_difference(original, current):
    labelled, timing = traces(original, current, "change"), traces(original, current, "boundary")
    return dict(correct_seconds_delta=current["correct_seconds"] - original["correct_seconds"],
                stable_switches_delta=current["stable_switches"] - original["stable_switches"],
                labelled_matches_delta=current["change_matches"] - original["change_matches"],
                timing_matches_delta=current["boundary_matches"] - original["boundary_matches"],
                labelled_trace=labelled, timing_trace=timing,
                duration_preserved=current["correct_seconds"] >= original["correct_seconds"] - 1e-9,
                labelled_identities_preserved=not labelled["lost"], timing_identities_preserved=not timing["lost"])


def aggregate(rows):
    total = {k: sum(r["metrics"][k] for r in rows) for k in FIELDS}
    original = {k: sum(r["original"][k] for r in rows) for k in FIELDS}
    groups = defaultdict(list)
    for row in rows:
        groups[row["evaluation_group"]].append(row)
    group_rows = []
    for group, members in sorted(groups.items()):
        support = sum(r["event_support_seconds"] for r in members)
        nll = None if members[0]["ce_numerator"] is None else sum(r["ce_numerator"] for r in members)
        group_rows.append(dict(group=group, members=[r["id"] for r in members], event_support_seconds=support,
            ce_numerator=nll, ce=ratio(nll, support) if nll is not None else None,
            event_supported_accuracy=ratio(sum(r["event_correct_seconds"] for r in members), support),
            duration_accuracy=ratio(sum(r["metrics"]["correct_seconds"] for r in members), sum(r["metrics"]["scoreable_seconds"] for r in members))))
    means = {}
    for name in ("ce", "event_supported_accuracy", "duration_accuracy"):
        values = [g[name] for g in group_rows if g[name] is not None]
        means[name] = float(np.mean(values)) if values else None
    support = sum(r["event_support_seconds"] for r in rows)
    nll = None if rows[0]["ce_numerator"] is None else sum(r["ce_numerator"] for r in rows)
    correct = sum(r["event_correct_seconds"] for r in rows)
    labelled_lost = sum(len(r["labelled_trace"]["lost"]) for r in rows)
    timing_lost = sum(len(r["timing_trace"]["lost"]) for r in rows)
    return dict(records=len(rows), groups=len(groups), group_rows=group_rows,
        zero_full_support_records=sum(r["metrics"]["scoreable_seconds"] == 0 for r in rows),
        zero_event_support_records=sum(r["event_support_seconds"] == 0 for r in rows),
        zero_event_support_groups=sum(g["event_support_seconds"] == 0 for g in group_rows),
        defined_ce_groups=sum(g["ce"] is not None for g in group_rows), group_mean_ce=means["ce"],
        duration_ce=ratio(nll, support) if nll is not None else None, event_support_seconds=support,
        ce_numerator=nll, event_correct_seconds=correct, event_supported_accuracy=ratio(correct, support),
        group_mean_event_supported_accuracy=means["event_supported_accuracy"], group_mean_duration_accuracy=means["duration_accuracy"],
        prefix_seconds=sum(r["prefix_seconds"] for r in rows), prefix_support_seconds=sum(r["prefix_support_seconds"] for r in rows),
        duration_accuracy=ratio(total["correct_seconds"], total["scoreable_seconds"]), **total, original=original,
        labelled_identity_lost=labelled_lost, timing_identity_lost=timing_lost,
        **{f"{kind}_identity_{action}": sum(len(r[f"{kind}_trace"][action]) for r in rows) for kind in ("labelled", "timing") for action in ("new", "reassigned")},
        files_losing_labelled_identities=[r["id"] for r in rows if r["labelled_trace"]["lost"]],
        files_losing_timing_identities=[r["id"] for r in rows if r["timing_trace"]["lost"]],
        correct_seconds_delta=total["correct_seconds"] - original["correct_seconds"],
        stable_switches_delta=total["stable_switches"] - original["stable_switches"],
        strong_output_criterion=bool(total["scoreable_seconds"] > 0 and total["stable_switches"] < original["stable_switches"]
            and total["correct_seconds"] >= original["correct_seconds"] - 1e-9 and not labelled_lost and not timing_lost))


def timer(stage):
    path = ROOT / f"results/whole_change/grouped_identity_{stage}_process_time.txt"
    track(path)
    text = path.read_text()
    result = {"path": rel(path)}
    for field, expression in dict(user_seconds=r"User time \(seconds\)", system_seconds=r"System time \(seconds\)",
            wall_seconds=r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\)", peak_rss_kib=r"Maximum resident set size \(kbytes\)", exit_status=r"Exit status").items():
        matches = re.findall(r"^\s*" + expression + r":\s*(\S+)\s*$", text, re.MULTILINE)
        require(len(matches) == 1, f"one GNU timer field:{stage}:{field}")
        result[field] = sum(float(v) * 60 ** i for i, v in enumerate(reversed(matches[0].split(":"))))
        require(np.isfinite(result[field]) and result[field] >= 0, f"finite timer:{stage}")
    require(result["exit_status"] == 0 and f"grouped_identity.py {stage}" in text, f"successful stage timer:{stage}")
    return result


def audit():
    frozen, manifest = read(STUDY / "freeze.json"), read(STUDY / "manifest.json")
    completed, evaluated = read(STUDY / "prediction_complete.json"), read(STUDY / "evaluation_complete.json")
    freeze_sha = sha(STUDY / "freeze.json")
    for marker in (completed, evaluated):
        require(marker["status"] == "complete" and marker["freeze_sha256"] == freeze_sha, "complete frozen stages")
    require(completed["heldout_evaluation_performed"] is False, "metrics follow complete predictions")
    require(evaluated["prediction_complete_sha256"] == sha(STUDY / "prediction_complete.json"), "evaluation/prediction binding")
    require(not (STUDY / "fit_failure.json").exists(), "no failed fit can be treated as a completed successful study")
    for mapping in (frozen["sources"], frozen["inputs"]):
        for name, expected in mapping.items():
            track(ROOT / name, expected)
    for name, expected in frozen["sources"].items():
        track(STUDY / "source_snapshot" / name, expected)
    for name, expected in frozen["versions"].items():
        require(importlib.metadata.version(name) == expected, f"version:{name}")
    for directories, marker in ((("fits", "predictions"), completed), (("evaluation",), evaluated)):
        actual = {rel(p) for directory in directories for p in (STUDY / directory).rglob("*") if p.is_file()}
        require(actual == set(marker["artifacts"]), f"complete artifact inventory:{directories}")
        for name, expected in marker["artifacts"].items():
            track(ROOT / name, expected)
    records = {r["id"]: r for r in manifest["records"]}
    require(len(records) == len(manifest["records"]) == 1122, "unique 1122 records")
    require(Counter(r["dataset"] for r in records.values()) == {"klangio": 162, "idmt": 256, "constructed": 704}, "fixed material populations")
    origins = {r["id"]: r for r in read(ROOT / "results/whole_change/anchor_temporal/manifest.json")["records"]}
    require(records.keys() == origins.keys(), "original material coverage")
    groups = defaultdict(list)
    data, total_events, zero_records = {}, 0, 0
    for ident, record in records.items():
        fields = ("dataset", "population", "source_group", "channel", "piece_id", "tempo", "duration", "evidence", "evidence_sha256", "audio_sha256")
        compare({k: record[k] for k in fields}, {k: origins[ident][k] for k in fields}, f"original metadata:{ident}")
        if record["dataset"] != "constructed":
            group = record["dataset"] + ":" + record["source_group"]
            require(record["fit_group"] == group and record["role"] == "real_oof", f"canonical group:{ident}")
            groups[group].append(ident)
        else:
            require(record["fit_group"] is None and record["fold"] is None and record["role"] == "constructed_mechanism", f"control role:{ident}")
        with np.load(ROOT / record["evidence"], allow_pickle=False) as z:
            times, e, p, original = z["times"].astype(float), z["neural"].astype(float), z["projection"].astype(float), z["path_joint_model"]
        require(np.array_equal(original, np.argmax(e, axis=1)), f"saved argmax:{ident}")
        source = read(ROOT / record["annotation"])
        ref_file = read(ROOT / record["reference"])
        reference = source["reference_attachment"]["normalized_reference"]
        compare(ref_file["reference"], reference, f"prepared reference:{ident}")
        old_joint = next(r for r in source["old_method_metrics_and_identity_traces"] if r["method"] == "joint_model")
        compare(ref_file["old_joint_metrics"], old_joint, f"prior metric copy:{ident}")
        target, support = targets(times, reference, record["duration"])
        with np.load(ROOT / record["target"], allow_pickle=False) as z:
            array_compare(z["target_seconds"], target, f"target_overlap:{ident}")
        compare({k: record[k] for k in support}, support, f"target support:{ident}")
        require(record["event_count"] == len(times), f"event count:{ident}")
        data[ident] = dict(times=times, E=e, P=p, original=original, target=target, reference=reference, old_joint=old_joint, **support)
        total_events += len(times)
        zero_records += int(support["full_support_seconds"] == 0)
    require(total_events == 43052 and zero_records == 26 and len(groups) == 145, "complete events/zero support/groups")
    canonical_groups = {g["group"]: g for g in manifest["groups"]}
    require(canonical_groups.keys() == groups.keys(), "all canonical groups")
    expected_group_order = []
    for dataset, expected_count in (("klangio", 81), ("idmt", 64)):
        ordered = sorted((g for g in groups if g.startswith(dataset + ":")), key=lambda g: (hashlib.sha256(("20261208|" + g).encode("utf-8")).hexdigest(), g))
        require(len(ordered) == expected_count, f"dataset groups:{dataset}")
        for index, group in enumerate(ordered):
            members = groups[group]
            member_records = [records[i] for i in members]
            require(len(members) == (2 if dataset == "klangio" else 4), f"all related versions:{group}")
            if dataset == "klangio":
                require({r["channel"] for r in member_records} == {"phone", "line"}, f"paired channels:{group}")
            else:
                require({(r["channel"], r["tempo"]) for r in member_records} == {(c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}, f"piece instruments/tempi:{group}")
            require(all(records[i]["fold"] == index % 5 for i in members), f"fixed fold:{group}")
            expected_group_order.append(dict(group=group, dataset=dataset, fold=index % 5,
                assignment_sha256=hashlib.sha256(("20261208|" + group).encode("utf-8")).hexdigest(), members=sorted(members),
                event_support_seconds=sum(data[i]["event_support_seconds"] for i in sorted(members)),
                prefix_support_seconds=sum(data[i]["prefix_support_seconds"] for i in sorted(members))))
    compare(manifest["groups"], expected_group_order, "label-independent fold assignment", atol=1e-9)
    construction = {r["id"]: r for r in read(ROOT / "docs/research/whole_change_2026-12-06/controlled_protocol.json")["clips"]}
    controls = [r for r in records.values() if r["dataset"] == "constructed"]
    for record in controls:
        clip = construction[record["id"]]
        compare({k: record[k] for k in ("construction_pair", "fingering_group", "construction_sources")},
                dict(construction_pair=clip["pair_id"], fingering_group=clip["cross_instrument_group"], construction_sources=sorted({clip["anchor_source"], clip["other_source"]})), f"source dependency:{record['id']}")
    require(len({r["fingering_group"] for r in controls}) == 22 and len({s for r in controls for s in r["construction_sources"]}) == 88, "all construction dependencies")
    expected_fits = {rel(STUDY / "fits" / f"{fold}_{method}.json") for fold in (0, 1, 2, 3, 4, "all_real") for method in METHODS}
    require(len(completed["fits"]) == 18 and set(completed["fits"]) == expected_fits, "all 18 fits")
    fits, fit_checks = {}, []
    for name in completed["fits"]:
        fit = read(ROOT / name)
        fold, method = fit["fold"], fit["method"]
        require(name == rel(STUDY / "fits" / f"{fold}_{method}.json"), "fit identity")
        heldout = {g for g, row in canonical_groups.items() if row["fold"] == fold} if fold != "all_real" else set()
        train = set(groups) - heldout
        ids = {i for g in train for i in groups[g]}
        prediction_ids = {r["id"] for r in controls} if fold == "all_real" else {i for g in heldout for i in groups[g]}
        require(set(fit["training_groups"]) == train and set(fit["heldout_groups"]) == heldout and not train & heldout, f"training exclusion:{name}")
        require(len(fit["training_record_ids"]) == len(ids) and set(fit["training_record_ids"]) == ids, f"training member coverage:{name}")
        require(len(fit["prediction_record_ids"]) == len(prediction_ids) and set(fit["prediction_record_ids"]) == prediction_ids, f"prediction member coverage:{name}")
        compare(fit["training_target_hashes"], {records[i]["target"]: frozen["inputs"][records[i]["target"]] for i in ids}, f"training target binding:{name}")
        compare(fit["group_denominators"], {g: canonical_groups[g]["event_support_seconds"] for g in train}, f"training denominators:{name}")
        require(not any(records[i]["dataset"] == "constructed" for i in ids), "controls never train")
        beta = np.asarray(fit["beta"], float)
        active = ACTIVE[method]
        require(beta.shape == (2,) and np.isfinite(beta).all() and np.all(beta >= 0), f"valid coefficients:{name}")
        require(all(beta[k] == 0 for k in set((0, 1)) - set(active)), f"inactive coefficients:{name}")
        gradient = np.full(2, beta.sum())
        ce, weight_total = 0., 0.
        for ident in fit["training_record_ids"]:
            item = data[ident]
            denominator = canonical_groups[records[ident]["fit_group"]]["event_support_seconds"]
            if not denominator:
                require(not np.any(item["target"]), "zero group has zero targets")
                continue
            w = item["target"] / denominator
            _, logp, _ = probabilities(item["E"], item["P"], beta)
            ce -= float(np.sum(w * logp))
            residual = np.exp(logp) * w.sum(axis=1, keepdims=True) - w
            gradient += np.asarray([np.sum(residual * item[key]) for key in ("E", "P")])
            weight_total += float(w.sum())
        positive = sum(canonical_groups[g]["event_support_seconds"] > 0 for g in train)
        require(abs(weight_total - positive) <= 1e-9, f"each supported group weight one:{name}")
        penalty = .5 * float(beta.sum() ** 2)
        projected = float(np.max(np.abs(beta[active] - np.maximum(0., beta[active] - gradient[active]))))
        compare(fit["data_loss_sum_groups"], ce, f"group CE objective:{name}", atol=1e-9)
        compare(fit["penalty"], penalty, f"total scale penalty:{name}", atol=1e-12)
        compare(fit["objective"], ce + penalty, f"complete objective:{name}", atol=1e-9)
        array_compare(fit["gradient_active"], gradient[active], f"analytic_gradient:{name}", atol=1e-9)
        compare(fit["projected_gradient_unit_step_inf"], projected, f"KKT:{name}", atol=1e-9)
        require(projected <= 1e-6 and fit["accepted"] and fit["optimizer_success"] and fit["finite_numerical_result"], f"predeclared numerical acceptance:{name}")
        compare(fit["solver_options"], dict(ftol=1e-12, gtol=1e-8, maxiter=1000), f"fixed solver:{name}")
        compare(fit["initial_active_coefficients"], [1.] * len(active), f"fixed start:{name}")
        require(fit["kkt_acceptance_tolerance"] == 1e-6 and fit["penalty_definition"] == "0.5 * sum(active_beta)**2", f"fixed penalty/acceptance:{name}")
        require(fit["active_features"] == active and fit["positive_support_groups"] == positive and fit["zero_support_groups"] == len(train) - positive, f"fit group counts:{name}")
        fit_checks.append(dict(fold=fold, method=method, training_groups=len(train), positive_groups=positive,
                               objective=ce + penalty, projected_KKT=projected, gradient_active=gradient[active].tolist()))
        fits[name] = fit
    print(json.dumps({"stage": "fits_audited_without_refitting", "fits": len(fits)}), flush=True)
    pred_index = {(r["id"], r["method"]): r for r in completed["records"]}
    expected_index = {(ident, method) for ident in records for method in METHODS}
    require(len(pred_index) == len(completed["records"]) == 3366 and pred_index.keys() == expected_index, "all 3366 model predictions")
    all_rows = read(STUDY / "evaluation/per_record.json")
    actual_rows = {(r["id"], r["method"]): r for r in all_rows}
    require(len(actual_rows) == len(all_rows) == 4488 and actual_rows.keys() == {(ident, m) for ident in records for m in ("joint_model", *METHODS)}, "all original and calibrated metric rows")
    for number, (ident, record) in enumerate(records.items(), 1):
        item = data[ident]
        original_intervals = intervals(item["times"], item["original"], record["duration"])
        compare(read_intervals(STUDY / "predictions" / ident / "joint_model.csv"), original_intervals, f"original intervals:{ident}")
        baseline = evaluate_intervals(item["reference"], original_intervals, record["duration"])
        for key in (*FIELDS, "change_pairs", "boundary_pairs"):
            compare(baseline[key], item["old_joint"][key], f"original metric preservation:{ident}:{key}", atol=1e-9)
        locals_expected = []
        for method in ("joint_model", *METHODS):
            if method == "joint_model":
                path, logp, entry, metric = item["original"], None, None, baseline
            else:
                entry = pred_index[ident, method]
                fold = "all_real" if record["dataset"] == "constructed" else record["fold"]
                fit_path = rel(STUDY / "fits" / f"{fold}_{method}.json")
                require(entry["fold"] == fold and entry["fit"] == fit_path and entry["event_count"] == len(item["times"]), f"own excluded-group model:{ident}:{method}")
                require(entry["archive"] == rel(STUDY / "predictions" / ident / f"{method}.npz") and entry["intervals"] == rel(STUDY / "predictions" / ident / f"{method}.csv"), f"prediction ownership:{ident}:{method}")
                beta = np.asarray(fits[fit_path]["beta"])
                path, oracle_logp, ties = probabilities(item["E"], item["P"], beta)
                with np.load(ROOT / entry["archive"], allow_pickle=False) as z:
                    require(np.array_equal(z["times"], item["times"]) and np.array_equal(z["path"], path) and np.array_equal(z["exact_top_counts"], ties), f"full saved argmax/tie path:{ident}:{method}")
                    array_compare(z["log_probabilities"], oracle_logp, f"log_probability:{ident}:{method}")
                    logp = z["log_probabilities"]
                require(entry["tied_events"] == int(np.sum(ties > 1)) and entry["uniform_beta"] == bool(np.all(beta == 0)), f"tie record:{ident}:{method}")
                if method == "E_only" and beta[0] > 0:
                    require(np.array_equal(path, item["original"]), f"positive E-only preserves original labels:{ident}")
                decoded = intervals(item["times"], path, record["duration"])
                compare(read_intervals(ROOT / entry["intervals"]), decoded, f"complete timed labels:{ident}:{method}")
                metric = evaluate_intervals(item["reference"], decoded, record["duration"])
            ce = -float(np.sum(item["target"] * logp)) if logp is not None else None
            event_correct = float(item["target"][np.arange(len(path)), path].sum())
            compare(event_correct, metric["correct_seconds"], f"fixed N-prefix correctness:{ident}:{method}", atol=1e-9)
            identity = {k: record[k] for k in ("id", "dataset", "population", "source_group", "role", "fold", "fit_group", "channel", "piece_id", "tempo")}
            expected = dict(**identity, method=method, evaluation_group=record["fit_group"] or "constructed:" + record["fingering_group"],
                event_count=record["event_count"], event_support_seconds=item["event_support_seconds"], prefix_seconds=item["prefix_seconds"],
                prefix_support_seconds=item["prefix_support_seconds"], prefix_correct_seconds=0., ce_numerator=ce,
                ce=ratio(ce, item["event_support_seconds"]) if ce is not None else None,
                event_correct_seconds=event_correct, event_supported_accuracy=ratio(event_correct, item["event_support_seconds"]),
                prediction=entry, metrics=metric, original=baseline, **metric_difference(baseline, metric))
            compare(actual_rows[ident, method], expected, f"all metrics and original identity traces:{ident}:{method}", atol=1e-9)
            locals_expected.append(expected)
        compare(read(STUDY / "evaluation/records" / f"{ident}.json"), locals_expected, f"local metric copies:{ident}", atol=1e-9)
        if number % 200 == 0:
            print(json.dumps({"stage": "predictions_and_metrics", "records": number}), flush=True)
    expected_groups = defaultdict(list)
    for row in all_rows:
        for key in (("population", row["population"], row["method"]), ("source_group", row["evaluation_group"], row["method"]),
                    (("dataset", row["dataset"], row["method"]) if row["role"] == "real_oof" else ("constructed", "all", row["method"]))):
            expected_groups[key].append(row)
    report = read(STUDY / "evaluation/summaries.json")
    require(len(report["rows"]) == len(expected_groups), "complete grouped summaries")
    for row in report["rows"]:
        key = row["level"], row["name"], row["method"]
        require(key in expected_groups, "unique summary keys")
        compare(row, dict(level=key[0], name=key[1], method=key[2], **aggregate(expected_groups.pop(key))), f"independent summary:{key}", atol=1e-9)
    require(not expected_groups, "no omitted groups")
    contrasts = []
    for dataset in ("klangio", "idmt"):
        pool = {r["method"]: r for r in report["rows"] if r["level"] == "dataset" and r["name"] == dataset}
        delta = {m: pool["E_plus_P"]["group_mean_ce"] - pool[m]["group_mean_ce"] if pool["E_plus_P"]["group_mean_ce"] is not None and pool[m]["group_mean_ce"] is not None else None for m in ("E_only", "P_only")}
        contrasts.append(dict(dataset=dataset, dual_minus_single_group_mean_ce=delta,
            comparison={m: "undefined" if d is None else "lower" if d < -1e-9 else "higher" if d > 1e-9 else "numerically_equal" for m, d in delta.items()},
            dual_better_than_both=all(d is not None and d < -1e-9 for d in delta.values()), numerical_comparison_tolerance=1e-9))
    compare(report["primary_ce_contrasts"], contrasts, "fixed primary dataset contrasts")
    require(evaluated["records"] == 1122 and evaluated["method_rows"] == 4488 and evaluated["zero_full_support_records"] == 26, "evaluation completion counts")
    process = {stage: timer(stage) for stage in ("prepare", "fit_predict", "evaluate")}
    walls = dict(prepare=frozen["internal_seconds_before_freeze_write"], fit_predict=completed["internal_seconds_before_marker_write"], evaluate=evaluated["costs"]["internal_seconds_before_marker_write"])
    for stage in process:
        require(0 < walls[stage] <= process[stage]["wall_seconds"] + .02, f"whole-process containment:{stage}")
    fold_costs = {r["fold"]: r["shared_training_load_seconds"] for r in completed["shared_fold_costs"]}
    require(len(completed["shared_fold_costs"]) == len(fold_costs) == 6 and set(fold_costs) == {0, 1, 2, 3, 4, "all_real"}, "six shared loads, not eighteen")
    for fit in fits.values():
        require(fit["shared_fold_training_load_seconds"] == fold_costs[fit["fold"]], "repeated load metadata agrees")
    training_load = sum(fold_costs.values())
    optimization = sum(f["fit_seconds"] for f in fits.values())
    prediction_phases = {key: sum(r[key] for r in completed["records"]) for key in ("evidence_read_seconds", "prediction_seconds", "output_write_seconds", "output_hash_seconds")}
    phase_cost = training_load + optimization + sum(prediction_phases.values()) + sum(completed[k] for k in ("pre_validation_seconds", "post_validation_seconds", "fit_report_write_seconds", "fit_report_hash_seconds"))
    require(all(v >= 0 for v in [training_load, optimization, *prediction_phases.values()]) and phase_cost <= walls["fit_predict"], "nonoverlapping fit-predict phases")
    eval_phases = {k: v for k, v in evaluated["costs"].items() if k.endswith("_seconds")}
    require(all(v >= 0 for v in eval_phases.values()) and sum(eval_phases.values()) <= walls["evaluate"], "nonoverlapping evaluation phases")
    for name, expected in list(independent.INPUTS.items()):
        require(sha(ROOT / name) == expected, f"changed during audit:{name}")
    return dict(status="passed", freeze_sha256=freeze_sha, records=1122, real_records=418, controls=704, source_groups=145,
                event_cells=total_events, zero_full_support_records=zero_records, fits_checked_without_refitting=fit_checks,
                model_predictions=3366, original_predictions=1122, evaluation_rows=4488, summary_rows=len(report["rows"]),
                maximum_absolute_numeric_differences=dict(independent.MAX), checked=dict(independent.CHECKS),
                unique_input_files=len(independent.INPUTS), primary_contrasts_verified=contrasts,
                diagnostic_process_costs=process, internal_walls=walls,
                fit_predict_nonoverlapping_costs=dict(shared_training_load_once_per_fold=training_load, optimization=optimization,
                    **prediction_phases, total_including_validation_and_fit_reports=phase_cost),
                recorded_failed_fit_artifacts=0, recorded_primary_stage_exit_failures=0,
                scope="All fixed source groups/folds, full-cell soft targets, 18 original fitted objectives/gradients/KKT checks without reoptimization, 3366 model predictions plus 1122 original paths, complete interval metrics/identity traces, all summaries and costs.",
                limits=["Each model excludes its own held-out groups; this is not a global reference-blind pipeline. Every real group trains other folds.",
                        "The inherited interval matcher is intentionally reused; the audit does not adjudicate disputed references.",
                        "No feature extraction, neural inference, optimizer rerun, alternative learner or parameter choice occurred.",
                        "All data remain exposed; constructions remain dependent and do not constitute fresh confirmation."])


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    track(__file__)
    track(independent.__file__)
    try:
        with threadpool_limits(limits=1):
            result = audit()
        result.update(audit_source_sha256=sha(__file__), audit_internal_seconds_before_output=time.perf_counter() - started,
                      audit_peak_rss_kib_before_output=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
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
