"""Independently reconstruct completed cross-readouts; never fit or extract features."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
import importlib.util
from pathlib import Path
import resource
import shutil
import time
import traceback

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE_PATH = HERE / "cell_identity_fit_audit.py"
spec = importlib.util.spec_from_file_location("cross_readout_independent_core", CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
require, close, same = core.require, core.close, core.same
relative, path_of = core.relative, core.path_of
DEFAULT = ROOT / "results/whole_change/cell_identity_cross_readout"
OUTPUT = ROOT / "results/whole_change/cell_identity_cross_readout_audit"
METHODS = {"pp": ("point_FC", "point"), "pc": ("point_FC", "cell"),
           "cp": ("cell_FC", "point"), "cc": ("cell_FC", "cell")}
KEYS = {"times", "logits", "log_probabilities", "path", "top_tie_count"}
OPTIONS = {"ftol": 0., "gtol": 1e-6, "maxiter": 1000}


def group_inventory(records, *, production=True):
    grouped = defaultdict(list)
    require(len({r["id"] for r in records}) == len(records), "Repeated record ID")
    for r in records:
        group = r["dataset"] + ":" + r["source_group"]
        require(group == r["fit_group"], "Dataset/source-group namespace")
        grouped[group].append(r["id"])
    if production:
        require(Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Natural file coverage")
        require(Counter(g.split(":")[0] for g in grouped) == {"klangio": 81, "idmt": 64}, "Natural group coverage")
        indexed = {r["id"]: r for r in records}
        for group, ids in grouped.items():
            members = [indexed[i] for i in ids]
            if group.startswith("klangio:"):
                require(len(ids) == 2 and {r["channel"] for r in members} == {"phone", "line"}, "Paired performance membership")
            else:
                require(len(ids) == 4 and {(r["channel"], r["tempo"]) for r in members}
                        == {(c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}, "Piece instrument/tempo membership")
    return {g: sorted(ids) for g, ids in sorted(grouped.items())}


def validate_model(report, arrays, records, group, method):
    groups = group_inventory(records, production=False)
    train = sorted(set(groups) - {group})
    numerical, geometry = report["fit_report"], report["whitener_metadata"]
    training_ids = sorted(r["id"] for r in records if r["fit_group"] != group)
    training_rows = sum(r["event_count"] for r in records if r["fit_group"] != group)
    require(report["heldout_group"] == group and report["method"] == method, "Model ownership")
    require(report["training_groups"] == numerical["training_groups"] == geometry["training_groups"] == train
            and report["training_record_ids"] == training_ids and sorted(report["heldout_record_ids"]) == groups[group]
            and report["training_rows"] == geometry["training_rows"] == training_rows
            and report["heldout_rows"] == sum(r["event_count"] for r in records if r["fit_group"] == group), "Complete held-out group exclusion")
    theta = arrays["theta"]
    gradient = np.asarray(numerical["gradient"], dtype=np.float64)
    require(geometry["feature_dim"] == 780 and theta.shape == (geometry["rank"] + 1, 24)
            and gradient.shape == theta.shape and np.isfinite(theta).all() and np.isfinite(gradient).all(), "Model shape/finite")
    require(np.array_equal(theta, np.asarray(numerical["candidate_theta"]))
            and numerical["accepted"] is True and numerical["optimizer_success"] is True
            and numerical["options"] == OPTIONS and numerical["initialization"] == "zeros"
            and numerical["accept_grad_inf"] == 1e-6 and numerical["grad_inf"] == float(np.max(np.abs(gradient)))
            and numerical["grad_inf"] <= 1e-6, "Original numerical gate")
    model = {name: arrays["whitener_" + name] for name in ("mean", "U", "eigenvalues", "all_eigenvalues")}
    rank = geometry["rank"]
    require(model["mean"].shape == (780,) and model["U"].shape == (780, rank)
            and model["eigenvalues"].shape == (rank,) and model["all_eigenvalues"].shape == (780,)
            and all(np.isfinite(v).all() for v in model.values()), "Saved whitening dimensions")
    require(np.all(np.diff(model["all_eigenvalues"]) >= 0)
            and geometry["tol"] == np.finfo(float).eps * 780 * max(1., float(model["all_eigenvalues"][-1]))
            and model["all_eigenvalues"][0] >= -geometry["tol"]
            and np.array_equal(model["eigenvalues"], model["all_eigenvalues"][model["all_eigenvalues"] > geometry["tol"]]), "Unchanged retained/null-direction policy")
    return {**model, "theta": theta}


def reconstruct(times, x, model):
    """Apply a saved basis directly, without producer transformation functions."""
    times, x = np.asarray(times), np.asarray(x)
    require(times.ndim == 1 and x.shape == (len(times), len(model["mean"])) and np.isfinite(x).all(), "Readout input geometry")
    reduced = (x - model["mean"]) @ model["U"] / np.sqrt(model["eigenvalues"])
    design = np.column_stack((np.ones(len(times)), reduced))
    logits = design @ model["theta"]
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    path = np.argmax(logits, axis=1)
    ties = (logits == np.max(logits, axis=1, keepdims=True)).sum(axis=1) if len(times) else np.empty(0, int)
    return {"times": times, "logits": logits, "log_probabilities": logp, "path": path, "top_tie_count": ties}


def exact_diagonal(saved, old):
    require(set(saved) == set(old) == KEYS, "Diagonal schema")
    for key in KEYS:
        require(saved[key].dtype == old[key].dtype and np.array_equal(saved[key], old[key]), "Diagonal exact reproduction: " + key)


def validate_outputs(study, manifest, prediction, evaluation):
    indexed = {r["id"]: r for r in manifest["records"]}
    expected = {(i, m) for i in indexed for m in METHODS}
    actual = [(r["id"], r["method"]) for r in prediction["records"]]
    require(len(actual) == len(expected) and set(actual) == expected, "Four-output row coverage/duplicates")
    files = set()
    for row in prediction["records"]:
        record = indexed[row["id"]]
        head, view = METHODS[row["method"]]
        directory = study / "predictions" / row["id"]
        require(row["head"] == head and row["input_view"] == view and row["fit_group"] == record["fit_group"]
                and row["fit_report"] == manifest["models"][record["fit_group"]][head]
                and row["archive"] == relative(directory / (row["method"] + ".npz"))
                and row["intervals"] == relative(directory / (row["method"] + ".csv")), "Prediction ownership")
        files.update((row["archive"], row["intervals"]))
    require(set(prediction["artifacts"]) == files == {relative(p) for p in (study / "predictions").rglob("*") if p.is_file()}, "Exact prediction artifact inventory")
    expected_eval = {relative(study / "evaluation/records" / (i + ".json")) for i in indexed}
    expected_eval.update(relative(study / "evaluation" / name) for name in ("per_record.json", "within_fixed_head.json", "summaries.json"))
    require(set(evaluation["artifacts"]) == expected_eval == {relative(p) for p in (study / "evaluation").rglob("*") if p.is_file()}, "Exact evaluation artifact inventory")
    require(evaluation["records"] == len(indexed) and evaluation["method_rows"] == len(expected)
            and evaluation["within_head_rows"] == 2 * len(indexed), "Evaluation row counts")


def validate_markers(prediction, evaluation, freeze_sha, prediction_sha):
    require(prediction["status"] == evaluation["status"] == "complete"
            and prediction["freeze_sha256"] == evaluation["freeze_sha256"] == freeze_sha
            and evaluation["prediction_complete_sha256"] == prediction_sha
            and prediction["new_fits"] == 0 and prediction["target_reference_contents_read"] is False
            and prediction["heldout_metrics_evaluated"] is False and prediction["diagonals_exact"] is True
            and evaluation["candidate_promoted"] is False, "Prediction-before-target completion barrier")


def bound_input(inputs, frozen, path):
    key = relative(path)
    require(key in frozen["inputs"], "Missing frozen audit input: " + key)
    return inputs.track(path, frozen["inputs"][key])


def load_completed(inputs, study):
    frozen = inputs.json(study / "freeze.json")
    require(frozen["schema"] == "cell_identity_cross_readout_v1" and frozen["methods"] == {k: list(v) for k, v in METHODS.items()}
            and frozen["new_fits"] == 0 and frozen["candidate_promoted"] is False
            and frozen["target_reference_contents_read"] is False, "Fixed diagnostic scope")
    require(frozen["versions"] == {k: importlib.metadata.version(k) for k in frozen["versions"]}, "Numerical environment changed")
    inputs.verify(frozen["sources"]); inputs.verify(frozen["inputs"])
    for name, sha in frozen["sources"].items(): inputs.track(study / "source_snapshot" / name, sha)
    manifest = inputs.json(study / "manifest.json", frozen["manifest_sha256"])
    require(manifest["groups"] == group_inventory(manifest["records"]), "Frozen group inventory")
    require(manifest["counts"] == {"records": 418, "groups": 145, "events": 38567, "zero_reference_support_inherited": 26}, "Full natural coverage")
    require(sum(r["event_count"] for r in manifest["records"]) == 38567
            and sum(r["zero_reference_support_inherited"] for r in manifest["records"]) == 26, "Record event/zero-support totals")
    upstream, directory = path_of(frozen["upstream"]), path_of(frozen["upstream_audit"])
    run = inputs.json(bound_input(inputs, frozen, directory / "run.json"))
    process = inputs.json(bound_input(inputs, frozen, path_of(frozen["upstream_audit_process"])))
    require(run["status"] == process["status"] == "passed" and Path(run["study_absolute"]).resolve() == upstream
            and process["saved_after_process_exit"] is True and process["run_json_unchanged"] is True
            and process["process"]["exit_status"] == 0, "Upstream completed independent audit")
    inputs.verify(process["input_sha256"])
    require(process["input_sha256"].get(relative(directory / "run.json")) == core.digest(directory / "run.json"), "Upstream process/run binding")
    audited = inputs.json(bound_input(inputs, frozen, directory / "input_hashes.json"), run["artifacts"]["input_hashes.json"])

    def certified(path, expected=None):
        path = Path(path).resolve()
        sha = audited.get(str(path))
        require(sha is not None and (expected is None or sha == expected)
                and frozen["inputs"].get(relative(path)) == sha, "Selected input lacks prior/new hash binding: " + str(path))
        return inputs.track(path, sha)

    prior = inputs.json(certified(upstream / "freeze.json", run["study_freeze_sha256"]))
    require(prior["schema"] == "cell_identity_numerical_r3_v1", "R3 upstream generation")
    old_manifest = inputs.json(certified(upstream / "manifest.json", prior["manifest_sha256"]))
    old_marker = inputs.json(certified(upstream / "prediction_complete.json"))
    require(old_marker["status"] == "complete" and old_marker["freeze_sha256"] == run["study_freeze_sha256"]
            and not (upstream / "fit_failure.json").exists(), "R3 completed predictions")
    for name, sha in prior["sources"].items():
        require(frozen["sources"].get(name) == sha, "Prior producer source changed")
        certified(path_of(name), sha)
    old_records = {r["id"]: r for r in old_manifest["records"]}
    old_predictions = {(r["id"], r["method"]): r for r in old_marker["records"]}
    require(len(old_records) == len(manifest["records"]), "Prior record coverage")
    for record in manifest["records"]:
        require({k: v for k, v in record.items() if k not in ("observation", "original_E", "diagonals")} == old_records[record["id"]], "Copied record metadata")
        for key in ("reference", "target", "evidence"): certified(path_of(record[key]), record[key + "_sha256"])
        require(path_of(record["observation"]).resolve() == (upstream / "observations" / (record["id"] + ".npz")).resolve(), "Original observation ownership")
        certified(path_of(record["observation"]))
        require(path_of(record["original_E"]).resolve() == (upstream / "predictions" / record["id"] / "joint_model.csv").resolve(), "Original E ownership")
        certified(path_of(record["original_E"]))
        for method in ("point_FC", "cell_FC"):
            old = old_predictions[record["id"], method]
            require(old["heldout_group"] == record["fit_group"]
                    and old["fit_report"] == manifest["models"][record["fit_group"]][method]
                    and record["diagonals"][method] == {k: old[k] for k in ("archive", "intervals")}, "Original diagonal ownership")
            for key in ("archive", "intervals"): certified(path_of(old[key]), old_marker["artifacts"][old[key]])
    models = {}
    require(set(manifest["models"]) == set(manifest["groups"]), "Model group coverage")
    for index, group in enumerate(manifest["groups"]):
        require(set(manifest["models"][group]) == {"point_FC", "cell_FC"}, "Fixed two FC models")
        for method in ("point_FC", "cell_FC"):
            expected = upstream / "fits" / f"group_{index:03d}" / method / "fit.json"
            require(manifest["models"][group][method] == relative(expected), "Original model path")
            report = inputs.json(certified(expected))
            require(path_of(report["arrays"]).resolve() == expected.parent / "arrays.npz", "Original model arrays ownership")
            arrays = inputs.archive(certified(path_of(report["arrays"]), report["arrays_sha256"]))
            models[group, method] = validate_model(report, arrays, manifest["records"], group, method)
    prediction = inputs.json(study / "prediction_complete.json")
    evaluation = inputs.json(study / "evaluation_complete.json")
    own_sha = inputs.hashes[str(study / "freeze.json")]
    require(not any(study.glob("*_failure.json")), "Failed diagnostic cannot be audited as complete")
    validate_markers(prediction, evaluation, own_sha, inputs.hashes[str(study / "prediction_complete.json")])
    validate_outputs(study, manifest, prediction, evaluation)
    inputs.verify(prediction["artifacts"]); inputs.verify(evaluation["artifacts"])
    return {"manifest": manifest, "frozen": frozen, "prediction": prediction, "evaluation": evaluation, "models": models,
            "upstream_audit": {"run": relative(directory / "run.json"), "sha256": core.digest(directory / "run.json"),
                               "model_optimization_repeated": False, "large_feature_payload_rehashed": False}}


def summaries(rows, within):
    def aggregate(values):
        grouped = defaultdict(list)
        for r in values:
            for level, name in (("dataset", r["dataset"]), ("population", r["population"]), ("source_group", r["evaluation_group"])):
                grouped[level, name, r["method"]].append(r)
        result = []
        for (a, b, c), members in sorted(grouped.items()):
            value = {"level": a, "name": b, "method": c, **core.aggregate(members)}
            if "point_ce_numerator" in members[0]:
                point_nll = defaultdict(float)
                for member in members: point_nll[member["evaluation_group"]] += member["point_ce_numerator"]
                for group in value["group_rows"]:
                    group["point_ce_numerator"] = point_nll[group["group"]]
                    group["point_ce"] = core.quotient(group["point_ce_numerator"], group["event_support_seconds"])
                    group["cell_minus_point_ce"] = None if group["point_ce"] is None else group["ce"] - group["point_ce"]
                defined = [g["point_ce"] for g in value["group_rows"] if g["point_ce"] is not None]
                value["group_mean_point_ce"] = float(np.mean(defined)) if defined else None
                value["cell_minus_point_group_mean_ce"] = value["group_mean_ce"] - value["group_mean_point_ce"] if defined else None
            result.append(value)
        return result
    output = aggregate(rows)
    effects = []
    for dataset in ("klangio", "idmt"):
        pool = {r["method"]: r for r in output if r["level"] == "dataset" and r["name"] == dataset}
        for head, point, cell in (("point_FC", "pp", "pc"), ("cell_FC", "cp", "cc")):
            p, c = (pool.get(m, {}).get("group_mean_ce") for m in (point, cell))
            delta = None if p is None or c is None else c - p
            effects.append({"dataset": dataset, "fixed_head": head, "point_method": point, "cell_method": cell,
                            "cell_minus_point_group_mean_ce": delta, "strictly_lower": delta is not None and delta < -1e-9})
    return {"rows_vs_original_E": output, "rows_within_fixed_head": aggregate(within), "primary_contrasts": effects,
            "all_four_probability_transfer_criterion": all(r["strictly_lower"] for r in effects),
            "numerical_comparison_tolerance": 1e-9, "candidate_promoted": False,
            "scope": "Counterfactual input transfer through frozen mappings, not physical persistence or safe sequence editing."}


def audit_outputs(inputs, study, context):
    manifest, models = context["manifest"], context["models"]
    rows, within, checks = [], [], []
    for record in manifest["records"]:
        identifier, duration = record["id"], record["duration"]
        observed = inputs.archive(path_of(record["observation"]))
        evidence = inputs.archive(path_of(record["evidence"]))
        times = observed["times"]
        require(times.shape == (record["event_count"],) and np.array_equal(times, evidence["times"])
                and np.all(np.diff(times) > 0) and np.all(times >= 0) and np.all(times < duration), "Frozen native event grid")
        for view in ("point", "cell"):
            require(observed[view].shape == (len(times), 780) and observed[view].dtype == np.float64
                    and np.isfinite(observed[view]).all(), "Saved input view")
        info = inputs.json(path_of(record["reference"]))
        require(info["id"] == identifier, "Reference owner")
        target, support = core.independent_cell_support(times, info["reference"], duration)
        saved_target = inputs.archive(path_of(record["target"]))["target_seconds"]
        close(target, saved_target, "Independent mixed-cell target", atol=1e-10, rtol=0.)
        old_path = np.argmax(evidence["neural"], axis=1)
        old_intervals = core.intervals_from_path(times, old_path, duration)
        require(core.read_intervals(path_of(record["original_E"])) == old_intervals, "Original E complete path")
        original = core.evaluate_intervals(info["reference"], old_intervals, duration, tolerance=.1, stable_margin=.1)
        for key in core.TOTAL_KEYS: same(original[key], info["old_joint_metrics"][key], "Old E metric " + key)
        for prefix in ("change", "boundary"):
            require(not core.reference_identity_trace(original, info["old_joint_metrics"], prefix)["lost"]
                    and not core.reference_identity_trace(info["old_joint_metrics"], original, prefix)["lost"], "Old E reference IDs")
        local = {}
        for method, (head, view) in METHODS.items():
            values = inputs.archive(study / "predictions" / identifier / (method + ".npz"))
            require(set(values) == KEYS, "Saved cross-output schema")
            expected = reconstruct(times, observed[view], models[record["fit_group"], head])
            delta = close(values["logits"], expected["logits"], "Independent cross logits")
            close(values["log_probabilities"], expected["log_probabilities"], "Independent cross log-probabilities")
            for key in ("times", "path", "top_tie_count"):
                require(np.array_equal(values[key], expected[key]), "Exact native clock/path/ties: " + key)
            diagonal = method in ("pp", "cc")
            if diagonal: exact_diagonal(values, inputs.archive(path_of(record["diagonals"][head]["archive"])))
            intervals = core.intervals_from_path(times, values["path"], duration)
            csv = study / "predictions" / identifier / (method + ".csv")
            require(core.read_intervals(csv) == intervals, "Full predicted intervals")
            if diagonal: require(intervals == core.read_intervals(path_of(record["diagonals"][head]["intervals"])), "Diagonal full intervals")
            metric = core.evaluate_intervals(info["reference"], intervals, duration, tolerance=.1, stable_margin=.1)
            correct = float(target[np.arange(len(times)), values["path"]].sum())
            close(correct, metric["correct_seconds"], "Event/full supported correct seconds", atol=1e-9, rtol=0.)
            local[method] = {**{k: record[k] for k in ("id", "dataset", "source_group", "population", "channel", "piece_id", "tempo")},
                "evaluation_group": record["fit_group"], "method": method, "event_count": len(times), **support,
                "event_correct_seconds": correct, "ce_numerator": -float(np.sum(target * values["log_probabilities"])),
                "metrics": metric, "original": original, **core.changes(original, metric)}
            checks.append({"id": identifier, "method": method, "head": head, "input_view": view,
                           "logit_max_abs_difference": delta, "diagonal_exact": True if diagonal else None,
                           "exact_path_and_ties": True, "reference_IDs_reconstructed": True})
        paired = []
        for head, point, cell in (("point_FC", "pp", "pc"), ("cell_FC", "cp", "cc")):
            paired.append({**local[cell], "method": head, "point_method": point, "cell_method": cell,
                           "point_ce_numerator": local[point]["ce_numerator"],
                           "ce_numerator_delta": local[cell]["ce_numerator"] - local[point]["ce_numerator"],
                           "original": local[point]["metrics"], **core.changes(local[point]["metrics"], local[cell]["metrics"])})
        same(inputs.json(study / "evaluation/records" / (identifier + ".json")),
             {"vs_original_E": list(local.values()), "within_fixed_head": paired}, "Per-record outputs and paired ID traces")
        rows.extend(local.values()); within.extend(paired)
    same(inputs.json(study / "evaluation/per_record.json"), rows, "All original-E metric rows")
    same(inputs.json(study / "evaluation/within_fixed_head.json"), within, "All paired metric rows")
    summary = summaries(rows, within)
    same(inputs.json(study / "evaluation/summaries.json"), summary, "Independent group/population/dataset summaries")
    return rows, within, checks, summary


def artifact_payloads(study, context):
    frozen = context["frozen"]
    snapshots = {p.resolve() for p in (study / "source_snapshot").rglob("*") if p.is_file()}
    expected = {(study / "source_snapshot" / name).resolve() for name in frozen["sources"]}
    require(snapshots == expected, "Exact preparation snapshot inventory")
    counts = {"prepare": (study / "manifest.json").stat().st_size + sum(p.stat().st_size for p in snapshots)}
    require(counts["prepare"] == frozen["prepare_artifact_bytes_before_freeze"], "Preparation file-payload bytes")
    for stage, marker in (("predict", context["prediction"]), ("evaluate", context["evaluation"])):
        counts[stage] = sum(path_of(name).stat().st_size for name in marker["artifacts"])
        require(counts[stage] == marker["costs"]["artifact_bytes"], "Saved output file-payload bytes: " + stage)
    return counts


def cost_inventory(inputs, study, context, output):
    reports = {}
    for stage in ("prepare", "predict", "evaluate"):
        timer = study.parent / (study.name + "_" + stage + "_time.txt")
        process = core.parse_process(inputs.track(timer).read_text())
        require(process["exit_status"] == 0, "New diagnostic process failed: " + stage)
        reports[stage] = {"path": relative(timer), "sha256": inputs.hashes[str(timer.resolve())], **process}
        log = timer.with_name(study.name + "_" + stage + ".log")
        if log.exists(): inputs.track(log)
    test_paths = [path_of(p) for p in context["frozen"]["inputs"] if p.endswith("/cross_readout_pre_execution_tests.json")]
    require(len(test_paths) == 1, "One bound pre-execution test record")
    tests = inputs.json(test_paths[0])
    require(tests["status"] == "passed" and tests["sources"] == context["frozen"]["sources"]
            and tests["sources_unchanged"] is True and tests["failures"] == tests["errors"] == 0
            and tests["passed"] > 0 and np.isfinite(tests["wrapper_wall_seconds"])
            and tests["wrapper_wall_seconds"] >= 0, "Bound source/test cost record")
    if "artifacts" in tests: inputs.verify(tests["artifacts"])
    return {"scope": "Only this fixed cross-readout diagnostic; prior model fitting and extraction are reused, not zero-cost deployment.",
        "required_process_reports": reports, "new_producer_process_wall_sum_seconds": sum(r["elapsed_seconds"] for r in reports.values()),
        "pre_execution_test_record": {"path": relative(test_paths[0]), "sha256": inputs.hashes[str(test_paths[0].resolve())],
                                      "passed": tests["passed"], "wrapper_wall_seconds": tests["wrapper_wall_seconds"],
                                      "scope": "Separate test wrapper wall time; no CPU/RSS claim."},
        "independently_verified_file_payload_bytes": artifact_payloads(study, context),
        "nested_costs": {"prepare_seconds_before_freeze": context["frozen"]["prepare_seconds_before_freeze"],
                         "predict": context["prediction"]["costs"], "evaluate": context["evaluation"]["costs"]},
        "nested_times_added": False, "upstream_costs_recounted": False, "historical_total_cost_complete": False,
        "own_timer_after_exit": relative(output.parent / (output.name + "_time.txt")),
        "own_log_after_exit": relative(output.parent / (output.name + ".log")),
        "own_external_process_binding_after_exit": True,
        "storage_units": "Producer artifact_bytes are file payload bytes (st_size), not physical disk allocation."}


def audit(study=DEFAULT, output=OUTPUT):
    started = time.perf_counter()
    study, output = Path(study).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = core.Inputs()
    sources = {relative(p): core.digest(p) for p in (Path(__file__), CORE_PATH, ROOT / "tests/test_cell_identity_cross_readout_audit.py")}
    for name in sources: shutil.copyfile(path_of(name), output / Path(name).name)
    phase = "provenance_and_all_outputs_barrier"
    try:
        with threadpool_limits(limits=1):
            context = load_completed(inputs, study)
            validated = time.perf_counter() - started
            phase = "independent_readout_and_evaluation"
            tick = time.perf_counter()
            rows, within, checks, summary = audit_outputs(inputs, study, context)
            reconstructed = time.perf_counter() - tick
            phase = "new_stage_costs"
            costs = cost_inventory(inputs, study, context, output)
        for name, value in (("per_record.json", rows), ("within_fixed_head.json", within), ("checks.json", checks),
                            ("summaries.json", summary), ("costs.json", costs), ("input_hashes.json", inputs.hashes)):
            core.save(output / name, value)
        require(all(core.digest(path_of(name)) == sha for name, sha in sources.items()), "Auditor source mutated")
        run = {"schema": "cell_identity_cross_readout_audit_v1", "status": "passed", "study_absolute": str(study),
            "study_freeze_sha256": inputs.hashes[str(study / "freeze.json")], "sources": sources,
            "upstream_audit": context["upstream_audit"], "new_optimization_calls": 0, "new_feature_extractions": 0,
            "counts": {"records": len(context["manifest"]["records"]), "groups": len(context["manifest"]["groups"]),
                       "events": context["manifest"]["counts"]["events"], "prediction_rows": len(checks), "metric_rows": len(rows),
                       "within_head_rows": len(within), "diagonal_rows": sum(r["diagonal_exact"] is True for r in checks),
                       "zero_full_support_records": sum(r["metrics"]["scoreable_seconds"] == 0 for r in rows if r["method"] == "pp")},
            "max_logit_abs_difference": max(r["logit_max_abs_difference"] for r in checks),
            "primary_contrasts": summary["primary_contrasts"], "all_four_probability_transfer_criterion": summary["all_four_probability_transfer_criterion"],
            "no_candidate_promoted": True, "comparison_tolerances": {"reconstruction_atol": core.RECALC_ATOL, "reconstruction_rtol": core.RECALC_RTOL,
                    "diagonals_clock_path_ties": "exact", "group_CE_strict_improvement": -1e-9},
            "costs": {"validation_seconds": validated, "reconstruction_seconds": reconstructed,
                      "hash_seconds_nested": inputs.hash_seconds, "input_bytes_hashed": inputs.bytes_hashed,
                      "internal_seconds_before_run_write": time.perf_counter()-started,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
            "artifacts": {p.name: core.digest(p) for p in output.iterdir() if p.is_file()}}
        core.save(output / "run.json", run)
        return run
    except Exception as error:
        core.save(output / "input_hashes.json", inputs.hashes) if not (output / "input_hashes.json").exists() else None
        core.save(output / "run.json", {"status": "failed", "phase": phase, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "sources": sources, "new_optimization_calls": 0,
            "internal_seconds": time.perf_counter()-started})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = audit(args.study, args.output)
    print(core.clean({key: result[key] for key in ("status", "counts", "primary_contrasts", "all_four_probability_transfer_criterion")}))
