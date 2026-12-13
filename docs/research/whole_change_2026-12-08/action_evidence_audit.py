"""Independent fixed-action evidence checks; no fitting or chord-path generation."""
from __future__ import annotations

from collections import defaultdict
import argparse
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_spec = importlib.util.spec_from_file_location("action_audit_io", HERE / "whole_action_targets_audit.py")
io = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(io)
DEFAULT = ROOT / "results/whole_change/action_evidence"

HEADS = ("g", "e", "p", "ep")
COLUMNS = {"g": list(range(6)), "e": list(range(12)),
           "p": list(range(6)) + list(range(12, 18)), "ep": list(range(18))}
NUMERIC_ATOL = 1e-9
GRADIENT_GATE = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct_observation(times, neural, projection, runs, abas, duration):
    """Integrate original event scores, then form the two fixed run contrasts."""
    times = np.asarray(times, float)
    neural, projection = np.asarray(neural, float), np.asarray(projection, float)
    require(neural.shape == projection.shape == (len(times), 24)
            and np.isfinite(neural).all() and np.isfinite(projection).all()
            and np.isfinite(times).all() and np.all(np.diff(times) > 0), "Finite original score/clock arrays")
    ends = np.r_[times[1:], duration]
    widths = ends-times
    require(np.all(widths > 0), "Positive native event cells")
    means = []
    for run in runs:
        lo, hi = run["lo"], run["hi"]
        total = float(sum(widths[lo:hi]))
        require(0 <= lo < hi <= len(times) and total > 0, "Complete original run")
        means.append({"seconds": float(ends[hi-1]-times[lo]), "events": hi-lo,
                      "E": sum((float(widths[j])*neural[j] for j in range(lo, hi)), np.zeros(24))/total,
                      "P": sum((float(widths[j])*projection[j] for j in range(lo, hi)), np.zeros(24))/total})
    rows = []
    for action in abas:
        centre, a, b = action["run_index"], action["a_state"], action["b_state"]
        triple = means[centre-1:centre+2]
        require(len(triple) == 3 and a != b, "Original ABA action")
        outside = [k for k in range(24) if k not in (a, b)]
        geometry = [value for run in triple for value in (np.log(run["seconds"]), np.log(run["events"]))]
        source = {}
        for name in ("E", "P"):
            source[name] = [value for run in triple for value in
                            (run[name][b]-run[name][a], float(np.max(run[name][outside]))-max(run[name][a], run[name][b]))]
        rows.append([*geometry, *source["E"], *source["P"]])
    return np.asarray(rows, dtype=float).reshape(-1, 18), means


def independent_training_moments(features, group_ids, training_groups):
    """Each training group with actions has mass one, independently of targets."""
    x, group_ids = np.asarray(features, float), np.asarray(group_ids, str)
    keys = sorted(training_groups)
    require(len(keys) == len(set(keys)) and len(keys) > 0, "Nonempty unique action-bearing training groups")
    values, weights = [], []
    for group in keys:
        selected = x[group_ids == group]
        require(len(selected) > 0, "Empty group cannot be represented by a zero input")
        values.append(selected)
        weights.extend([1./(len(keys)*len(selected))]*len(selected))
    data = np.concatenate(values)
    weights = np.asarray(weights)
    mean = np.sum(data*weights[:, None], axis=0)
    centered = data-mean
    covariance = (centered*weights[:, None]).T @ centered
    covariance = (covariance+covariance.T)/2
    return mean, covariance


def check_whitener(features, group_ids, training_groups, whitener):
    mean, covariance = independent_training_moments(features, group_ids, training_groups)
    require(np.allclose(mean, whitener["mean"], rtol=0, atol=1e-10), "Training-only mean")
    spectrum = np.linalg.eigvalsh(covariance)
    d = features.shape[1]
    tolerance = np.finfo(float).eps*d*max(1., float(spectrum[-1]))
    require(spectrum[0] >= -tolerance and int(np.count_nonzero(spectrum > tolerance)) == whitener["rank"], "Fixed numerical rank")
    u, eigen = np.asarray(whitener["U"]), np.asarray(whitener["eigenvalues"])
    require(u.shape == (d, whitener["rank"]) and eigen.shape == (whitener["rank"],)
            and np.all(eigen > whitener["tol"]) and np.isfinite(u).all(), "Retained finite eigenvectors")
    require(np.allclose(u.T@u, np.eye(len(eigen)), rtol=0, atol=1e-10)
            and np.allclose(covariance@u, u*eigen[None, :], rtol=0, atol=1e-10), "Saved covariance eigenspaces")
    require(np.isclose(whitener["tol"], tolerance, rtol=1e-12, atol=0.), "Prescribed spectral tolerance")
    all_eigen = np.asarray(whitener["all_eigenvalues"])
    require(all_eigen.shape == (d,) and np.isfinite(all_eigen).all() and np.all(np.diff(all_eigen) >= 0)
            and all_eigen[0] >= -whitener["tol"] and np.allclose(all_eigen, spectrum, rtol=0, atol=1e-10)
            and np.array_equal(all_eigen[all_eigen > whitener["tol"]], eigen), "Full and retained spectrum")
    require(whitener["feature_dim"] == d and whitener["training_groups"] == sorted(training_groups), "Training group/feature ownership")
    normalized = (u.T@covariance@u)/np.sqrt(eigen[:, None]*eigen[None, :])
    shift = ((mean-whitener["mean"])@u)/np.sqrt(eigen)
    moment = np.eye(len(eigen)+1)
    moment[0,1:] = shift; moment[1:,0] = shift
    moment[1:,1:] = normalized+np.outer(shift,shift)
    moment_error = float(np.max(np.abs(moment-np.eye(len(eigen)+1))))
    require(np.isfinite(moment).all() and moment_error <= 1e-8, "Functional logit-energy second moment including bias")
    return {"mean_maxabs": float(np.max(np.abs(mean-whitener["mean"]))), "rank": int(whitener["rank"]),
            "functional_covariance_maxabs_error": moment_error}


def transformed(features, whitener):
    centered = np.asarray(features)-whitener["mean"]
    coordinates = (centered@whitener["U"])/np.sqrt(whitener["eigenvalues"])
    return np.column_stack((np.ones(len(centered)), coordinates))


def stable_log_probabilities(logits):
    logits = np.asarray(logits, float)
    maximum = np.max(logits, axis=1, keepdims=True)
    centered = logits-maximum
    return centered-np.log(np.exp(centered).sum(axis=1, keepdims=True))


def independent_loss_gradient(theta, h, target, groups, training_groups):
    """The unchanged two-column softmax norm, not a scalar logistic ridge."""
    target = np.asarray(target, float); groups = np.asarray(groups, str)
    require(target.shape == (len(h), 2) and np.isfinite(target).all() and np.all(target >= 0)
            and set(groups.tolist()) == set(training_groups), "Exact training target/group population")
    weighted = np.zeros_like(target)
    denominators = {}
    for group in sorted(training_groups):
        select = groups == group
        mass = float(target[select].sum())
        denominators[group] = mass
        if mass > 0:
            weighted[select] = target[select]/mass
    logits = h@theta
    logp = stable_log_probabilities(logits)
    probability = np.exp(logp)
    loss = float(-np.sum(weighted*logp) + .5*np.sum(theta**2))
    gradient = h.T@(weighted.sum(axis=1)[:, None]*probability-weighted)+theta
    return loss, gradient, denominators


def conditional_group_losses(logp_by_head, targets, groups, all_groups):
    """Neutral targets have no conditional loss; empty groups remain explicit."""
    targets, groups = np.asarray(targets, float), np.asarray(groups, str)
    require(targets.shape == (len(groups), 2) and np.all((targets == 0)|(targets == 1))
            and np.all(targets.sum(axis=1) <= 1), "One-hot decisive or zero neutral targets")
    result = []
    for group in sorted(all_groups):
        select = groups == group
        count = int(select.sum())
        labels = targets[select]
        decisive = int(labels.sum())
        strong, failure = int(labels[:, 1].sum()), int(labels[:, 0].sum())
        row = dict(group=group, actions=count, decisive=decisive, strong=strong, failure=failure,
                   neutral=count-decisive, methods={})
        for head, values in logp_by_head.items():
            logp = np.asarray(values)[select]
            losses = -labels*logp
            row["methods"][head] = dict(conditional_ce=float(losses.sum()/decisive) if decisive else None,
                strong_ce=float(losses[:, 1].sum()/strong) if strong else None,
                failure_ce=float(losses[:, 0].sum()/failure) if failure else None)
        result.append(row)
    return result


def source_group_criteria(group_rows, datasets=("klangio", "idmt")):
    """Frozen arithmetic comparisons, including every single-positive-group omission."""
    output = []
    for dataset in datasets:
        rows = [r for r in group_rows if r["group"].startswith(dataset+":")]
        decisive = [r for r in rows if r["decisive"]]
        positive = [r for r in rows if r["strong"]]
        controls = {}
        for control in ("g", "e", "p"):
            overall = float(np.mean([r["methods"][control]["conditional_ce"]-r["methods"]["ep"]["conditional_ce"] for r in decisive])) if decisive else None
            contributions = [{"group": r["group"], "strong_actions": r["strong"],
                              "control_minus_joint": r["methods"][control]["strong_ce"]-r["methods"]["ep"]["strong_ce"]} for r in positive]
            omissions = [{"omitted_group": r["group"], "remaining_positive_groups": len(positive)-1,
                          "mean_advantage": float(np.mean([s["control_minus_joint"] for s in contributions if s["group"] != r["group"]])) if len(positive)>1 else None} for r in positive]
            controls[control] = dict(group_ce_advantage=overall, positive_group_contributions=contributions,
                                     positive_group_omissions=omissions,
                                     primary_pass=overall is not None and overall > 1e-9,
                                     positive_guard_pass=bool(omissions) and all(o["mean_advantage"] is not None and o["mean_advantage"] > 1e-9 for o in omissions))
        output.append(dict(dataset=dataset, controls=controls,
                           supports_fixed_family=all(c["primary_pass"] and c["positive_guard_pass"] for c in controls.values())))
    return output


def flat_summary(manifest, labels, logp):
    """Reproduce every reported denominator/level without the producer aggregator."""
    case_groups = np.asarray([c["fit_group"] for c in manifest["cases"]])
    pools = [("dataset", d, [i for i,c in enumerate(manifest["cases"]) if c["dataset"] == d]) for d in ("klangio", "idmt")]
    pools += [("population", p, [i for i,c in enumerate(manifest["cases"]) if c["population"] == p])
              for p in sorted({r["population"] for r in manifest["records"]})]
    pools += [("source_group", f["group"], f["case_indices"]) for f in manifest["folds"]]
    pools += [("record", r["id"], list(range(r["case_lo"], r["case_hi"]))) for r in manifest["records"]]
    rows = []
    for level, name, indices in pools:
        idx = np.asarray(indices, int)
        y = labels[idx]
        masks = {"decisive": y >= 0, "strong": y == 1, "failure": y == 0, "neutral": y < 0}
        for method in HEADS:
            values = logp[method]
            losses = {"decisive": -values[idx[masks["decisive"]], y[masks["decisive"]]],
                      "strong": -values[idx[masks["strong"]], 1], "failure": -values[idx[masks["failure"]], 0]}
            group_losses = {key: [] for key in losses}
            for group in sorted(set(case_groups[idx])):
                local = idx[case_groups[idx] == group]
                ly = labels[local]
                for key, mask in (("decisive", ly >= 0), ("strong", ly == 1), ("failure", ly == 0)):
                    if mask.any():
                        group_losses[key].append(float(np.mean(-values[local[mask], ly[mask]])))
            neutral_scores = np.exp(values[idx[masks["neutral"]], 1])
            mean = lambda x: float(np.mean(x)) if len(x) else None
            rows.append({"level": level, "name": name, "method": method, "cases": len(idx),
                         **{k: int(v.sum()) for k,v in masks.items()},
                         "conditional_case_mean_CE": mean(losses["decisive"]),
                         "conditional_group_mean_CE": mean(group_losses["decisive"]), "defined_groups": len(group_losses["decisive"]),
                         "strong_case_mean_CE": mean(losses["strong"]), "failure_case_mean_CE": mean(losses["failure"]),
                         "strong_group_mean_CE": mean(group_losses["strong"]), "failure_group_mean_CE": mean(group_losses["failure"]),
                         "strong_support_groups": len(group_losses["strong"]), "failure_support_groups": len(group_losses["failure"]),
                         "neutral_strong_score_distribution": {"n": len(neutral_scores), "quantiles": np.quantile(neutral_scores, [0,.25,.5,.75,1], method="linear").tolist() if len(neutral_scores) else None}})
    indexed = {(r["level"], r["name"], r["method"]): r for r in rows}
    comparisons = []
    for dataset in ("klangio", "idmt"):
        positives = [f["group"] for f in manifest["folds"] if f["group"].startswith(dataset+":")
                     and np.any(labels[np.asarray(f["case_indices"], int)] == 1)]
        for control in ("g", "e", "p"):
            joint = indexed["dataset", dataset, "ep"]["conditional_group_mean_CE"]
            single = indexed["dataset", dataset, control]["conditional_group_mean_CE"]
            delta = joint-single if joint is not None and single is not None else None
            advantages = [{"group": group, "control_minus_joint_strong_case_CE":
                           indexed["source_group", group, control]["strong_case_mean_CE"]-indexed["source_group", group, "ep"]["strong_case_mean_CE"]} for group in positives]
            omissions = [{"omitted_group": a["group"], "remaining_groups": len(advantages)-1,
                          "mean_advantage": float(np.mean([b["control_minus_joint_strong_case_CE"] for b in advantages if b["group"] != a["group"]])) if len(advantages)>1 else None} for a in advantages]
            comparisons.append({"dataset": dataset, "control": control, "joint_minus_control_group_CE": delta,
                                "primary_lower": delta is not None and delta < -1e-9,
                                "strong_group_advantages": advantages, "delete_one_strong_group": omissions,
                                "fraction_strong_groups_positive": sum(a["control_minus_joint_strong_case_CE"] > 1e-9 for a in advantages)/len(advantages) if advantages else None,
                                "positive_case_check": len(advantages)>1 and all(o["mean_advantage"] > 1e-9 for o in omissions)})
    return {"rows": rows, "comparisons": comparisons, "primary_all_six": all(r["primary_lower"] for r in comparisons),
            "positive_check_all_six": all(r["positive_case_check"] for r in comparisons), "new_action_policy": False}


def load_stage(inputs, study, name, expected):
    marker = inputs.read(study/name)
    require(marker["status"] == "complete" and marker["freeze_sha256"] == io.digest(study/"freeze.json"), "Completed source generation")
    require(set(marker["artifacts"]) == expected, "Exact artifact ledger: " + name)
    inputs.verify(marker["artifacts"])
    return marker


def audit(study, output):
    started = time.perf_counter(); inputs = io.Inputs()
    for path in (Path(__file__), HERE/"whole_action_targets_audit.py", ROOT/"tests/test_action_evidence_audit.py"):
        inputs.track(path)
    frozen = inputs.read(study/"freeze.json")
    require(frozen["schema"] == "action_evidence_v1" and frozen["head_options"] == {"ftol": 0., "gtol": 1e-6, "maxiter": 1000}
            and frozen["head_gradient_gate"] == 1e-6 and frozen["blocks"] == COLUMNS
            and frozen["score_columns"] == ["preservation_failure", "isolated_strong"]
            and frozen["all_real_fit"] is False and frozen["action_policy"] is False, "Fixed representation/numerical task")
    require(frozen["versions"] == {name:importlib.metadata.version(name) for name in frozen["versions"]}, "Frozen numeric environment")
    inputs.verify(frozen["sources"]); inputs.verify(frozen["inputs"])
    expected_snapshots={io.relative(study/"source_snapshot"/name) for name in frozen["sources"]}
    require(expected_snapshots=={io.relative(p) for p in (study/"source_snapshot").rglob("*") if p.is_file()},"Exact source snapshots")
    for name, sha in frozen["sources"].items(): inputs.track(study/"source_snapshot"/name, sha)
    manifest = inputs.read(study/"manifest.json", frozen["manifest_sha256"])
    upstream=ROOT/"results/whole_change/whole_action_targets_r2"
    upstream_audit=ROOT/"results/whole_change/whole_action_targets_audit"
    upstream_process=ROOT/"results/whole_change/whole_action_targets_audit_process_binding.json"
    for path in (upstream/"freeze.json",upstream/"targets_complete.json",upstream_audit/"run.json",upstream_audit/"input_hashes.json",upstream_process):
        require(frozen["inputs"].get(io.relative(path))==io.digest(path),"Required upstream provenance binding")
    prior_run=inputs.read(upstream_audit/"run.json");prior_process=inputs.read(upstream_process)
    require(prior_run["status"]==prior_process["status"]=="passed" and prior_run["all_1955_actions_recomputed"] is True
            and prior_run["study_freeze_sha256"]==io.digest(upstream/"freeze.json")
            and prior_process["artifacts"].get(io.relative(upstream_audit/"run.json"))==io.digest(upstream_audit/"run.json"),"Audited target generation")
    prior_hashes=inputs.read(upstream_audit/"input_hashes.json",prior_run["artifacts"][io.relative(upstream_audit/"input_hashes.json")])
    prior_marker=inputs.read(upstream/"targets_complete.json")
    require(manifest["counts"] == dict(records=418, groups=145, cases=1955, active_groups=111, empty_groups=34, fits=444), "Fixed all-action scope")
    require(not list(study.glob("*failure.json")), "No failed fit may be treated as completed")
    obs_files = {io.relative(study/"observations"/name) for name in ("features.npy", "records.json")}
    obs_files.update(io.relative(study/"observations/records"/(r["id"]+".npz")) for r in manifest["records"])
    observation = load_stage(inputs, study, "observations_complete.json", obs_files)
    target_files = {io.relative(study/"targets/groups.json"), *(io.relative(study/"targets"/f"group_{f['index']:03d}.npz") for f in manifest["folds"])}
    target_marker = load_stage(inputs, study, "targets_complete.json", target_files)
    fit_files = set()
    for fold in manifest["folds"]:
        if fold["fit_required"]:
            for method in HEADS:
                folder = study/"fits"/f"group_{fold['index']:03d}"/method
                fit_files.update(io.relative(folder/name) for name in ("fit.json", "arrays.npz"))
                fit_files.add(io.relative(study/"scores"/f"group_{fold['index']:03d}"/(method+".npz")))
    prediction = load_stage(inputs, study, "prediction_complete.json", fit_files)
    evaluation = load_stage(inputs, study, "evaluation_complete.json", {io.relative(study/"evaluation"/name) for name in ("cases.json", "summaries.json")})
    for folders, expected in ((("observations",), obs_files), (("targets",), target_files), (("fits", "scores"), fit_files)):
        require({io.relative(p) for folder in folders for p in (study/folder).rglob("*") if p.is_file()} == expected, "Exact saved files")
    require(observation["target_contents_read"] is False and target_marker["proper_losses_evaluated"] is False
            and target_marker["observations_complete_sha256"] == io.digest(study/"observations_complete.json")
            and prediction["targets_complete_sha256"] == io.digest(study/"targets_complete.json")
            and prediction["proper_losses_evaluated"] is False and prediction["action_decisions_generated"] is False
            and evaluation["prediction_complete_sha256"] == io.digest(study/"prediction_complete.json")
            and evaluation["new_action_policy"] is False, "Observed features/all-score stage barriers")
    active = [f for f in manifest["folds"] if f["fit_required"]]
    inactive = [f for f in manifest["folds"] if not f["fit_required"]]
    require(len(active) == 111 and len(inactive) == 34 and prediction["skipped_folds"] == inactive
            and prediction["cases"] == evaluation["cases"] == 1955 and prediction["score_rows"] == evaluation["score_rows"] == 7820, "Every action, including neutral")
    expected_pairs = {(f["group"], h) for f in active for h in HEADS}
    for key in ("fits", "predictions"):
        require(len(prediction[key]) == 444 and {(r["heldout_group"],r["method"]) for r in prediction[key]} == expected_pairs, "Complete unique head ownership")
    listed_fits={(r["heldout_group"],r["method"]):r for r in prediction["fits"]}
    listed_predictions={(r["heldout_group"],r["method"]):r for r in prediction["predictions"]}
    x = np.load(study/"observations/features.npy", allow_pickle=False)
    require(x.shape == (1955,18) and x.dtype == np.float64 and np.isfinite(x).all(), "Saved actual fit inputs")
    feature_checks = []; cursor = 0; labels = np.full(len(x), -2, int)
    observed_rows = inputs.read(study/"observations/records.json")
    require([r["id"] for r in observed_rows] == [r["id"] for r in manifest["records"]], "Complete observation records")
    for record, observed_row in zip(manifest["records"], observed_rows):
        observed = inputs.read(io.path_of(record["original_runs"]))
        require(all(observed[k]==record[k] for k in ("id","dataset","population","source_group","duration")),"Original recording/group ownership")
        require(record["fit_group"]==record["dataset"]+":"+record["source_group"],"Canonical complete source group")
        for field in ("original_runs","observation_npz","action_targets"):
            require(frozen["inputs"].get(record[field])==prior_hashes.get(record[field])==io.digest(io.path_of(record[field])),"Audited old input identity")
        require(prior_marker["artifacts"].get(record["action_targets"])==frozen["inputs"][record["action_targets"]],"Old complete action label bytes")
        arrays = inputs.arrays(io.path_of(record["observation_npz"]))
        derived, run_means = reconstruct_observation(arrays["times"], arrays["E"], arrays["P"], observed["runs"], observed["abas"], record["duration"])
        require(record["case_lo"] == cursor and record["case_hi"] == cursor+len(derived), "Contiguous native action ownership")
        saved = inputs.arrays(study/"observations/records"/(record["id"]+".npz"))
        require(set(saved) == {"features", "run_E", "run_P"} and np.array_equal(saved["features"], x[record["case_lo"]:record["case_hi"]]), "Original per-record/global features")
        feature_error = io.close(saved["features"], derived, "Fixed contrasts after duration-weighted run means", atol=1e-12)
        for source in ("E", "P"):
            reconstructed = np.asarray([r[source] for r in run_means]).reshape(-1,24)
            io.close(saved["run_"+source], reconstructed, "Original run scores", atol=1e-12)
        historical_p = np.asarray([r["projection_mean"] for r in observed["runs"]]).reshape(-1,24)
        replay_error = io.close(saved["run_P"], historical_p, "Historical P mean verification", atol=1e-12)
        require(observed_row["actions"] == len(derived) and observed_row["runs"] == len(run_means)
                and observed_row["P_replay_exact"] == np.array_equal(saved["run_P"], historical_p)
                and observed_row["P_replay_max_abs_delta"] == replay_error, "Saved P replay facts")
        prior = inputs.read(io.path_of(record["action_targets"]))
        require(prior["id"] == record["id"] and len(prior["actions"]) == len(derived), "Inherited complete target cases")
        for offset, (action, aba) in enumerate(zip(prior["actions"], observed["abas"])):
            case = manifest["cases"][cursor+offset]
            require(case["case_id"] == action["case_id"] == record["id"]+":"+str(aba["run_index"])
                    and case["fit_group"] == record["dataset"]+":"+record["source_group"], "Canonical action/group identity")
            for key in ("run_index", "a_state", "b_state", "event_start", "event_end_exclusive", "start", "end"):
                require(case[key] == action[key] == aba[key], "Unchanged action geometry")
            labels[cursor+offset] = {"preservation_failure":0, "isolated_strong":1, "remaining_neutral":-1}[action["target_class"]]
        cursor += len(derived)
        feature_checks.append({"id":record["id"], "cases":len(derived), "feature_maxabs":feature_error})
    require(cursor == 1955 and np.all(np.isin(labels, [-1,0,1])), "Complete inherited targets")
    group_ids = np.asarray([c["fit_group"] for c in manifest["cases"]])
    target = np.zeros((len(x),2)); keep = labels >= 0; target[np.flatnonzero(keep),labels[keep]] = 1.
    target_rows = []
    for index, fold in enumerate(manifest["folds"]):
        idx = np.flatnonzero(group_ids == fold["group"])
        require(fold["index"] == index and fold["case_indices"] == idx.tolist() and fold["fit_required"] == (len(idx)>0), "Exact LOGO fold geometry")
        a = inputs.arrays(study/"targets"/f"group_{index:03d}.npz")
        require(set(a) == {"case_indices","labels","targets"} and np.array_equal(a["case_indices"],idx)
                and np.array_equal(a["labels"],labels[idx]) and np.array_equal(a["targets"],target[idx]), "Original two-column target/neutral scope")
        target_rows.append({"group":fold["group"], "cases":len(idx), "strong":int((labels[idx]==1).sum()),
                            "failure":int((labels[idx]==0).sum()), "neutral":int((labels[idx]<0).sum()),
                            "archive":io.relative(study/"targets"/f"group_{index:03d}.npz")})
    require(inputs.read(study/"targets/groups.json") == target_rows, "Target group denominators")
    active_groups = sorted(set(group_ids)); all_groups = list(manifest["groups"])
    require(active_groups == sorted(f["group"] for f in active) and len(all_groups) == 145, "Group presence")
    expected_groups={g:sorted(r["id"] for r in manifest["records"] if r["fit_group"]==g) for g in all_groups}
    require(manifest["groups"]==expected_groups and all(f["records"]==expected_groups[f["group"]] for f in manifest["folds"]),"All record variants stay in their source group")
    model_checks = []; logp = {h:np.full((len(x),2),np.nan) for h in HEADS}
    with threadpool_limits(limits=1):
        for fold in active:
            held = fold["group"]; train_groups = [g for g in active_groups if g != held]
            idx = np.concatenate([np.flatnonzero(group_ids==g) for g in train_groups]); heldidx=np.asarray(fold["case_indices"],int)
            for method, columns in COLUMNS.items():
                folder = study/"fits"/f"group_{fold['index']:03d}"/method
                declared_fit=listed_fits[held,method];declared_prediction=listed_predictions[held,method]
                require(declared_fit["report"]==io.relative(folder/"fit.json") and declared_fit["fold_index"]==fold["index"]
                        and declared_prediction["archive"]==io.relative(study/"scores"/f"group_{fold['index']:03d}"/(method+".npz"))
                        and declared_prediction["fold_index"]==fold["index"] and declared_prediction["case_count"]==len(heldidx),"Complete marker file ownership")
                report = inputs.read(folder/"fit.json"); values = inputs.arrays(folder/"arrays.npz", report["arrays_sha256"])
                white = {**report["whitener_metadata"], **{k.removeprefix("whitener_"):v for k,v in values.items() if k.startswith("whitener_")}}
                require(report["heldout_group"] == held and report["fold_index"] == fold["index"] and report["method"] == method
                        and report["represented_training_groups"] == train_groups
                        and report["declared_training_groups"] == [g for g in all_groups if g != held]
                        and report["training_case_indices"] == idx.tolist() and report["heldout_case_indices"] == heldidx.tolist()
                        and report["columns"] == columns and report["arrays"] == io.relative(folder/"arrays.npz")
                        and report["targets_complete_sha256"] == io.digest(study/"targets_complete.json"), "Model training exclusion/ownership")
                input_block = x[:,columns]
                white_check = check_whitener(input_block,group_ids,train_groups,white)
                require(white["training_rows"] == len(idx) and white["training_group_seconds"] == {g:float((group_ids==g).sum()) for g in train_groups}, "Label-free action-count weights")
                h=transformed(input_block[idx],white); theta=values["theta"]; kernel=report["kernel_report"]
                require(theta.shape == (white["rank"]+1,2) and np.isfinite(theta).all()
                        and kernel["accepted"] is True and kernel["optimizer_success"] is True and kernel["backend"] == "numpy"
                        and kernel["options"] == {"ftol":0.,"gtol":1e-6,"maxiter":1000} and kernel["accept_grad_inf"] == 1e-6
                        and kernel["initialization"] == "zeros" and kernel["shape"] == list(theta.shape)
                        and kernel["training_groups"] == train_groups and np.array_equal(theta,np.asarray(kernel["candidate_theta"])), "Original accepted two-column head")
                loss,gradient,support=independent_loss_gradient(theta,h,target[idx],group_ids[idx],train_groups)
                initial_loss,initial_grad,_=independent_loss_gradient(np.zeros_like(theta),h,target[idx],group_ids[idx],train_groups)
                require(np.isfinite(loss) and np.isfinite(gradient).all() and float(np.max(np.abs(gradient))) <= GRADIENT_GATE
                        and np.isfinite(kernel["grad_inf"]) and kernel["grad_inf"] <= GRADIENT_GATE, "Unrelaxed final CPU gradient gate")
                for key,value in (("objective",loss),("optimizer_objective",loss),("initial_objective",initial_loss),
                                  ("initial_grad_inf",float(np.max(np.abs(initial_grad)))),("grad_inf",float(np.max(np.abs(gradient))))):
                    io.close(kernel[key],value,"Independent numeric fit certificate: "+key,atol=1e-9)
                gradient_error=io.close(kernel["gradient"],gradient,"Full final gradient",atol=1e-9)
                for key,value in (("parameter_error_l2_bound",float(np.linalg.norm(gradient))),
                                  ("objective_gap_bound",float(.5*np.sum(gradient*gradient)))):
                    io.close(kernel[key],value,"Final norm certificate",atol=1e-9)
                require(all(np.isfinite(kernel[k]) and kernel[k]>=0 for k in ("backend_objective_abs_difference","backend_gradient_max_abs_difference","fit_seconds")),"Finite backend/cost report")
                require(kernel["group_support_seconds"] == support and kernel["positive_support_groups"] == sum(v>0 for v in support.values())
                        and kernel["zero_support_groups"] == sum(v==0 for v in support.values()), "Decisive action-count loss weights")
                scores=inputs.arrays(study/"scores"/f"group_{fold['index']:03d}"/(method+".npz"))
                require(set(scores)=={"case_indices","logits","log_probabilities"} and np.array_equal(scores["case_indices"],heldidx), "All held-out scores without decisions")
                computed=transformed(input_block[heldidx],white)@theta
                score_error=io.close(scores["logits"],computed,"Independent fixed-head logits",atol=1e-10)
                io.close(scores["log_probabilities"],stable_log_probabilities(computed),"Independent log probabilities",atol=1e-10)
                logp[method][heldidx]=scores["log_probabilities"]
                model_checks.append({"heldout_group":held,"method":method,**white_check,"gradient_maxabs_difference":gradient_error,
                                     "independent_grad_inf":float(np.max(np.abs(gradient))),"logit_maxabs_difference":score_error})
            if len(model_checks)%80==0: print(f"Checked {len(model_checks)}/444 models",flush=True)
    require(len(model_checks)==444 and all(np.isfinite(v).all() for v in logp.values()),"All four complete score arrays")
    summary=flat_summary(manifest,labels,logp)
    io.compare_subset(inputs.read(study/"evaluation/summaries.json"),summary,"All independent proper-loss summaries and criteria")
    rows=inputs.read(study/"evaluation/cases.json")
    expected_rows=[{**case,"class":int(labels[i]),"head":method,"log_probabilities":logp[method][i].tolist(),
                   "conditional_loss":float(-logp[method][i,labels[i]]) if labels[i]>=0 else None}
                  for i,case in enumerate(manifest["cases"]) for method in HEADS]
    require(rows==expected_rows,"All7820 original case losses, including neutral nulls")
    require(evaluation["primary_all_six"]==summary["primary_all_six"] and evaluation["positive_check_all_six"]==summary["positive_check_all_six"],"Exact criteria booleans")
    costs={}
    for stage in ("prepare","fit_predict","evaluate"):
        path=study.parent/(study.name+"_"+stage+"_time.txt");inputs.track(path);inputs.track(study.parent/(study.name+"_"+stage+".log"))
        values=io.timer(path);require(values["exit_status"]==0,"Successful actual stage status");costs[stage]=values
    formal_tests=inputs.read(io.path_of(frozen["test_record"]))
    require(formal_tests["status"]=="passed" and formal_tests["sources_unchanged"] is True and formal_tests["sources"]==frozen["sources"],"Source-bound formal producer tests")
    own_tests_path=HERE/"action_evidence_audit_pre_execution_tests.json"
    own_tests=inputs.read(own_tests_path) if own_tests_path.exists() else None
    if own_tests is not None:
        require(own_tests["status"]=="passed" and own_tests["sources"][io.relative(Path(__file__))]==io.digest(Path(__file__))
                and own_tests["sources"]["tests/test_action_evidence_audit.py"]==io.digest(ROOT/"tests/test_action_evidence_audit.py"),"Source-bound independent tests")
    io.save(output/"model_checks.json",model_checks);io.save(output/"feature_checks.json",feature_checks);io.save(output/"recomputed_summary.json",summary)
    io.save(output/"input_hashes.json",inputs.hashes)
    run={"status":"passed","source_sha256":io.digest(Path(__file__)),"study_freeze_sha256":io.digest(study/"freeze.json"),
         "models":444,"groups":145,"case_score_rows":7820,"cases":1955,"records":418,"verified_files":len(inputs.hashes),
         "no_optimization_or_new_inference":True,"no_sequence_evaluation_or_action_policy":True,
         "numeric_verification_tolerances":{"feature":1e-12,"moments_eigenspace_scores":1e-10,"loss_gradient":1e-9,"functional_covariance":1e-8,"original_gradient_gate_unrelaxed":1e-6},
         "max_feature_difference":max(r["feature_maxabs"] for r in feature_checks),
         "max_gradient_difference":max(r["gradient_maxabs_difference"] for r in model_checks),
         "max_independent_grad_inf":max(r["independent_grad_inf"] for r in model_checks),
         "max_logit_difference":max(r["logit_maxabs_difference"] for r in model_checks),
         "primary_all_six":summary["primary_all_six"],"positive_check_all_six":summary["positive_check_all_six"],
         "costs":{"new_stages":costs,"GNU_wall_seconds":sum(r["elapsed_seconds"] for r in costs.values()),
                  "formal_producer_tests":formal_tests,"formal_auditor_tests":own_tests,
                  "internal_seconds_nested":{"pre_freeze":frozen["pre_freeze_seconds"],"input_hash":frozen["input_hash_seconds_nested"],
                       "observations":observation["internal_seconds"],"target_attach":target_marker["internal_seconds"],
                       "prepare_total":target_marker["prepare_internal_seconds_before_last_marker"],
                       "fit_predict":prediction["internal_seconds_before_marker"],"evaluate":evaluation["internal_seconds_before_marker"]},
                  "scope":"New n21 stage walls only; internal phases are nested, inherited studies and own post-exit process cost remain separate."},
         "artifact_payload_bytes":{name:sum(io.path_of(p).stat().st_size for p in marker["artifacts"])
                                   for name,marker in (("observations",observation),("targets",target_marker),("fit_scores",prediction),("evaluation",evaluation))},
         "prepare_manifest_and_snapshot_bytes":(study/"manifest.json").stat().st_size+sum(io.path_of(p).stat().st_size for p in expected_snapshots),
         "wall_seconds_before_final_write":time.perf_counter()-started}
    run["artifacts"]={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/"run.json",run)
    return run


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--study",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,default=ROOT/"results/whole_change/action_evidence_audit")
    args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study.resolve(),args.output.resolve())
        print(json.dumps({k:result[k] for k in ("status","models","cases","verified_files","wall_seconds_before_final_write")}),flush=True)
    except Exception as error:
        io.save(args.output/"run.json",{"status":"failed","error":str(error),"traceback":traceback.format_exc(),
                "source_sha256":io.digest(Path(__file__)),"wall_seconds":time.perf_counter()-started})
        raise
