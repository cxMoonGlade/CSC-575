"""Independent R2 action-evidence audit; reuse established independent math only.

No producer kernels, optimizer, or old partial-score payloads are used. Final
coefficients are checked directly; saved iteration history is consistency-checked,
not replayed as a second optimization.
"""
from __future__ import annotations

import argparse
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
_spec=importlib.util.spec_from_file_location("unchanged_action_independent_math",HERE/"action_evidence_audit.py")
math=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(math)
io=math.io
require=math.require
HEADS,COLUMNS,GRADIENT_GATE=math.HEADS,math.COLUMNS,math.GRADIENT_GATE
reconstruct_observation=math.reconstruct_observation
check_whitener=math.check_whitener
transformed=math.transformed
independent_loss_gradient=math.independent_loss_gradient
stable_log_probabilities=math.stable_log_probabilities
flat_summary=math.flat_summary
DEFAULT=ROOT/"results/whole_change/action_evidence_r2"
NEWTON_OPTIONS={"method":"analytic_damped_centered_newton","maxiter":1000}


def check_solver_report(kernel,theta,train_groups):
    require(theta.ndim==2 and theta.shape[1]==2 and np.isfinite(theta).all()
            and np.array_equal(theta[:,0],-theta[:,1]),"Centered original two-column coefficients")
    require(kernel["accepted"] is True and kernel["solver_success"] is True
            and kernel["solver_status"]=="converged_original_cpu_gradient"
            and not any(k.startswith("optimizer_") for k in kernel)
            and kernel["backend"]=="numpy" and kernel["options"]==NEWTON_OPTIONS
            and kernel["accept_grad_inf"]==GRADIENT_GATE and kernel["initialization"]=="zeros"
            and kernel["shape"]==list(theta.shape) and kernel["training_groups"]==train_groups
            and np.array_equal(theta,np.asarray(kernel["candidate_theta"])),"Actual Newton completion and zero-start contract")
    gradient=np.asarray(kernel['gradient'],float)
    require(gradient.shape==theta.shape and np.isfinite(gradient).all()
            and kernel['grad_inf']==float(np.max(np.abs(gradient)))<=GRADIENT_GATE,"Strict saved original matrix gate")
    history=kernel['history'];iterations=kernel['iterations']
    require(isinstance(iterations,int) and 0<=iterations<=1000
            and len(history)==kernel['evaluations']==iterations+1
            and [r['iteration'] for r in history]==list(range(iterations+1)),"Complete iteration-count history")
    for index,row in enumerate(history):
        require(all(np.isfinite(row[k]) for k in ('objective','stable_binary_objective','matrix_grad_inf','binary_grad_inf'))
                and row['matrix_grad_inf']>=0 and row['binary_grad_inf']>=0,"Finite reported iteration certificates")
        if index<iterations: require(row['matrix_grad_inf']>GRADIENT_GATE,"No update after original gate already passed")
        if index==0: require(row['preceding_step'] is None,"Zero initialization has no predecessor")
        else:
            step=row['preceding_step'];radius=step['R'];alpha=step['alpha']
            require(all(np.isfinite(v) for v in step.values()) and radius>=0
                    and 0<alpha<=1 and step['gradient_dot_direction']<0 and step['newton_decrement_squared']>0,"Finite analytic-step metadata")
            io.close(alpha,1. if radius==0 else np.log1p(radius)/radius,"Prescribed analytic damping",atol=1e-15)
            io.close(step['newton_decrement_squared'],-step['gradient_dot_direction'],"Newton decrement consistency",atol=1e-10)
    require(history[0]['objective']==kernel['initial_objective'] and history[0]['matrix_grad_inf']==kernel['initial_grad_inf']
            and history[-1]['objective']==kernel['objective'] and history[-1]['stable_binary_objective']==kernel['solver_objective']
            and history[-1]['matrix_grad_inf']==kernel['grad_inf'],"Initial/final history ownership")
    return {"reported_iterations":iterations,"reported_history_rows":len(history),"iteration_optimization_replayed":False}


def lineage(inputs,study,frozen):
    parent=io.path_of(frozen['parent_study'])
    audit_dir=ROOT/'results/whole_change/action_evidence_failure_audit'
    process_path=ROOT/'results/whole_change/action_evidence_failure_audit_process_binding.json'
    required=[parent/'freeze.json',parent/'fit_failure.json',parent/'fit_predict_failure.json',
              audit_dir/'run.json',audit_dir/'input_hashes.json',process_path]
    for path in required:
        require(frozen['inputs'].get(io.relative(path))==io.digest(path),'Required two-generation input binding')
    prior=inputs.read(parent/'freeze.json',frozen['parent_freeze_sha256'])
    require(prior['schema']=='action_evidence_v1' and prior['head_options']=={'ftol':0.,'gtol':1e-6,'maxiter':1000}
            and prior['head_gradient_gate']==GRADIENT_GATE and prior['blocks']==COLUMNS
            and prior['score_columns']==['preservation_failure','isolated_strong'],'Original scientific/statistical definition')
    inputs.verify(prior['inputs']);inputs.verify(prior['sources'])
    for name,sha in prior['sources'].items(): inputs.track(parent/'source_snapshot'/name,sha)
    for name in ('manifest.json','observations_complete.json','targets_complete.json'):
        require(io.digest(study/name)==inputs.track(parent/name),'Exact reused manifest/marker bytes')
    for name in ('observations','targets'):
        require((study/name).is_symlink() and (study/name).resolve()==(parent/name).resolve(),'Exact reused data locations')
    run=inputs.read(audit_dir/'run.json',frozen['failure_audit_run_sha256']);process=inputs.read(process_path)
    require(run['status']==process['status']=='passed' and run['study_freeze_sha256']==io.digest(parent/'freeze.json')
            and run['accepted_fits']==run['partial_score_archives']==282
            and run['complete_score_or_evaluation_markers'] is False
            and all(run[k] is False for k in ('partial_score_contents_read','own_heldout_target_contents_read',
                                              'optimizer_or_inference_called','heldout_metrics_computed'))
            and run['failed_numeric_reconstruction']['optimizer_success_condition_passes'] is True
            and run['failed_numeric_reconstruction']['independent_gradient_condition_passes'] is False
            and run['failed_numeric_reconstruction']['combined_acceptance_passes'] is False,'Independent numerical-failure scope')
    inputs.verify(process['artifacts'])
    require(process['artifacts'].get(io.relative(audit_dir/'run.json'))==io.digest(audit_dir/'run.json'),'Failure audit completed-process binding')
    ledger=inputs.read(audit_dir/'input_hashes.json',run['artifacts'][io.relative(audit_dir/'input_hashes.json')]);inputs.verify(ledger)
    failure=inputs.read(parent/'fit_failure.json')
    require(failure['status']=='failed' and failure['proper_losses_evaluated'] is False
            and len(failure['completed_fits'])==len(failure['completed_predictions'])==282
            and failure['numerical_report']['accepted'] is False
            and failure['numerical_report']['failure_kind']=='gradient_gate','Preserved R1 numerical failure')
    files={io.relative(p) for folder in ('fits','scores') for p in (parent/folder).rglob('*') if p.is_file()}
    require(files==set(failure['artifacts']) and len(files)==846
            and not any((parent/n).exists() for n in ('prediction_complete.json','evaluation_complete.json','evaluation')),'Exact unevaluated R1 prefix')
    for name,sha in failure['artifacts'].items():
        require(ledger.get(name)==sha,'Audited old artifact identity');inputs.track(io.path_of(name),sha)
    return parent,prior,run,{'old_partial_artifact_bytes':sum(io.path_of(p).stat().st_size for p in files),
        'old_partial_score_payloads_decoded':False,'old_accepted_gradient_recomputations':0,
        'failed_model_gradient_validation':'Inherited independent failure audit PASS; no new optimization.'}


def load_stage(inputs, study, name, expected):
    marker = inputs.read(study/name)
    generation=study
    if name in ("observations_complete.json","targets_complete.json"):
        generation=io.path_of(inputs.read(study/"freeze.json")["parent_study"])
    require(marker["status"]=="complete" and marker["freeze_sha256"]==io.digest(generation/"freeze.json"),"Completed source generation")
    require(set(marker["artifacts"]) == expected, "Exact artifact ledger: " + name)
    inputs.verify(marker["artifacts"])
    return marker


def audit(study, output):
    started = time.perf_counter(); inputs = io.Inputs()
    for path in (Path(__file__), HERE/"whole_action_targets_audit.py", HERE/"action_evidence_audit.py", ROOT/"tests/test_action_evidence_audit_r2.py"):
        inputs.track(path)
    frozen = inputs.read(study/"freeze.json")
    require(frozen["schema"] == "action_evidence_numerical_r2_v1" and frozen["head_options"] == NEWTON_OPTIONS
            and frozen["head_gradient_gate"] == 1e-6 and frozen["blocks"] == COLUMNS
            and frozen["all_real_fit"] is False and frozen["action_policy"] is False, "Fixed representation/numerical task")
    require(frozen["versions"] == {name:importlib.metadata.version(name) for name in frozen["versions"]}, "Frozen numeric environment")
    inputs.verify(frozen["sources"]); inputs.verify(frozen["inputs"])
    expected_snapshots={io.relative(study/"source_snapshot"/name) for name in frozen["sources"]}
    require(expected_snapshots=={io.relative(p) for p in (study/"source_snapshot").rglob("*") if p.is_file()},"Exact source snapshots")
    for name, sha in frozen["sources"].items(): inputs.track(study/"source_snapshot"/name, sha)
    parent, prior_frozen, failure_run, old_scope = lineage(inputs,study,frozen)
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
                require(theta.shape==(white['rank']+1,2),'Rank/parameter shape')
                solver_check=check_solver_report(kernel,theta,train_groups)
                loss,gradient,support=independent_loss_gradient(theta,h,target[idx],group_ids[idx],train_groups)
                initial_loss,initial_grad,_=independent_loss_gradient(np.zeros_like(theta),h,target[idx],group_ids[idx],train_groups)
                require(np.isfinite(loss) and np.isfinite(gradient).all() and float(np.max(np.abs(gradient))) <= GRADIENT_GATE
                        and np.isfinite(kernel["grad_inf"]) and kernel["grad_inf"] <= GRADIENT_GATE, "Unrelaxed final CPU gradient gate")
                for key,value in (("objective",loss),("solver_objective",loss),("initial_objective",initial_loss),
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
                model_checks.append({"heldout_group":held,"method":method,**white_check,**solver_check,"gradient_maxabs_difference":gradient_error,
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
    own_tests_path=HERE/"action_evidence_audit_r2_pre_execution_tests.json"
    own_tests=inputs.read(own_tests_path) if own_tests_path.exists() else None
    if own_tests is not None:
        require(own_tests["status"]=="passed" and own_tests["sources"][io.relative(Path(__file__))]==io.digest(Path(__file__))
                and own_tests["sources"]["tests/test_action_evidence_audit_r2.py"]==io.digest(ROOT/"tests/test_action_evidence_audit_r2.py"),"Source-bound independent tests")
    old_costs={}
    for stage in ('prepare','fit_predict'):
        timer_path=parent.parent/(parent.name+'_'+stage+'_time.txt');inputs.track(timer_path)
        inputs.track(parent.parent/(parent.name+'_'+stage+'.log'))
        old_costs[stage]=io.timer(timer_path)
        require(old_costs[stage]['exit_status']==(0 if stage=='prepare' else 1),'Original success/failure stage status')
    audit_timer=ROOT/'results/whole_change/action_evidence_failure_audit_time.txt'
    inputs.track(audit_timer);failure_audit_cost=io.timer(audit_timer)
    require(failure_audit_cost['exit_status']==0,'Completed prerequisite numerical audit')
    old_formal_tests=inputs.read(io.path_of(prior_frozen['test_record']))
    require(old_formal_tests['status']=='passed' and old_formal_tests['sources']==prior_frozen['sources'],'Original source-bound formal tests')
    failure_tests=inputs.read(HERE/'action_evidence_failure_audit_pre_execution_tests.json')
    require(failure_tests['status']=='passed','Failure-audit synthetic validation')
    for marker in (prediction,evaluation):
        if 'artifact_payload_bytes' in marker:
            require(marker['artifact_payload_bytes']==sum(io.path_of(p).stat().st_size for p in marker['artifacts']),'Saved payload-byte total')
    io.save(output/"model_checks.json",model_checks);io.save(output/"feature_checks.json",feature_checks);io.save(output/"recomputed_summary.json",summary)
    io.save(output/"input_hashes.json",inputs.hashes)
    run={"status":"passed","source_sha256":io.digest(Path(__file__)),"study_freeze_sha256":io.digest(study/"freeze.json"),
         "models":444,"groups":145,"case_score_rows":7820,"cases":1955,"records":418,"verified_files":len(inputs.hashes),
         "no_optimization_or_new_inference":True,"R1_preserved_scope":old_scope,"no_sequence_evaluation_or_action_policy":True,
         "numeric_verification_tolerances":{"feature":1e-12,"moments_eigenspace_scores":1e-10,"loss_gradient":1e-9,"functional_covariance":1e-8,"original_gradient_gate_unrelaxed":1e-6},
         "max_feature_difference":max(r["feature_maxabs"] for r in feature_checks),
         "max_gradient_difference":max(r["gradient_maxabs_difference"] for r in model_checks),
         "max_independent_grad_inf":max(r["independent_grad_inf"] for r in model_checks),
         "max_logit_difference":max(r["logit_maxabs_difference"] for r in model_checks),
         "primary_all_six":summary["primary_all_six"],"positive_check_all_six":summary["positive_check_all_six"],
         "costs":{"new_stages":costs,"new_GNU_wall_seconds":sum(r["elapsed_seconds"] for r in costs.values()),
                  "prior_stages_including_failure":old_costs,
                  "prior_GNU_wall_seconds":sum(r['elapsed_seconds'] for r in old_costs.values()),
                  "prerequisite_failure_audit_process":failure_audit_cost,
                  "recorded_producer_plus_prerequisite_audit_seconds":sum(r['elapsed_seconds'] for r in [*costs.values(),*old_costs.values(),failure_audit_cost]),
                  "prior_formal_producer_tests":old_formal_tests,"failure_audit_tests":failure_tests,
                  "formal_producer_tests":formal_tests,"formal_auditor_tests":own_tests,
                  "internal_seconds_nested":{"pre_freeze":frozen["prepare_internal_seconds_before_freeze"],"input_hash":frozen["input_hash_seconds_nested"],
                       "observations":observation["internal_seconds"],"target_attach":target_marker["internal_seconds"],
                       "prepare_total":target_marker["prepare_internal_seconds_before_last_marker"],
                       "fit_predict":prediction["internal_seconds_before_marker"],"evaluate":evaluation["internal_seconds_before_marker"]},
                  "scope":"R1 two stage walls including failure, R2 three stage walls, and prerequisite failure audit. Formal tests, nested phase times, own post-exit audit cost, and older research costs are separate; reused observation/target payloads counted once."},
         "artifact_payload_bytes":{name:sum(io.path_of(p).stat().st_size for p in marker["artifacts"])
                                   for name,marker in (("observations",observation),("targets",target_marker),("fit_scores",prediction),("evaluation",evaluation))},
         "prepare_manifest_and_snapshot_bytes":(study/"manifest.json").stat().st_size+sum(io.path_of(p).stat().st_size for p in expected_snapshots),
         "wall_seconds_before_final_write":time.perf_counter()-started}
    run["artifacts"]={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/"run.json",run)
    return run


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--study",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,default=ROOT/"results/whole_change/action_evidence_audit_r2")
    args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study.resolve(),args.output.resolve())
        print(json.dumps({k:result[k] for k in ("status","models","cases","verified_files","wall_seconds_before_final_write")}),flush=True)
    except Exception as error:
        io.save(args.output/"run.json",{"status":"failed","error":str(error),"traceback":traceback.format_exc(),
                "source_sha256":io.digest(Path(__file__)),"wall_seconds":time.perf_counter()-started})
        raise
