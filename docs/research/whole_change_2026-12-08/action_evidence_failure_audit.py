"""Audit one preserved numerical failure; never decode partial held-out scores."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("action_failure_independent", HERE/"action_evidence_audit.py")
ind = importlib.util.module_from_spec(spec); spec.loader.exec_module(ind)
io = ind.io
spec = importlib.util.spec_from_file_location("action_failure_frozen_basis", HERE/"cell_identity_head_r3.py")
basis = importlib.util.module_from_spec(spec); spec.loader.exec_module(basis)
DEFAULT = ROOT/"results/whole_change/action_evidence"


def verify_report(report, training_groups, shape=None, accepted=True):
    ind.require(report["training_groups"] == training_groups and report["backend"] == "numpy"
                and report["options"] == {"ftol":0.,"gtol":1e-6,"maxiter":1000}
                and report["accept_grad_inf"] == 1e-6 and report["initialization"] == "zeros", "Frozen numeric rule")
    theta, gradient = np.asarray(report["candidate_theta"],float), np.asarray(report["gradient"],float)
    ind.require(theta.ndim == 2 and theta.shape == gradient.shape and theta.shape[1] == 2
                and list(theta.shape) == report["shape"] and (shape is None or theta.shape == shape)
                and np.isfinite(theta).all() and np.isfinite(gradient).all(), "Finite two-column candidate/gradient")
    ind.require(report["grad_inf"] == float(np.max(np.abs(gradient)))
                and all(np.isfinite(report[k]) for k in ("objective","optimizer_objective","backend_objective_abs_difference","backend_gradient_max_abs_difference")), "Finite numerical certificate")
    rule = bool(report["optimizer_success"] and report["grad_inf"] <= 1e-6)
    ind.require(report["accepted"] is accepted and rule == accepted, "Unchanged acceptance gate")
    return theta, gradient


def reconstruct_failed(x, group_ids, training_indices, targets, training_groups, columns, numerical):
    """Recover the original basis convention, then independently check its math.

    The failed fit did not save its whitener.  Frozen head functions restore the
    exact basis convention, without optimization; the separate audit checks its
    training moments/spectrum and reconstructs the objective and full gradient.
    """
    with threadpool_limits(limits=1):
        statistics = basis.group_statistics(x,np.ones(len(x)),group_ids)
        white = basis.prepare_whitener(basis.subset_group_statistics(statistics,np.asarray(columns)),training_groups)
        white_check = ind.check_whitener(x[:,columns],group_ids,training_groups,white)
        theta, reported_gradient = verify_report(numerical,training_groups,(white["rank"]+1,2),False)
        h = ind.transformed(x[np.ix_(training_indices,columns)],white)
        loss, gradient, denominators = ind.independent_loss_gradient(theta,h,targets,group_ids[training_indices],training_groups)
        initial_loss, initial_gradient, _ = ind.independent_loss_gradient(np.zeros_like(theta),h,targets,group_ids[training_indices],training_groups)
    ind.require(numerical["group_support_seconds"] == denominators, "Training decisive action counts")
    io.close(loss,numerical["objective"],"Independent failed objective",atol=1e-9)
    gradient_error=io.close(gradient,reported_gradient,"Independent failed full gradient",atol=1e-9)
    io.close(initial_loss,numerical["initial_objective"],"Zero initialization objective",atol=1e-9)
    io.close(np.max(np.abs(initial_gradient)),numerical["initial_grad_inf"],"Zero initialization gradient",atol=1e-9)
    residual=float(np.max(np.abs(gradient)))
    ind.require(residual>1e-6 and numerical["failure_kind"]=="gradient_gate" and numerical["optimizer_success"] is True,
                "Independently reproduced strict gradient failure")
    return {"independent_objective":loss,"independent_grad_inf":residual,"gradient_maxabs_difference":gradient_error,
            "objective_abs_difference":abs(loss-numerical["objective"]),"training_groups":len(training_groups),
            "training_cases":len(training_indices),"decisive_training_actions":int(sum(denominators.values())),
            "zero_loss_training_groups":sum(v==0 for v in denominators.values()),**white_check,
            "optimizer_success_condition_passes":True,"independent_gradient_condition_passes":False,
            "combined_acceptance_passes":False,
            "basis_recovery":"Frozen R3 group-statistics/whitener convention; independent moment/spectrum checks follow. No optimizer called.",
            "gradient_computation":"Independent two-column softmax CE and .5 Frobenius penalty using only training targets."}


def audit(study,output):
    started=time.perf_counter();inputs=io.Inputs()
    for p in (Path(__file__),HERE/"action_evidence_audit.py",HERE/"whole_action_targets_audit.py",
              HERE/"cell_identity_head_r3.py",ROOT/"tests/test_action_evidence_failure_audit.py"):
        inputs.track(p)
    frozen=inputs.read(study/"freeze.json");inputs.verify(frozen["sources"]);inputs.verify(frozen["inputs"])
    ind.require(frozen["schema"]=="action_evidence_v1" and frozen["head_options"]=={"ftol":0.,"gtol":1e-6,"maxiter":1000},"Frozen study")
    for name,sha in frozen["sources"].items():inputs.track(study/"source_snapshot"/name,sha)
    manifest=inputs.read(study/"manifest.json",frozen["manifest_sha256"])
    observed=inputs.read(study/"observations_complete.json");targets_marker=inputs.read(study/"targets_complete.json")
    failure=inputs.read(study/"fit_failure.json");wrapper=inputs.read(study/"fit_predict_failure.json")
    ind.require(observed["status"]==targets_marker["status"]=="complete"
                and observed["freeze_sha256"]==targets_marker["freeze_sha256"]==io.digest(study/"freeze.json")
                and targets_marker["observations_complete_sha256"]==io.digest(study/"observations_complete.json")
                and failure["status"]==wrapper["status"]=="failed" and failure["proper_losses_evaluated"] is False,
                "Complete input stages and preserved failure")
    for marker in (observed,targets_marker,failure):inputs.verify(marker["artifacts"])
    ind.require(not any((study/name).exists() for name in ("prediction_complete.json","evaluation_complete.json","evaluation")),"No overall scores completion or held-out evaluation")
    active=[f for f in manifest["folds"] if f["fit_required"]]
    schedule=[(f,h) for f in active for h in ind.HEADS]
    n=len(failure["completed_fits"])
    ind.require(n==len(failure["completed_predictions"])==282 and len(failure["artifacts"])==846,"Preserved accepted prefix")
    folded,method=schedule[n]
    ind.require(failure["current"]==dict(fold_index=folded["index"],heldout_group=folded["group"],method=method)
                and failure["current"]==dict(fold_index=76,heldout_group="klangio:recording_1014",method="p"),"Exact failed scheduled fit")
    expected_files=set();accepted=[];all_active=sorted(f["group"] for f in active)
    for (fold,head),fit,prediction in zip(schedule[:n],failure["completed_fits"],failure["completed_predictions"]):
        folder=study/"fits"/f"group_{fold['index']:03d}"/head
        score=study/"scores"/f"group_{fold['index']:03d}"/(head+".npz")
        ind.require(fit==dict(fold_index=fold["index"],heldout_group=fold["group"],method=head,report=io.relative(folder/"fit.json"))
                    and prediction==dict(fold_index=fold["index"],heldout_group=fold["group"],method=head,archive=io.relative(score),case_count=len(fold["case_indices"])),"Accepted fit/score ownership")
        report=inputs.read(folder/"fit.json")
        training=[g for g in all_active if g!=fold["group"]]
        verify_report(report["kernel_report"],training,accepted=True)
        ind.require(report["represented_training_groups"]==training and report["declared_training_groups"]==[g for g in manifest["groups"] if g!=fold["group"]]
                    and report["heldout_case_indices"]==fold["case_indices"] and report["arrays"]==io.relative(folder/"arrays.npz")
                    and report["arrays_sha256"]==io.digest(folder/"arrays.npz"),"Accepted group/model binding")
        expected_files.update(io.relative(p) for p in (folder/"fit.json",folder/"arrays.npz",score))
        accepted.append({"heldout_group":fold["group"],"method":head,"grad_inf":report["kernel_report"]["grad_inf"]})
    actual={io.relative(p) for folder in ("fits","scores") for p in (study/folder).rglob("*") if p.is_file()}
    ind.require(expected_files==set(failure["artifacts"])==actual,"Exact partial files; score payloads are hash-only")
    # This is the only feature-array load; no saved score archive is decoded.
    inputs.track(study/"observations/features.npy")
    x=np.load(study/"observations/features.npy",allow_pickle=False)
    groups=np.asarray([c["fit_group"] for c in manifest["cases"]])
    ind.require(x.shape==(1955,18) and np.isfinite(x).all(),"Fixed action inputs")
    indices=[];training_targets=[];training_groups=[]
    for fold in active:
        if fold["group"]==folded["group"]:continue
        path=study/"targets"/f"group_{fold['index']:03d}.npz"
        a=inputs.arrays(path)
        ind.require(a["case_indices"].tolist()==fold["case_indices"] and a["targets"].shape==(len(fold["case_indices"]),2)
                    and np.all(np.isin(a["labels"],[-1,0,1])),"Training targets only")
        expected=np.zeros_like(a["targets"]);mask=a["labels"]>=0;expected[np.flatnonzero(mask),a["labels"][mask]]=1.
        ind.require(np.array_equal(a["targets"],expected),"Decisive and neutral target columns")
        indices.extend(fold["case_indices"]);training_targets.extend(a["targets"]);training_groups.append(fold["group"])
    ind.require(folded["group"] not in training_groups and len(training_groups)==110 and not set(indices)&set(folded["case_indices"]),"Own held-out target exclusion")
    result=reconstruct_failed(x,groups,np.asarray(indices,int),np.asarray(training_targets),training_groups,ind.COLUMNS[method],failure["numerical_report"])
    costs={}
    for stage in ("prepare","fit_predict"):
        p=study.parent/(study.name+"_"+stage+"_time.txt");inputs.track(p);inputs.track(study.parent/(study.name+"_"+stage+".log"))
        costs[stage]=io.timer(p)
        ind.require(costs[stage]["exit_status"]==(0 if stage=="prepare" else 1),"Actual stage exit status")
    io.save(output/"accepted_numeric_reports.json",accepted);io.save(output/"input_hashes.json",inputs.hashes)
    run={"status":"passed","source_sha256":io.digest(Path(__file__)),"study_freeze_sha256":io.digest(study/"freeze.json"),
         "failed_fit":failure["current"],"failed_numeric_reconstruction":result,"accepted_fits":282,"partial_score_archives":282,
         "complete_score_or_evaluation_markers":False,"partial_score_contents_read":False,"own_heldout_target_contents_read":False,
         "optimizer_or_inference_called":False,"heldout_metrics_computed":False,"verified_files":len(inputs.hashes),
         "cause_boundary":"Observed relative-function termination before the strict gradient certificate. No line-search trace was saved; a specific line-search or conditioning cause is not established.",
         "costs":{"producer_stages_including_failure":costs,"GNU_wall_seconds":sum(c["elapsed_seconds"] for c in costs.values()),
                  "failure_internal_seconds_nested":failure["internal_seconds"],"phase_seconds_nested":failure["phases_seconds_nested"],
                  "scope":"This n21 attempt, including failure. Prior research, formal tests and own audit process time are separate."},
         "wall_seconds_before_final_write":time.perf_counter()-started}
    run["artifacts"]={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/"run.json",run)
    return run


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--study",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,default=ROOT/"results/whole_change/action_evidence_failure_audit")
    args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study.resolve(),args.output.resolve())
        print({k:result[k] for k in ("status","accepted_fits","verified_files","wall_seconds_before_final_write")},flush=True)
    except Exception as error:
        io.save(args.output/"run.json",{"status":"failed","error":str(error),"traceback":traceback.format_exc(),
                "source_sha256":io.digest(Path(__file__)),"wall_seconds":time.perf_counter()-started})
        raise
