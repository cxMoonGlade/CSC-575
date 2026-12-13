"""Separate numerical attempt: unchanged action observations and targets, new solver."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import shutil
import time

HERE=Path(__file__).resolve().parent

def isolated(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

PARENT=isolated("action_evidence_r1_checks",HERE/"action_evidence.py")
BASE=isolated("action_evidence_r2_private_pipeline",HERE/"action_evidence.py")
NEWTON=isolated("action_evidence_r2_newton",HERE/"action_evidence_newton.py")
ROOT=BASE.ROOT
DEFAULT=ROOT/"results/whole_change/action_evidence_r2"
PARENT_STUDY=ROOT/"results/whole_change/action_evidence"
FAILURE_AUDIT=ROOT/"results/whole_change/action_evidence_failure_audit"
FAILURE_PROCESS=ROOT/"results/whole_change/action_evidence_failure_audit_process_binding.json"
PROTOCOL=HERE/"action_evidence_r2_protocol.md"
require,read,save,digest,path_of,relative=BASE.require,BASE.read,BASE.save,BASE.digest,BASE.path_of,BASE.relative


def parent_inventory(parent):
    """Hash the accepted prefix without decoding coefficients or held-out scores."""
    failure=read(parent/"fit_failure.json")
    require(failure['status']=='failed' and failure['proper_losses_evaluated'] is False
            and len(failure['completed_fits'])==len(failure['completed_predictions'])==282
            and failure['numerical_report']['failure_kind']=='gradient_gate'
            and failure['numerical_report']['accepted'] is False
            and failure['numerical_report']['optimizer_success'] is True
            and failure['numerical_report']['grad_inf']>1e-6,"Preserved original numerical failure")
    require(not any((parent/p).exists() for p in ('prediction_complete.json','evaluation_complete.json','evaluation')),
            "R1 was not completed or evaluated")
    expected=set(failure['artifacts'])
    actual={relative(p) for folder in ('fits','scores') for p in (parent/folder).rglob('*') if p.is_file()}
    require(expected==actual and len(actual)==846,"Exact 282 partial model/score artifact prefix")
    return failure


def failure_evidence(inputs,parent):
    run=inputs.json(FAILURE_AUDIT/'run.json');process=inputs.json(FAILURE_PROCESS)
    require(run['status']==process['status']=='passed' and run['study_freeze_sha256']==digest(parent/'freeze.json')
            and run['accepted_fits']==run['partial_score_archives']==282
            and run['complete_score_or_evaluation_markers'] is False and run['partial_score_contents_read'] is False
            and run['own_heldout_target_contents_read'] is False and run['optimizer_or_inference_called'] is False
            and run['heldout_metrics_computed'] is False
            and run['failed_numeric_reconstruction']['combined_acceptance_passes'] is False,
            "Independent training-only failure audit")
    inputs.verify(process['artifacts'])
    require(process['artifacts'].get(relative(FAILURE_AUDIT/'run.json'))==digest(FAILURE_AUDIT/'run.json'),"Failure audit post-exit binding")
    ledger=inputs.json(FAILURE_AUDIT/'input_hashes.json',run['artifacts'][relative(FAILURE_AUDIT/'input_hashes.json')])
    inputs.verify(ledger)
    for name in ('freeze.json','manifest.json','fit_failure.json','fit_predict_failure.json','observations_complete.json','targets_complete.json'):
        key=relative(parent/name);require(key in ledger,"Missing independently audited R1 input")
        inputs.track(parent/name,ledger[key])
    failure=parent_inventory(parent)
    for key,sha in failure['artifacts'].items():
        require(ledger.get(key)==sha,"Old partial artifact must be audit-bound")
        inputs.track(path_of(key),sha)
    return run


def source_paths(parent_freeze):
    return sorted({*(path_of(p) for p in parent_freeze['sources']),Path(__file__),HERE/'action_evidence_newton.py',
        PROTOCOL,ROOT/'tests/test_action_evidence_newton.py',ROOT/'tests/test_action_evidence_r2.py',
        ROOT/'tests/test_action_evidence_r2_workflow.py'})


def prepare(study=DEFAULT,*,test_record):
    start=time.perf_counter();study=Path(study).resolve();parent=PARENT_STUDY.resolve()
    require(not study.exists(),"Preserve prior attempt directories")
    manifest,prior=PARENT.check(parent);PARENT.complete_marker(parent,'observations_complete.json');PARENT.complete_marker(parent,'targets_complete.json')
    inputs=BASE.core.Inputs();inputs.track(parent/'freeze.json');inputs.verify(prior['inputs'])
    failure_evidence(inputs,parent)
    for name in ('manifest.json','observations_complete.json','targets_complete.json'):
        inputs.track(parent/name)
    for name in ('observations_complete.json','targets_complete.json'):
        inputs.verify(read(parent/name)['artifacts'])
    sources={relative(p):digest(p) for p in source_paths(prior)}
    tests=inputs.json(test_record)
    require(tests['status']=='passed' and tests['sources']==sources and tests['sources_unchanged'] is True
            and tests['passed']>0 and tests['failures']==tests['errors']==0,"Source-bound R2 synthetic tests")
    study.mkdir()
    for name in ('manifest.json','observations_complete.json','targets_complete.json'):shutil.copyfile(parent/name,study/name)
    for name in ('observations','targets'):(study/name).symlink_to(parent/name,target_is_directory=True)
    for name in sources:
        destination=study/'source_snapshot'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path_of(name),destination)
    save(study/'freeze.json',{'schema':'action_evidence_numerical_r2_v1','sources':sources,
        'inputs':{relative(p):sha for p,sha in inputs.hashes.items()},'manifest_sha256':digest(study/'manifest.json'),
        'versions':BASE.versions(),'blocks':{k:v.tolist() for k,v in BASE.BLOCKS.items()},
        'head_options':NEWTON.OPTIONS,'head_gradient_gate':NEWTON.ACCEPT_GRAD_INF,'parent_study':relative(parent),
        'parent_freeze_sha256':digest(parent/'freeze.json'),'failure_audit_run_sha256':digest(FAILURE_AUDIT/'run.json'),
        'lineage':'R1 observation and target markers keep their original freeze SHA and bytes; R2 prediction/evaluation markers use this freeze.',
        'initialization':'all 444 fits restart from zeros; no previous fitted parameters loaded',
        'all_real_fit':False,'action_policy':False,'test_record':relative(test_record),
        'prepare_internal_seconds_before_freeze':time.perf_counter()-start,'input_hash_seconds_nested':inputs.hash_seconds,
        'input_bytes_hashed':inputs.bytes_hashed})
    check(study)
    return {'status':'prepared','reused_observation_and_target_bytes':True,**manifest['counts']}


def check(study):
    study=Path(study).resolve();frozen=read(study/'freeze.json');parent=path_of(frozen['parent_study']).resolve()
    require(frozen['schema']=='action_evidence_numerical_r2_v1' and frozen['versions']==BASE.versions()
            and frozen['head_options']==NEWTON.OPTIONS and frozen['head_gradient_gate']==NEWTON.ACCEPT_GRAD_INF
            and frozen['blocks']=={k:v.tolist() for k,v in BASE.BLOCKS.items()},"Fixed repaired solver and representation")
    require(digest(parent/'freeze.json')==frozen['parent_freeze_sha256'] and digest(study/'manifest.json')==frozen['manifest_sha256'],"Two-generation freeze binding")
    for section in ('sources','inputs'):
        for name,sha in frozen[section].items():require(digest(path_of(name))==sha,"Frozen R2 bytes changed: "+name)
    for name,sha in frozen['sources'].items():require(digest(study/'source_snapshot'/name)==sha,"R2 source snapshot changed")
    PARENT.check(parent);parent_inventory(parent)
    for name in ('manifest.json','observations_complete.json','targets_complete.json'):
        require(digest(study/name)==digest(parent/name),"Byte-identical reused marker/manifest")
    for name in ('observations','targets'):
        require((study/name).is_symlink() and (study/name).resolve()==(parent/name).resolve(),"Exact read-only reuse location")
    require(read(study/'targets_complete.json')['freeze_sha256']==frozen['parent_freeze_sha256'],"Targets remain in R1 generation")
    return read(study/'manifest.json'),frozen


PREDICTION_MARKER=BASE.complete_marker

def complete_marker(study,name):
    study=Path(study).resolve()
    if name in ('observations_complete.json','targets_complete.json'):
        parent=path_of(read(study/'freeze.json')['parent_study']).resolve()
        require(digest(study/name)==digest(parent/name),"Reused completion marker bytes")
        return PARENT.complete_marker(parent,name)
    return PREDICTION_MARKER(study,name)


# The local completion validator differs only in the actual solver status/objective fields.
np,archive,BLOCKS,HEADS,logsumexp=BASE.np,BASE.archive,BASE.BLOCKS,BASE.HEADS,BASE.logsumexp


def completed_predictions(study, manifest):
    """Check all score/model bindings before any held-out target is decoded."""
    study=Path(study)
    complete_marker(study,"observations_complete.json"); complete_marker(study,"targets_complete.json")
    marker=complete_marker(study,"prediction_complete.json")
    require(not (study/"fit_failure.json").exists() and marker["proper_losses_evaluated"] is False
            and marker["action_decisions_generated"] is False and marker["targets_complete_sha256"]==digest(study/"targets_complete.json"),"All-score barrier")
    active=[f for f in manifest["folds"] if f["fit_required"]]
    expected={(f["group"],h) for f in active for h in HEADS}
    for key in ("fits","predictions"):
        require(len(marker[key])==len(expected) and {(r["heldout_group"],r["method"]) for r in marker[key]}==expected,"Unique complete group/head "+key)
    require(marker["skipped_folds"]==[f for f in manifest["folds"] if not f["fit_required"]]
            and marker["cases"]==len(manifest["cases"]) and marker["score_rows"]==4*len(manifest["cases"]),"Empty folds and full score counts")
    predictions={(r["heldout_group"],r["method"]):r for r in marker["predictions"]}
    fold_by_group={f["group"]:f for f in active}
    for item in marker["fits"]:
        held,method=item["heldout_group"],item["method"]; fold=fold_by_group[held]
        folder=study/"fits"/f"group_{fold['index']:03d}"/method
        require(item["report"]==relative(folder/"fit.json") and item["fold_index"]==fold["index"],"Owned fit report")
        report=read(folder/"fit.json"); numerical=report["kernel_report"]
        groups=[f["group"] for f in active if f["group"]!=held]
        indices=[i for f in active if f["group"]!=held for i in f["case_indices"]]
        require(report["heldout_group"]==held and report["method"]==method and report["fold_index"]==fold["index"]
                and report["declared_training_groups"]==[g for g in manifest["groups"] if g!=held]
                and report["represented_training_groups"]==groups and report["training_case_indices"]==indices
                and report["heldout_case_indices"]==fold["case_indices"] and report["columns"]==BLOCKS[method].tolist()
                and report["targets_complete_sha256"]==digest(study/"targets_complete.json"),"Exact training/held-out ownership")
        require(report["arrays"]==relative(folder/"arrays.npz") and report["arrays_sha256"]==digest(folder/"arrays.npz"),"Owned fit arrays")
        a=archive(folder/"arrays.npz"); theta=a["theta"]; gradient=np.asarray(numerical["gradient"])
        white=report["whitener_metadata"]
        require(numerical["accepted"] is True and numerical["solver_success"] is True and numerical["solver_status"]=="converged_original_cpu_gradient"
                and numerical["options"]==NEWTON.OPTIONS and numerical["backend"]=="numpy"
                and numerical["initialization"]=="zeros" and numerical["accept_grad_inf"]==NEWTON.ACCEPT_GRAD_INF
                and numerical["training_groups"]==groups and white["training_groups"]==groups
                and numerical["shape"]==list(theta.shape)==[white["rank"]+1,2]
                and gradient.shape==theta.shape and np.isfinite(theta).all() and np.isfinite(gradient).all()
                and np.array_equal(theta,np.asarray(numerical["candidate_theta"]))
                and numerical["grad_inf"]==float(np.max(np.abs(gradient)))<=NEWTON.ACCEPT_GRAD_INF
                and all(np.isfinite(numerical[k]) for k in ("objective","solver_objective","backend_objective_abs_difference","backend_gradient_max_abs_difference")),"Original accepted numerical gate")
        prediction=predictions[held,method]; p=study/"scores"/f"group_{fold['index']:03d}"/(method+".npz")
        require(prediction["archive"]==relative(p) and prediction["fold_index"]==fold["index"]
                and prediction["case_count"]==len(fold["case_indices"]),"Owned score archive")
        scored=archive(p)
        require(set(scored)=={"case_indices","logits","log_probabilities"}
                and scored["case_indices"].tolist()==fold["case_indices"]
                and scored["logits"].shape==scored["log_probabilities"].shape==(len(fold["case_indices"]),2)
                and all(np.isfinite(scored[k]).all() for k in ("logits","log_probabilities"))
                and np.array_equal(scored["log_probabilities"],scored["logits"]-logsumexp(scored["logits"],axis=1,keepdims=True)),"Finite complete score columns; no decisions")
    return marker



BASE.head=NEWTON
BASE.check=check
BASE.complete_marker=complete_marker
BASE.completed_predictions=completed_predictions

def fit_predict(study):return BASE.fit_predict(study)

def evaluate(study):return BASE.evaluate(study)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','fit_predict','evaluate'))
    parser.add_argument('--study',type=Path,default=DEFAULT);parser.add_argument('--test-record',type=Path)
    args=parser.parse_args();start=time.perf_counter()
    try:result=prepare(args.study,test_record=args.test_record) if args.stage=='prepare' else globals()[args.stage](args.study)
    except Exception as error:
        if args.study.exists() and not (args.study/(args.stage+'_failure.json')).exists():
            save(args.study/(args.stage+'_failure.json'),{'status':'failed','error':str(error),'stage':args.stage,'wall_seconds':time.perf_counter()-start})
        raise
    print(result,flush=True)
