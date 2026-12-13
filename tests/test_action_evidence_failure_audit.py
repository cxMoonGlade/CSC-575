"""Small numerical-failure fixtures only; no optimizer or real score reads."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/"docs/research/whole_change_2026-12-08/action_evidence_failure_audit.py"
spec=importlib.util.spec_from_file_location("action_failure_test",SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture():
    x=np.array([[0.,0.],[1.,2.],[0.,0.],[1.,2.],[100.,200.],[200.,400.]])
    ids=np.array(["a","a","b","b","held","held"]);train=["a","b"];idx=np.arange(4)
    targets=np.array([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    stats=m.basis.group_statistics(x,np.ones(6),ids);w=m.basis.prepare_whitener(stats,train)
    h=m.ind.transformed(x[idx],w);theta=np.full((w["rank"]+1,2),.01)
    loss,gradient,support=m.ind.independent_loss_gradient(theta,h,targets,ids[idx],train)
    initial,ig,_=m.ind.independent_loss_gradient(np.zeros_like(theta),h,targets,ids[idx],train)
    report=dict(training_groups=train,backend="numpy",options=dict(ftol=0.,gtol=1e-6,maxiter=1000),
                accept_grad_inf=1e-6,initialization="zeros",candidate_theta=theta.tolist(),gradient=gradient.tolist(),
                grad_inf=float(np.max(np.abs(gradient))),shape=list(theta.shape),objective=loss,optimizer_objective=loss,
                backend_objective_abs_difference=0.,backend_gradient_max_abs_difference=0.,accepted=False,optimizer_success=True,
                group_support_seconds=support,initial_objective=initial,initial_grad_inf=float(np.max(np.abs(ig))),failure_kind="gradient_gate")
    return x,ids,idx,targets,train,[0,1],report


def test_failed_gradient_recomputed_without_optimizing_and_heldout_excluded():
    args=list(fixture());r=m.reconstruct_failed(*args)
    assert r["gradient_maxabs_difference"]==0. and r["independent_grad_inf"]>1e-6
    assert not r["combined_acceptance_passes"] and r["training_cases"]==4
    args[0][-2:]=1e20
    changed=m.reconstruct_failed(*args)
    assert changed["independent_grad_inf"]==r["independent_grad_inf"]


def test_optimizer_success_never_overrides_gradient_gate():
    *_,report=fixture();report["accepted"]=True
    with pytest.raises(ValueError,match="acceptance"):
        m.verify_report(report,["a","b"],accepted=True)


def test_nonfinite_report_and_wrong_group_rejected():
    *_,report=fixture();report["objective"]=float("nan")
    with pytest.raises(ValueError,match="Finite"):
        m.verify_report(report,["a","b"],accepted=False)
    *_,report=fixture()
    with pytest.raises(ValueError,match="rule"):
        m.verify_report(report,["a","held"],accepted=False)


def test_wrong_saved_gradient_cannot_pass_independent_reconstruction():
    args=list(fixture());report=args[-1]
    report["gradient"][0][0]+=.01
    report["grad_inf"]=float(np.max(np.abs(report["gradient"])))
    with pytest.raises(ValueError,match="gradient"):
        m.reconstruct_failed(*args)
