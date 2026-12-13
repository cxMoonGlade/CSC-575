"""R3 aligns the internal gradient stop with the unchanged CPU acceptance gate."""
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]/"docs/research/whole_change_2026-12-08"


def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


r2=load("cell_identity_head_r2")
r3=load("cell_identity_head_r3")


def test_exactly_one_internal_stop_literal_changes_and_old_sources_remain_intact():
    old=(HERE/"cell_identity_head_r2.py").read_bytes()
    new=(HERE/"cell_identity_head_r3.py").read_bytes()
    assert hashlib.sha256(old).hexdigest()=="ce9111cdd20fafd6584ec67b5f3a7c605ad9145c2f25bfbc13b9082cdc0d80ab"
    assert old.count(b'"gtol": 1e-8')==1
    assert new==old.replace(b'"gtol": 1e-8',b'"gtol": 1e-6')
    assert r3.OPTIONS=={"ftol":0.0,"gtol":1e-6,"maxiter":1000}
    assert r2.ACCEPT_GRAD_INF==r3.ACCEPT_GRAD_INF==r3.OPTIONS["gtol"]==1e-6


def test_synthetic_data_construction_is_byte_identical_to_r2():
    def construction(name):
        text=(HERE/name).read_text()
        return text[text.index("        rng = np.random.default_rng"):text.index('        costs["construction_seconds"]')]
    assert construction("cell_identity_head_r3_synthetic_fit.py")==construction("cell_identity_head_r2_synthetic_fit.py")
    text=(HERE/"cell_identity_head_r3_synthetic_fit.py").read_text()
    assert text.index("if generated != json.loads(PRIOR_INPUTS.read_text())") < text.index("fitted = head.fit_softmax")


def test_prior_synthetic_hash_snapshot_cannot_collide_with_new_generated_inputs(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    script=load("cell_identity_head_r3_synthetic_fit")
    prior=tmp_path/"prior/generated_inputs.json";prior.parent.mkdir();prior.write_text('{"X":"synthetic"}')
    source=tmp_path/"synthetic_source.py";source.write_text("# synthetic only\n")
    destination=tmp_path/"new";destination.mkdir()
    monkeypatch.setattr(script,"ROOT",tmp_path)
    monkeypatch.setattr(script,"PRIOR_INPUTS",prior)
    hashes=script.snapshot_sources((source,prior),destination)
    assert hashes["prior/generated_inputs.json"]==script.sha(prior)
    assert (destination/"prior_generated_inputs.json").read_bytes()==prior.read_bytes()
    assert not (destination/"generated_inputs.json").exists()
    script.save(destination/"generated_inputs.json",{"X":"synthetic"})


def test_same_whitener_loss_and_gradient_without_r2_fitting():
    x=np.array([[-1.,0.],[0.,2.],[1.,1.],[2.,-1.]])
    seconds=np.array([1.,2.,3.,4.]);groups=np.array(["a","a","b","b"])
    targets=np.array([[1.,0.],[.5,1.5],[0.,0.],[0.,0.]])
    outputs=[]
    for module in (r2,r3):
        w=module.prepare_whitener(module.group_statistics(x,seconds,groups),["a","b"])
        h=module.transform(x,w)
        t=module.prepare_targets(targets,groups,["a","b"])
        value,gradient=module.numpy_objective(np.linspace(-.2,.3,6),h,t["targets"])
        outputs.append((w,h,value,gradient))
    for key in ("mean","U","eigenvalues","all_eigenvalues"):
        np.testing.assert_array_equal(outputs[0][0][key],outputs[1][0][key])
    for index in (1,3):np.testing.assert_array_equal(outputs[0][index],outputs[1][index])
    assert outputs[0][2]==outputs[1][2]


def test_solver_always_receives_zero_initialization_and_no_callback_fallback(monkeypatch):
    calls=[]
    def solver(fun,x0,**kwargs):
        calls.append(x0.copy())
        assert kwargs=={"method":"L-BFGS-B","jac":True,"options":r3.OPTIONS}
        assert np.array_equal(x0,np.zeros_like(x0))
        value,_=fun(x0)
        return SimpleNamespace(x=x0.copy(),success=True,status=0,fun=value,nit=0,nfev=1,message="synthetic success")
    monkeypatch.setattr(r3,"minimize",solver)
    for _ in range(2):
        fitted=r3.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
        assert fitted["report"]["accepted"]
    assert len(calls)==2


def test_gpu_threshold_cannot_overrule_cpu_gate_even_by_a_small_difference(monkeypatch):
    def objective_factory(h,t,backend):
        return lambda theta:(1.,np.zeros_like(theta))
    def solver(fun,x0,**kwargs):
        # Common-class shift leaves CE gradient zero; ridge gradient equals x.
        x=np.full_like(x0,1e-6+1e-12)
        return SimpleNamespace(x=x,success=True,status=0,fun=1.,nit=1,nfev=1,message="backend gradient stop")
    monkeypatch.setattr(r3,"make_objective",objective_factory)
    monkeypatch.setattr(r3,"minimize",solver)
    with pytest.raises(r3.NumericalFitError) as error:
        r3.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
    assert error.value.report["failure_kind"]=="gradient_gate"
    assert error.value.report["grad_inf"]>1e-6


@pytest.mark.parametrize("case",["unsuccessful_stationary","nonfinite","exception"])
def test_other_failures_remain_rejected_once_without_retrospective_acceptance(monkeypatch,case):
    calls=[]
    def solver(fun,x0,**kwargs):
        calls.append(1)
        if case=="exception":raise RuntimeError("synthetic interruption")
        x=np.full_like(x0,np.nan) if case=="nonfinite" else np.zeros_like(x0)
        return SimpleNamespace(x=x,success=case=="nonfinite",status=2,fun=1.,nit=1,nfev=1,message="ABNORMAL")
    monkeypatch.setattr(r3,"minimize",solver)
    with pytest.raises(r3.NumericalFitError) as error:
        r3.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
    assert calls==[1] and error.value.report["accepted"] is False
    if case=="unsuccessful_stationary":
        assert error.value.report["grad_inf"]==0 and error.value.report["optimizer_success"] is False
    with pytest.raises(ValueError,match="accepted"):
        r3.predict(np.ones((1,1)),{"theta":np.zeros((1,2)),"report":error.value.report})


def test_small_cpu_fit_is_accepted_under_the_unchanged_gate():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    groups=np.array(["a","a","b","b"]);targets=np.array([[.8,.2],[.6,.4],[.4,.6],[.2,.8]])
    w=r3.prepare_whitener(r3.group_statistics(x,np.ones(4),groups),["a","b"])
    fitted=r3.fit_softmax(r3.transform(x,w),targets,groups,["a","b"])
    assert fitted["report"]["optimizer_success"] and fitted["report"]["grad_inf"]<=1e-6
    assert fitted["report"]["initial_objective"]==pytest.approx(2*np.log(2))
