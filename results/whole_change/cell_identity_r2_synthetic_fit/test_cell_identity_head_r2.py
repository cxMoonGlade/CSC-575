"""Synthetic checks that R2 changes only the positive function-stop tolerance."""
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]/"docs/research/whole_change_2026-12-08"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load("cell_identity_head")
r2 = load("cell_identity_head_r2")


def test_only_ftol_literal_differs_and_original_bytes_are_preserved():
    original = (HERE/"cell_identity_head.py").read_bytes()
    revised = (HERE/"cell_identity_head_r2.py").read_bytes()
    assert hashlib.sha256(original).hexdigest() == "bc2719e829d31e3fdb38e9a97703a7aa1e2c8149cdfa283622b26ffdedd03c4c"
    assert original.count(b'"ftol": 1e-12') == 1
    assert revised == original.replace(b'"ftol": 1e-12', b'"ftol": 0.0')
    assert r2.OPTIONS == {"ftol": 0.0, "gtol": 1e-8, "maxiter": 1000}
    assert r2.ACCEPT_GRAD_INF == old.ACCEPT_GRAD_INF == 1e-6


def test_same_representation_targets_objective_and_gradient_without_running_r1_fit():
    x = np.array([[-2.,1.],[-1.,-1.],[0.,2.],[1.,0.],[2.,1.],[3.,-2.]])
    seconds = np.array([1.,2.,3.,4.,1.,3.]); groups = np.array(["a"]*4+["b"]*2)
    targets = np.array([[1.,0.,0.],[.5,1.,0.],[0.,2.,1.],[0.,0.,4.],[0.,0.,0.],[0.,0.,0.]])
    products = []
    for module in (old,r2):
        w = module.prepare_whitener(module.group_statistics(x,seconds,groups),["a","b"])
        h = module.transform(x,w)
        t = module.prepare_targets(targets,groups,["a","b"])
        value, gradient = module.numpy_objective(np.linspace(-.2,.3,h.shape[1]*3),h,t["targets"])
        products.append((w,h,t,value,gradient))
    for key in ("mean","U","eigenvalues","all_eigenvalues"):
        np.testing.assert_array_equal(products[0][0][key],products[1][0][key])
    for index in (1,4): np.testing.assert_array_equal(products[0][index],products[1][index])
    assert products[0][3] == products[1][3]
    assert products[1][2]["D"]["b"] == 0


def test_every_call_starts_at_zero_with_same_fixed_options_and_no_bounds(monkeypatch):
    starts = []
    def solver(fun, initial, **kwargs):
        starts.append(initial.copy())
        assert kwargs == {"method":"L-BFGS-B", "jac":True, "options":r2.OPTIONS}
        assert np.array_equal(initial,np.zeros_like(initial))
        value,_ = fun(initial)
        return SimpleNamespace(x=initial.copy(),success=True,status=0,fun=value,nit=0,nfev=1,message="stationary synthetic")
    monkeypatch.setattr(r2,"minimize",solver)
    for _ in range(2):
        result = r2.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
        assert result["report"]["accepted"] and result["report"]["initialization"] == "zeros"
    assert len(starts) == 2


@pytest.mark.parametrize("kind",["function_equality_bad_gradient","nonfinite","optimizer_unsuccessful","exception"])
def test_one_attempt_failure_keeps_original_gate_and_forbids_prediction(monkeypatch,kind):
    calls = []
    def solver(fun, initial, **kwargs):
        calls.append(1)
        if kind == "exception": raise RuntimeError("fixed synthetic interruption")
        x = np.full_like(initial,np.nan) if kind == "nonfinite" else np.ones_like(initial)
        return SimpleNamespace(x=x,success=kind!="optimizer_unsuccessful",status=0,fun=1.,nit=1,nfev=1,
                               message="RELATIVE REDUCTION OF F <= FACTR*EPSMCH")
    monkeypatch.setattr(r2,"minimize",solver)
    with pytest.raises(r2.NumericalFitError) as error:
        r2.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
    assert calls == [1] and error.value.report["accepted"] is False
    assert error.value.report["accept_grad_inf"] == 1e-6
    with pytest.raises(ValueError,match="accepted"):
        r2.predict(np.ones((1,1)),{"theta":np.zeros((1,2)),"report":error.value.report})


def test_small_cpu_fit_reaches_unchanged_gate_and_zero_start():
    x = np.array([[-2.],[-1.],[1.],[2.]])
    seconds = np.ones(4);groups = np.array(["a","a","b","b"])
    target = np.array([[.8,.2],[.6,.4],[.4,.6],[.2,.8]])
    w = r2.prepare_whitener(r2.group_statistics(x,seconds,groups),["a","b"])
    fitted = r2.fit_softmax(r2.transform(x,w),target,groups,["a","b"])
    assert fitted["report"]["accepted"] and fitted["report"]["grad_inf"] <= 1e-6
    assert fitted["report"]["initial_objective"] == pytest.approx(2*np.log(2))
