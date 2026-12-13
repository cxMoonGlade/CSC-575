"""Synthetic checks of the fixed linear readout's estimand and numerics."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/cell_identity_head.py"
SPEC = importlib.util.spec_from_file_location("cell_identity_head", PATH)
head = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(head)


def fixture():
    x = np.array([[-2., 1.], [-1., -1.], [0., 2.], [1., 0.], [2., 1.], [3., -2.]])
    seconds = np.array([1., 2., 3., 4., 1., 3.])
    groups = np.array(["a"]*4+["b"]*2)
    targets = np.array([[1.,0.,0.], [.5,1.,0.], [0.,2.,1.], [0.,0.,4.], [.5,.5,0.], [1.,1.,1.]])
    return x, seconds, groups, targets


def train(x, seconds, groups, targets):
    stats = head.group_statistics(x, seconds, groups)
    w = head.prepare_whitener(stats, sorted(stats))
    h = head.transform(x, w)
    fit = head.fit_softmax(h, targets, groups, sorted(stats))
    return w, fit


def test_whitened_empirical_moment_is_identity_with_equal_groups():
    x, seconds, groups, _ = fixture()
    stats = head.group_statistics(x, seconds, groups)
    w = head.prepare_whitener(stats, ["a", "b"])
    h = head.transform(x, w)
    weights = np.where(groups == "a", seconds/10, seconds/4)/2
    np.testing.assert_allclose(h.T @ (weights[:, None]*h), np.eye(3), atol=2e-15)
    np.testing.assert_allclose(w["mean"], weights@x, atol=1e-15)
    assert w["training_group_seconds"] == {"a":10., "b":4.}


def test_subblock_statistics_equal_direct_calculation():
    x, seconds, groups, _ = fixture()
    all_stats = head.group_statistics(np.c_[x, x[:, 0]*2], seconds, groups)
    sliced = head.subset_group_statistics(all_stats, np.array([0, 2]))
    direct = head.group_statistics(np.c_[x[:, 0], x[:, 0]*2], seconds, groups)
    for key in direct:
        for name in ("mean", "cov"):
            np.testing.assert_allclose(sliced[key][name], direct[key][name], atol=1e-15)


def test_zero_reference_group_still_changes_input_distribution():
    x, seconds, groups, targets = fixture()
    targets[groups == "b"] = 0
    prepared = head.prepare_targets(targets, groups, ["a", "b"])
    assert prepared["D"]["b"] == 0 and prepared["zero_support_groups"] == 1
    assert np.all(prepared["targets"][groups == "b"] == 0)
    stats = head.group_statistics(x, seconds, groups)
    a = head.prepare_whitener(stats, ["a"])
    both = head.prepare_whitener(stats, ["a", "b"])
    assert not np.allclose(a["mean"], both["mean"])


def test_mixed_targets_group_normalization_not_event_or_duration_average():
    _, _, groups, targets = fixture()
    prepared = head.prepare_targets(targets, groups, ["a", "b"])
    for key in ("a", "b"):
        assert prepared["targets"][groups == key].sum() == pytest.approx(1.)
    np.testing.assert_allclose(prepared["targets"][1], targets[1]/9.5)
    h = np.ones((len(groups), 1))
    value, grad = head.numpy_objective(np.zeros(3), h, prepared["targets"])
    assert value == pytest.approx(2*np.log(3))
    np.testing.assert_allclose(grad, 2/3-prepared["targets"].sum(axis=0))


def test_analytic_gradient_against_finite_differences():
    x, seconds, groups, targets = fixture()
    w = head.prepare_whitener(head.group_statistics(x, seconds, groups), ["a", "b"])
    h = head.transform(x, w)
    t = head.prepare_targets(targets, groups, ["a", "b"])["targets"]
    theta = np.linspace(-.35, .42, h.shape[1]*3)
    _, analytic = head.numpy_objective(theta, h, t)
    numerical = np.empty_like(theta)
    for i in range(len(theta)):
        delta = np.eye(1, len(theta), i).ravel()*1e-6
        numerical[i] = (head.numpy_objective(theta+delta, h, t)[0]-head.numpy_objective(theta-delta, h, t)[0])/2e-6
    np.testing.assert_allclose(analytic, numerical, atol=5e-10, rtol=5e-9)


def test_energy_penalty_equals_duration_weighted_logit_energy():
    x, seconds, groups, _ = fixture()
    w = head.prepare_whitener(head.group_statistics(x, seconds, groups), ["a", "b"])
    h = head.transform(x, w)
    theta = np.arange(9).reshape(3,3)/7
    weights = np.where(groups == "a", seconds/10, seconds/4)/2
    assert np.sum(weights[:, None]*(h@theta)**2) == pytest.approx(np.sum(theta**2), abs=3e-14)


@pytest.mark.parametrize("mapping", [lambda x: np.c_[x,x], lambda x: np.c_[x,2*x[:,0]-x[:,1], 3*x[:,1]+4]])
def test_global_linear_redundancy_preserves_fitted_predictions(mapping):
    x, seconds, groups, targets = fixture()
    w1, fit1 = train(x, seconds, groups, targets)
    w2, fit2 = train(mapping(x), seconds, groups, targets)
    query = np.array([[-3.,.5], [.2,1.4], [4.,-2.5]])
    p1 = head.predict(head.transform(query,w1),fit1)
    p2 = head.predict(head.transform(mapping(query),w2),fit2)
    assert w1["rank"] == w2["rank"] == 2
    np.testing.assert_allclose(p1["logits"],p2["logits"],atol=1e-7)
    np.testing.assert_array_equal(p1["path"],p2["path"])
    assert fit1["report"]["objective"] == pytest.approx(fit2["report"]["objective"],abs=1e-12)


def test_training_only_collinearity_does_not_guarantee_test_invariance():
    x = np.array([[-1.],[-.5],[.5],[1.]])
    groups = np.array(["a","a","b","b"])
    targets = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    w1, f1 = train(x,np.ones(4),groups,targets)
    w2, f2 = train(np.c_[x,x],np.ones(4),groups,targets)
    p1 = head.predict(head.transform([[1.]],w1),f1)["probabilities"]
    p2 = head.predict(head.transform([[1.,-1.]],w2),f2)["probabilities"]
    assert p1[0,1] > .6
    np.testing.assert_allclose(p2,[[.5,.5]],atol=1e-14)


def test_constant_features_rank_zero_and_uniform_zero_target_fit():
    x = np.ones((3,2))*7
    groups = np.array(["a","a","b"])
    w, fit = train(x,np.ones(3),groups,np.zeros((3,24)))
    assert w["rank"] == 0
    pred = head.predict(head.transform([[100.,-100.]],w),fit)
    np.testing.assert_array_equal(pred["path"],[0])
    np.testing.assert_array_equal(pred["top_tie_count"],[24])
    assert fit["report"]["objective"] == 0


def test_zero_duration_rows_have_no_whitening_weight():
    x = np.array([[0.],[1.],[1e8]])
    stats = head.group_statistics(x,[1.,1.,0.],["a"]*3)
    assert stats["a"]["T"] == 2
    np.testing.assert_array_equal(stats["a"]["mean"],[.5])
    np.testing.assert_array_equal(stats["a"]["cov"],[[.25]])
    with pytest.raises(ValueError,match="duration is undefined"):
        head.group_statistics(x,[0.,0.,0.],["a"]*3)


def test_negative_covariance_fails_and_cutoff_is_reported():
    base = {"T":1.,"mean":np.zeros(2),"cov":np.diag([1.,-1e-3]),"rows":2}
    with pytest.raises(ValueError,match="negative"):
        head.prepare_whitener({"a":base},["a"])
    base["cov"] = np.diag([1.,1e-18])
    w = head.prepare_whitener({"a":base},["a"])
    assert w["tol"] == np.finfo(float).eps*2
    assert w["rank"] == 1


def test_heldout_statistics_never_accessed_and_targets_cannot_be_included():
    x, seconds, groups, targets = fixture()
    stats = head.group_statistics(x,seconds,groups)
    class Guard(dict):
        def __getitem__(self,key):
            assert key != "heldout", "heldout statistic was accessed"
            return super().__getitem__(key)
        def __iter__(self):
            raise AssertionError("iteration could expose heldout moments")
    w = head.prepare_whitener(Guard({**stats,"heldout":None}),["a","b"])
    h = head.transform(x,w)
    with pytest.raises(ValueError,match="prescribed training groups"):
        head.fit_softmax(h,targets,groups,["a"])


def test_excluding_group_leaves_fit_invariant_to_its_features_and_targets():
    x, seconds, groups, targets = fixture()
    extended_x = np.r_[x,[[100.,100.]]]
    extended_t = np.r_[targets,[[1000.,0.,0.]]]
    extended_g = np.r_[groups,["heldout"]]
    def fit(z,t):
        stats = head.group_statistics(z,np.r_[seconds,1.],extended_g)
        w = head.prepare_whitener(stats,["a","b"])
        keep = extended_g != "heldout"
        return w,head.fit_softmax(head.transform(z[keep],w),t[keep],extended_g[keep],["a","b"])
    w1,f1 = fit(extended_x,extended_t)
    extended_x[-1]=[-1e9,1e9];extended_t[-1]=[0.,0.,1e9]
    w2,f2 = fit(extended_x,extended_t)
    np.testing.assert_array_equal(w1["mean"],w2["mean"])
    np.testing.assert_array_equal(w1["U"],w2["U"])
    np.testing.assert_array_equal(f1["theta"],f2["theta"])


@pytest.mark.parametrize("kind",["nonfinite","success_bad_gradient","unsuccessful"])
def test_failed_solver_never_returns_predictable_fit(monkeypatch,kind):
    def broken(fun,x0,**kwargs):
        x = np.full_like(x0,np.nan) if kind=="nonfinite" else np.ones_like(x0)
        return SimpleNamespace(x=x,success=kind!="unsuccessful",status=0,fun=0.,nit=1,nfev=1,message="synthetic failure")
    monkeypatch.setattr(head,"minimize",broken)
    with pytest.raises(head.NumericalFitError) as error:
        head.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
    assert error.value.report["accepted"] is False
    import json
    json.dumps(error.value.report,allow_nan=False)
    with pytest.raises(ValueError,match="accepted"):
        head.predict(np.ones((1,1)),{"theta":np.zeros((1,2)),"report":error.value.report})


def test_solver_exception_preserved(monkeypatch):
    def broken(*args,**kwargs):
        raise RuntimeError("synthetic backend interruption")
    monkeypatch.setattr(head,"minimize",broken)
    with pytest.raises(head.NumericalFitError) as error:
        head.fit_softmax(np.ones((2,1)),np.eye(2),["a","b"],["a","b"])
    assert error.value.report["failure_kind"] == "solver_exception"


def test_logits_choose_class_even_if_softmax_underflows():
    fit={"theta":np.array([[0.,-1000.,-999.]]),"report":{"accepted":True}}
    pred=head.predict(np.ones((2,1)),fit)
    assert np.all(np.isfinite(pred["log_probabilities"]))
    assert pred["probabilities"][0,1] == pred["probabilities"][0,2] == 0
    np.testing.assert_array_equal(pred["path"],[0,0])
    np.testing.assert_array_equal(pred["top_tie_count"],[1,1])


def test_strong_convexity_gradient_bounds_and_common_class_direction():
    x,seconds,groups,targets=fixture()
    w,fit=train(x,seconds,groups,targets)
    h=head.transform(x,w);t=head.prepare_targets(targets,groups,["a","b"])["targets"]
    theta=fit["theta"].ravel();base,_=head.numpy_objective(theta,h,t)
    perturb=np.linspace(-.1,.1,len(theta));value,gradient=head.numpy_objective(theta+perturb,h,t)
    assert np.linalg.norm(perturb) <= np.linalg.norm(gradient)+fit["report"]["parameter_error_l2_bound"]+1e-12
    assert value-base <= .5*np.dot(gradient,gradient)+1e-12
    np.testing.assert_allclose(fit["theta"].sum(axis=1),0,atol=1e-14)


def test_cuda_small_fit_matches_cpu_when_available():
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    x,seconds,groups,targets=fixture()
    w,cpu=train(x,seconds,groups,targets)
    h=head.transform(x,w)
    gpu=head.fit_softmax(h,targets,groups,["a","b"],backend="torch")
    assert gpu["report"]["accepted"]
    assert gpu["report"]["grad_inf"]<=1e-6
    assert gpu["report"]["backend_gradient_max_abs_difference"]<1e-12
    np.testing.assert_allclose(head.predict(h,cpu)["logits"],head.predict(h,gpu)["logits"],atol=1e-9)
