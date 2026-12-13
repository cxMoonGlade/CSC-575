"""Synthetic equivalence, descent and unchanged acceptance for the Newton repair."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
sys.path.insert(0,str(HERE))
import action_evidence_newton as n


def fixture():
    h=np.column_stack((np.ones(7),np.array([-2.,-1.,-.3,0.,.4,1.,2.]),np.array([1.,0.,2.,1.,0.,-1.,.5])))
    y=np.array([[1.,0.],[.2,.8],[0.,0.],[0.,1.],[.7,.3],[1.,0.],[0.,1.]])
    return h,y


def test_centered_and_common_mode_objective_gradient_equivalence():
    h,y=fixture();w=np.array([.2,-.3,.4]);u=np.array([.3,.1,-.2])
    value,g,H=n.binary_derivatives(w,h,y)
    theta=n.centered_theta(w)
    baseline,gradient=n.numpy_objective(theta,h,y)
    np.testing.assert_allclose(value,baseline,atol=2e-15)
    np.testing.assert_allclose(gradient.reshape(theta.shape),np.column_stack((-g,g)),atol=2e-15)
    common,_=n.numpy_objective(theta+u[:,None],h,y)
    assert common==pytest.approx(value+np.dot(u,u),abs=3e-15)
    assert np.linalg.eigvalsh(H)[0]>=.5


def test_gradient_hessian_finite_differences():
    h,y=fixture();w=np.array([.2,-.3,.4]);value,g,H=n.binary_derivatives(w,h,y);step=1e-5
    for j in range(len(w)):
        shift=np.eye(len(w))[j]*step
        plus,gp,_=n.binary_derivatives(w+shift,h,y);minus,gm,_=n.binary_derivatives(w-shift,h,y)
        assert (plus-minus)/(2*step)==pytest.approx(g[j],abs=1e-9)
        np.testing.assert_allclose((gp-gm)/(2*step),H[:,j],atol=1e-9,rtol=0)


def test_analytic_step_bound_with_neutral_rows_and_no_line_search():
    h,y=fixture();w=np.array([.8,-1.1,.4]);value,g,H=n.binary_derivatives(w,h,y)
    step,info=n.newton_step(h,g,H);updated,_,_=n.binary_derivatives(w+step,h,y)
    R,alpha=info['R'],info['alpha'];lam=info['newton_decrement_squared']
    bound=lam*(-alpha+(np.expm1(alpha*R)-alpha*R)/R**2)
    assert info['gradient_dot_direction']<0 and 0<alpha<=1 and bound<0
    assert updated-value<=bound+1e-13
    assert alpha==np.log1p(R)/R


def test_zero_radius_and_function_value_tie_do_not_define_acceptance():
    step,info=n.newton_step(np.zeros((2,1)),np.array([1e-12]),np.array([[.5]]))
    assert info['R']==0 and info['alpha']==1 and step[0]==-2e-12
    h=np.column_stack((np.ones(2),np.zeros(2))); y=np.eye(2)*.5;w=np.array([0.,1e-9])
    loss,g,H=n.binary_derivatives(w,h,y);delta,_=n.newton_step(h,g,H)
    after,_,_=n.binary_derivatives(w+delta,h,y)
    assert loss==after  # Rounded equal objectives do not suppress the analytic step.
    assert np.linalg.norm(w+delta)<np.linalg.norm(w)


def test_original_matrix_gradient_gate_is_authoritative(monkeypatch):
    original=n.numpy_objective
    def fake(theta,h,y):
        value,gradient=original(theta,h,y)
        return value,np.ones_like(gradient)*1.01e-6
    monkeypatch.setattr(n,'numpy_objective',fake)
    with pytest.raises(n.NumericalFitError) as error:
        n.fit_softmax(np.ones((2,1)),np.eye(2),np.array(['g','g']),['g'])
    assert error.value.report['accepted'] is False
    assert error.value.report['grad_inf']>n.ACCEPT_GRAD_INF


def test_neutral_group_retained_zero_loss_and_zero_init_success():
    h=np.ones((4,1)); y=np.array([[1.,0.],[0.,1.],[0.,0.],[0.,0.]])
    result=n.fit_softmax(h,y,np.array(['a','a','neutral','neutral']),['a','neutral'])
    r=result['report']
    assert r['iterations']==0 and r['solver_success'] and r['accepted']
    assert r['group_support_seconds']=={'a':2.,'neutral':0.}
    assert 'optimizer_success' not in r and 'optimizer_status' not in r
    np.testing.assert_array_equal(result['theta'],np.zeros((1,2)))


def test_fixed_solver_converges_on_mixed_synthetic_targets():
    h,y=fixture();groups=np.array(['a']*3+['b']*4)
    result=n.fit_softmax(h,y,groups,['a','b']);r=result['report']
    assert r['accepted'] and r['solver_success'] and r['iterations']>0
    target=n.prepare_targets(y,groups,['a','b'])['targets']
    loss,gradient=n.numpy_objective(result['theta'],h,target)
    assert r['objective']==loss and r['grad_inf']==np.max(np.abs(gradient))<=1e-6
    np.testing.assert_array_equal(result['theta'][:,0],-result['theta'][:,1])
    assert all(row['preceding_step']['alpha']<=1 for row in r['history'][1:])


def test_exhaustion_and_invalid_direction_are_failures(monkeypatch):
    h,y=fixture();monkeypatch.setattr(n,'OPTIONS',dict(n.OPTIONS,maxiter=0))
    with pytest.raises(n.NumericalFitError,match='iteration_limit'):
        n.fit_softmax(h,y,np.array(['g']*len(h)),['g'])
    with pytest.raises(FloatingPointError,match='strict descent'):
        n.newton_step(np.ones((1,1)),np.zeros(1),np.eye(1))


def test_duplicate_coordinates_preserve_functional_norm_and_predictions():
    x=np.array([[-2.],[-1.],[.5],[2.]]);groups=np.array(['a','a','b','b']);y=np.array([[1,0],[.2,.8],[0,1],[1,0.]])
    results=[]
    for values in [x,np.column_stack((x,x))]:
        white=n.prepare_whitener(n.group_statistics(values,np.ones(4),groups),['a','b'])
        h=n.transform(values,white);fit=n.fit_softmax(h,y,groups,['a','b'])
        results.append((h@fit['theta'],.5*np.sum(fit['theta']**2)))
    np.testing.assert_allclose(results[0][0],results[1][0],atol=1e-13,rtol=0)
    assert results[0][1]==pytest.approx(results[1][1],abs=1e-14)
