"""Small synthetic checks of independent R2 certificates and lineage barriers."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('independent_action_r2_audit',HERE/'action_evidence_audit_r2.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
import action_evidence_newton as solver


@pytest.fixture
def fitted():
    h=np.column_stack((np.ones(6),[-2.,-1.,0.,.5,1.,2.]))
    y=np.array([[1.,0.],[1.,0.],[0.,0.],[.3,.7],[0.,1.],[0.,1.]])
    groups=np.array(['a']*3+['b']*3)
    return h,y,groups,solver.fit_softmax(h,y,groups,['a','b'])


def test_saved_newton_fit_checked_by_independent_matrix_math(fitted):
    h,y,groups,fit=fitted;report=fit['report']
    info=a.check_solver_report(report,fit['theta'],['a','b'])
    value,gradient,D=a.independent_loss_gradient(fit['theta'],h,y,groups,['a','b'])
    assert info['iteration_optimization_replayed'] is False
    assert info['reported_history_rows']==info['reported_iterations']+1
    assert value==pytest.approx(report['objective'],abs=1e-13)
    np.testing.assert_allclose(gradient,report['gradient'],rtol=0,atol=1e-14)
    assert D=={'a':2.,'b':3.}
    assert np.max(np.abs(gradient))<=1e-6


@pytest.mark.parametrize('mutate',[
    lambda r:r.update(solver_success=False),
    lambda r:r.update(optimizer_success=True),
    lambda r:r.update(initialization='warm_start'),
    lambda r:r['history'][1]['preceding_step'].update(alpha=.123),
    lambda r:r['history'][0].update(matrix_grad_inf=1e-7),
])
def test_numeric_completion_cannot_be_relabelled(fitted,mutate):
    _,_,_,fit=fitted;r=copy.deepcopy(fit['report']);mutate(r)
    with pytest.raises(ValueError):a.check_solver_report(r,fit['theta'],['a','b'])


def test_gate_no_tolerance_and_no_common_mode(fitted):
    _,_,_,fit=fitted;r=copy.deepcopy(fit['report'])
    r['gradient']=np.ones_like(fit['theta']).tolist()
    r['gradient']=(np.asarray(r['gradient'])*np.nextafter(1e-6,np.inf)).tolist()
    r['grad_inf']=float(np.max(np.abs(r['gradient'])))
    with pytest.raises(ValueError,match='Strict saved'):a.check_solver_report(r,fit['theta'],['a','b'])
    r=copy.deepcopy(fit['report']);theta=fit['theta']+1e-12;r['candidate_theta']=theta.tolist()
    with pytest.raises(ValueError,match='Centered original'):a.check_solver_report(r,theta,['a','b'])


def test_zero_update_stationary_case_retains_original_gate():
    fit=solver.fit_softmax(np.ones((2,1)),np.eye(2),np.array(['g','g']),['g'])
    assert a.check_solver_report(fit['report'],fit['theta'],['g'])['reported_iterations']==0
    assert fit['report']['initial_grad_inf']==0


def test_old_markers_and_new_markers_keep_distinct_freeze(tmp_path):
    parent=tmp_path/'r1';child=tmp_path/'r2';parent.mkdir();child.mkdir()
    a.io.save(parent/'freeze.json',{'generation':1})
    a.io.save(child/'freeze.json',{'parent_study':str(parent),'generation':2})
    payload=parent/'opaque.npz';payload.write_bytes(b'not a decoded score')
    expected={str(payload)};ledger={str(payload):a.io.digest(payload)}
    for name,generation in [('observations_complete.json',parent),('targets_complete.json',parent),('prediction_complete.json',child)]:
        a.io.save(child/name,{'status':'complete','freeze_sha256':a.io.digest(generation/'freeze.json'),'artifacts':ledger})
        assert a.load_stage(a.io.Inputs(),child,name,expected)['status']=='complete'
    changed=json.loads((child/'targets_complete.json').read_text());changed['freeze_sha256']=a.io.digest(child/'freeze.json')
    (child/'targets_complete.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='Completed source generation'):
        a.load_stage(a.io.Inputs(),child,'targets_complete.json',expected)


def test_missing_audited_parent_binding_rejects_before_partial_payload(tmp_path,monkeypatch):
    parent=tmp_path/'parent';child=tmp_path/'child';parent.mkdir();child.mkdir()
    a.io.save(parent/'freeze.json',{})
    frozen={'parent_study':str(parent),'inputs':{}}
    monkeypatch.setattr(a.io.Inputs,'arrays',lambda *args,**kw:pytest.fail('No partial archive may be decoded'))
    with pytest.raises(ValueError,match='two-generation input binding'):
        a.lineage(a.io.Inputs(),child,frozen)
