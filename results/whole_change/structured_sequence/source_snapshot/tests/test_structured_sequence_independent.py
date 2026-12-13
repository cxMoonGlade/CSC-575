"""Independent exhaustive paths check chain scores, product targets and group risk."""
from itertools import product
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
import structured_sequence_kernel as kernel
import structured_sequence as study


def enumerated(e,x,theta,q=None):
    e=np.asarray(e,float);x=np.asarray(x,float);theta=np.asarray(theta,float)
    paths=np.array(list(product(range(e.shape[1]),repeat=len(e))),int)
    features=np.zeros((len(paths),3))
    if len(e):features[:,0]=e[np.arange(len(e))[None,:],paths].sum(axis=1)
    if len(e)>1:
        change=paths[:,1:]!=paths[:,:-1]
        features[:,1]=change.sum(axis=1);features[:,2]=change@x
    values=features@theta;logz=float(logsumexp(values));moment=np.exp(values-logz)@features
    target=None
    if q is not None:
        weights=np.prod(np.asarray(q)[np.arange(len(e))[None,:],paths],axis=1)
        assert np.sum(weights)==pytest.approx(1.)
        target=weights@features
    return logz,moment,target


@pytest.mark.parametrize('theta',[[1.7,-.9,.8],[0.,0.,0.],[0.,4.,2.]])
def test_partition_and_target_match_enumeration_of_every_path(theta):
    e=np.array([[.8,.1,.3],[.4,.9,.2],[.3,.1,.7]])
    x=np.array([-.31,.27]);q=np.array([[.2,.7,.1],[1.,0.,0.],[.3,.2,.5]])
    logz,moment,target=enumerated(e,x,theta,q)
    actual_z,actual_moment=kernel.partition(e,x,np.asarray(theta))
    np.testing.assert_allclose(actual_z,logz,rtol=0,atol=1e-12)
    np.testing.assert_allclose(actual_moment,moment,rtol=0,atol=1e-12)
    np.testing.assert_allclose(kernel.expected_features(e,x,q),target,rtol=0,atol=1e-12)


def test_actual_24_state_extreme_identity_scores_do_not_lose_excluded_mass():
    e=np.zeros((3,24));e[:,0]=1.;x=np.array([-.25,.25]);theta=np.array([1000.,0.,1000.])
    expected_z,expected_moment,_=enumerated(e,x,theta)
    z,moment=kernel.partition(e,x,theta)
    assert np.isfinite(z) and np.isfinite(moment).all()
    np.testing.assert_allclose(z,expected_z,rtol=0,atol=1e-10)
    np.testing.assert_allclose(moment,expected_moment,rtol=0,atol=1e-10)


@pytest.mark.parametrize('beta',[-1000.,1000.])
def test_symmetric_chain_has_closed_form_partition_at_extreme_transition_cost(beta):
    n,k=4,24;e=np.zeros((n,k));x=np.zeros(n-1);theta=np.array([0.,beta,0.])
    z,moment=kernel.partition(e,x,theta)
    per_edge=float(np.logaddexp(0.,np.log(k-1)+beta))
    expected_change=(n-1)*np.exp(np.log(k-1)+beta-per_edge)
    assert z==pytest.approx(np.log(k)+(n-1)*per_edge,abs=1e-10)
    np.testing.assert_allclose(moment,[0.,expected_change,0.],rtol=0,atol=1e-10)


def test_single_cell_has_no_transition_and_soft_occupancy_targets():
    e=np.array([[.2,.7,.1]]);q=np.array([[.4,.1,.5]])
    theta=np.array([1.3,-70.,80.]);z,m=kernel.partition(e,np.array([]),theta)
    assert z==pytest.approx(logsumexp(theta[0]*e[0]))
    np.testing.assert_array_equal(m[1:],[0.,0.])
    np.testing.assert_allclose(kernel.expected_features(e,np.array([]),q),[float((e*q).sum()),0.,0.],atol=1e-15)


def toy_items():
    return [dict(group='g1',neural=np.array([[.8,.1],[.4,.7],[.3,.9],[.8,.2]]),rank=np.array([.2,.9,.6]),
                 blocks=[(0,2),(3,4)],q=np.array([[1.,0.],[.4,.6],[0.,0.],[0.,1.]])),
            dict(group='g1',neural=np.array([[.1,.6],[.2,.8]]),rank=np.array([.8]),blocks=[(0,2)],q=np.array([[.7,.3],[.2,.8]])),
            dict(group='g2',neural=np.array([[.2,.7],[.9,.1]]),rank=np.array([.4]),blocks=[(0,2)],q=np.array([[0.,1.],[1.,0.]]))]


def test_full_group_denominators_centering_and_expected_loss_gradient():
    items=toy_items();counts={'g1':5,'g2':2};center=study.training_mean(items,counts)
    expected_mu=(.2/5+.8/5+.4/2)/(1/5+1/5+1/2)
    assert center['mean']==pytest.approx(expected_mu)
    training=study.make_training(items,counts,center['mean']);theta=np.array([1.2,-.3,.7])
    expected_loss=.5*(theta@theta);expected_grad=theta.copy()
    for item in items:
        for lo,hi in item['blocks']:
            e=item['neural'][lo:hi];x=item['rank'][lo:hi-1]-expected_mu
            z,m,target=enumerated(e,x,theta,item['q'][lo:hi]);weight=1/counts[item['group']]
            expected_loss+=weight*(z-theta@target);expected_grad+=weight*(m-target)
    loss,grad=study.objective(theta,training,'E_P_sequence')
    assert loss==pytest.approx(expected_loss,abs=1e-12)
    np.testing.assert_allclose(grad,expected_grad,rtol=0,atol=1e-12)
    finite=[]
    for i in range(3):
        offset=np.eye(3)[i]*1e-6
        finite.append((study.objective(theta+offset,training,'E_P_sequence')[0]-study.objective(theta-offset,training,'E_P_sequence')[0])/2e-6)
    np.testing.assert_allclose(grad,finite,rtol=0,atol=2e-9)


def test_constant_projection_and_missing_values_cannot_split_continuity_penalty():
    items=toy_items()
    for item in items:item['rank'][:]=.75
    items[0]['rank'][0]=np.nan
    info=study.training_mean(items,{'g1':5,'g2':2})
    assert info['mean']==pytest.approx(.75,abs=1e-15)
    training=study.make_training(items,{'g1':5,'g2':2},info['mean'])
    assert all(np.allclose(x,0.,rtol=0,atol=1e-15) for _,x,_,_ in training)
    base=study.objective(np.array([1.2,-.4]),training,'E_sequence')
    joint=study.objective(np.array([1.2,-.4,0.]),training,'E_P_sequence')
    assert base[0]==joint[0]
    np.testing.assert_array_equal(base[1],joint[1][:2]);assert joint[1][2]==pytest.approx(0.,abs=1e-14)
    loss,grad=study.objective(np.array([1.2,-.4,.7]),training,'E_P_sequence')
    assert loss==pytest.approx(base[0]+.5*.7**2);assert grad[2]==pytest.approx(.7,abs=1e-14)


def test_no_finite_training_edges_and_zero_support_breaks_remain_explicit():
    items=toy_items()
    for item in items:item['rank'][:]=np.nan
    info=study.training_mean(items,{'g1':5,'g2':2})
    assert info['mean']==.5 and info['no_finite_edges']
    assert study.blocks([0.,.01,1.,0.,2.,0.])==[(1,3),(4,5)]
    assert study.blocks([0.,0.])==[]
    assert all(np.array_equal(x,np.zeros(len(x))) for _,x,_,_ in study.make_training(items,{'g1':5,'g2':2},info['mean']))


def test_projected_certificate_accepts_valid_bound_but_not_free_parameter_residual(monkeypatch):
    seen={}
    def fake_minimize(fun,start,args,jac,method,bounds,options):
        seen.update(start=start.copy(),bounds=bounds,options=options.copy())
        return SimpleNamespace(x=np.zeros(3),success=True,status=0,message='synthetic',nit=0,nfev=1)
    monkeypatch.setattr(study,'minimize',fake_minimize)
    monkeypatch.setattr(study,'objective',lambda *args:(1.,np.array([2.,0.,3.])))
    report=study.fit_one([], 'E_P_sequence')
    assert report['accepted'] and report['projected_gradient_inf']==0.
    np.testing.assert_array_equal(seen['start'],[1.,0.,0.])
    assert seen['options']==dict(ftol=1e-12,gtol=1e-8,maxiter=1000)
    monkeypatch.setattr(study,'objective',lambda *args:(1.,np.array([2.,1.0001e-6,3.])))
    assert not study.fit_one([],'E_P_sequence')['accepted']


def test_optimizer_unsuccessful_status_cannot_be_overridden_by_small_certificate(monkeypatch):
    def failed(*args,**kwargs):
        return SimpleNamespace(x=np.zeros(3),success=False,status=2,message='synthetic abnormal exit',nit=1,nfev=2)
    monkeypatch.setattr(study,'minimize',failed)
    monkeypatch.setattr(study,'objective',lambda *args:(1.,np.zeros(3)))
    report=study.fit_one([],'E_P_sequence')
    assert not report['accepted'] and report['projected_gradient_inf']==0.
    assert report['success'] is False and report['status']==2


def prediction_marker_fixture(tmp_path):
    records=[dict(id=f'r{i}',fit_group=f'g{i}',fold=i) for i in range(5)]
    study.save(tmp_path/'manifest.json',dict(records=records));study.save(tmp_path/'freeze.json',{})
    study.save(tmp_path/'target_complete.json',{})
    folder=tmp_path/'predictions';folder.mkdir();files=[]
    for fold in range(5):
        for method in study.METHODS:
            size=2 if method==study.METHODS[0] else 3
            report=dict(theta=[1.,0.,0.],gradient_active=[0.]*size,accepted=True,success=True,objective=1.,projected_gradient_inf=0.,
                fold=fold,method=method,options=study.OPTIONS,training_records=[f'r{i}' for i in range(5) if i!=fold],
                heldout_records=[f'r{fold}'],training_groups=[f'g{i}' for i in range(5) if i!=fold],center=dict(mean=.5))
            p=folder/f'fold_{fold}_{method}.json';study.save(p,report);files.append(p)
            p=folder/method/f'r{fold}.npz';p.parent.mkdir(exist_ok=True)
            np.savez(p,times=[0.,1.],path=[0,0],theta=[1.,0.,0.]);files.append(p)
    study.marker(tmp_path,'prediction',files,fits=10,output_paths=10,target_complete_sha256=study.digest(tmp_path/'target_complete.json'),heldout_outcomes_read=False)
    return records


@pytest.mark.parametrize('mutation',['omitted_path','invalid_certificate','leaked_training_record'])
def test_complete_prediction_barrier_validates_coverage_and_every_fit_before_targets(tmp_path,monkeypatch,mutation):
    records=prediction_marker_fixture(tmp_path);study.verify_marker(tmp_path,'prediction')
    marker=study.read(tmp_path/'prediction_complete.json')
    if mutation=='omitted_path':
        p=tmp_path/'predictions/E_sequence/r0.npz';del marker['artifacts'][study.relative(p)];p.unlink()
    else:
        p=tmp_path/'predictions/fold_0_E_P_sequence.json';fit=study.read(p)
        if mutation=='invalid_certificate':fit['gradient_active'][1]=1.00001e-6
        else:fit['training_records'].append('r0')
        study.save(p,fit);marker['artifacts'][study.relative(p)]=study.digest(p)
    study.save(tmp_path/'prediction_complete.json',marker)
    actual_verify=study.verify_marker
    monkeypatch.setattr(study,'check',lambda p:(dict(records=records),{}))
    monkeypatch.setattr(study,'verify_marker',lambda p,n:actual_verify(p,n) if n=='prediction' else {})
    monkeypatch.setattr(study,'load_item',lambda *args:pytest.fail('Heldout target loaded before complete certified predictions'))
    with pytest.raises(ValueError):study.evaluate(tmp_path)
    assert not (tmp_path/'evaluation').exists()


def test_first_optimizer_exception_is_preserved_without_completion(tmp_path,monkeypatch):
    records=[dict(id=f'r{i}',fit_group=f'g{i}',fold=i) for i in range(5)]
    monkeypatch.setattr(study,'check',lambda p:(dict(records=records),{}))
    monkeypatch.setattr(study,'verify_marker',lambda *args:{})
    monkeypatch.setattr(study,'read',lambda p:dict(positive_cells_by_group={f'g{i}':1 for i in range(5)}))
    monkeypatch.setattr(study,'load_item',lambda p,r,t:dict(group=r['fit_group'],neural=np.array([[.7,.3]]),rank=np.array([]),blocks=[(0,1)],q=np.array([[1.,0.]])))
    def fail(*args):raise FloatingPointError('synthetic nonfinite objective')
    monkeypatch.setattr(study,'fit_one',fail)
    with pytest.raises(FloatingPointError):study.fit_predict(tmp_path)
    import json
    failure=json.loads((tmp_path/'fit_failure.json').read_text())
    report=json.loads((tmp_path/'predictions/fold_0_E_sequence.json').read_text())
    assert failure['fold']==0 and report['exception_type']=='FloatingPointError' and not report['accepted']
    assert not (tmp_path/'prediction_complete.json').exists()
    assert not list((tmp_path/'predictions').rglob('*.npz'))
