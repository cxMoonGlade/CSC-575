import copy
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
sys.path.insert(0,str(HERE))
import structured_sequence_audit as a


def exhaustive(E,x,theta,q=None):
    features=[];target=[]
    for p in itertools.product(range(E.shape[1]),repeat=len(E)):
        change=np.array([u!=v for u,v in zip(p,p[1:])])
        features.append([sum(E[i,k] for i,k in enumerate(p)),sum(change),float(x@change)])
        if q is not None:target.append(np.prod([q[i,k] for i,k in enumerate(p)]))
    F=np.asarray(features);scores=F@theta;z=logsumexp(scores)
    return z,np.exp(scores-z)@F,None if q is None else np.asarray(target)@F


@pytest.mark.parametrize('k,n,theta',[(2,4,[.8,-.7,1.]),(24,2,[.3,2.,.2]),(3,3,[1.,-1000.,.7]),(3,3,[2.,1000.,.7]),(2,1,[2.,4.,3.])])
def test_dense_explicit_chain_matches_exhaustive(k,n,theta):
    rng=np.random.default_rng(12);E=rng.normal(size=(n,k));x=rng.normal(size=n-1);theta=np.asarray(theta)
    z,g,_=exhaustive(E,x,theta);actual,grad=a.dense_partition(E,x,theta)
    assert actual==pytest.approx(z,abs=2e-12)
    np.testing.assert_allclose(grad,g,rtol=0,atol=2e-11)
    path=a.map_path(E,x,theta)
    energy=theta[0]*E[np.arange(n),path].sum()+sum((theta[1]+theta[2]*x[i])*(path[i]!=path[i+1]) for i in range(n-1))
    best=max(theta[0]*sum(E[i,c] for i,c in enumerate(p))+sum((theta[1]+theta[2]*x[i])*(p[i]!=p[i+1]) for i in range(n-1)) for p in itertools.product(range(k),repeat=n))
    assert energy==pytest.approx(best,abs=1e-12)


def test_mixed_product_targets_and_gradient():
    E=np.array([[.2,.8],[.6,.3],[.7,.1]]);x=np.array([-.3,.4]);q=np.array([[.25,.75],[.6,.4],[.1,.9]]);t=np.array([.4,-.8,.3])
    _,_,expected=exhaustive(E,x,t,q)
    np.testing.assert_allclose(a.target_moment(E,x,q),expected,rtol=0,atol=1e-14)
    item=dict(neural=E,rank=x+.5,q=q,blocks=np.array([[0,3]]),group='g')
    value,grad=a.objective([item],{'g':3},t,.5)
    for j in range(3):
        d=np.eye(3)[j]*1e-5
        numeric=(a.objective([item],{'g':3},t+d,.5)[0]-a.objective([item],{'g':3},t-d,.5)[0])/2e-5
        assert numeric==pytest.approx(grad[j],abs=1e-9)
    assert np.isfinite(value)


def test_zero_and_partial_support_blocks_do_not_bridge_unknowns():
    seconds=np.array([[0.,0.],[.01,.03],[0.,0.],[1.,0.],[0.,1.]])
    q,spans,support=a.target_arrays(seconds)
    np.testing.assert_array_equal(spans,[[1,2],[3,5]])
    np.testing.assert_array_equal(q[[0,2]],0)
    np.testing.assert_allclose(q[1],[.25,.75])
    with pytest.raises(ValueError):a.target_arrays(np.array([[0.,-1.]]))
    with pytest.raises(ValueError):a.target_moment(np.zeros((1,2)),np.empty(0),np.zeros((1,2)))
    assert a.dense_partition(np.zeros((0,2)),np.empty(0),np.zeros(3))[0]==0
    np.testing.assert_array_equal(a.map_path(np.zeros((4,3)),np.zeros(3),np.zeros(3)),np.zeros(4,int))


def test_group_center_ignores_unknown_edges_and_missing_and_no_edge_case():
    items=[dict(rank=np.array([.2,.99,.8]),blocks=np.array([[0,2],[3,4]]),group='a'),
           dict(rank=np.array([.8,np.nan]),blocks=np.array([[0,3]]),group='b')]
    center=a.center(items,{'a':3,'b':6})
    assert center['mean']==pytest.approx((.2/3+.8/6)/(1/3+1/6))
    assert center['finite_edges']==2 and center['missing_edges']==1
    assert abs(center['weighted_centered_sum'])<1e-16
    no=a.center([dict(rank=np.array([np.nan]),blocks=np.array([[0,2]]),group='z')],{'z':2})
    assert no['mean']==.5 and no['no_finite_edges']


def test_constant_centered_cue_cannot_reduce_ridge_by_splitting():
    item=dict(neural=np.array([[1.,0.],[0.,1.]]),rank=np.array([.7]),blocks=np.array([[0,2]]),q=np.eye(2),group='g')
    mu=a.center([item],{'g':2})['mean']
    base,_=a.objective([item],{'g':2},np.array([1.,-.5,0.]),mu)
    joint,g=a.objective([item],{'g':2},np.array([1.,-.5,2.]),mu)
    assert joint-base==pytest.approx(2.) and g[2]==2.


def test_hierarchy_group_average_omissions_and_unknown_group():
    groups=[dict(group=f'{d}{i}',dataset=d,fold=i) for d in ('klangio','idmt') for i in range(3)]
    rows=[]
    for g in groups:
        n=0 if g['fold']==2 else 1 if g['fold']==0 else 100
        for m,loss in zip(a.METHODS,[2.,1.]):rows.append(dict(group=g['group'],method=m,positive_cells=n,block_nll=n*loss))
    report=a.summarize(rows,groups)
    assert report['primary_passes'] and len(report['datasets'][0]['omissions'])==2
    assert sum(g['delta'] is None for g in report['groups'])==2
    rows[3]['block_nll']=300.
    assert not a.summarize(rows,groups)['primary_passes']


def fit_fixture():
    records=[dict(id='train',fold=0,fit_group='g0'),dict(id='held',fold=1,fit_group='g1')]
    fit=dict(fold=1,method=a.METHODS[0],training_records=['train'],heldout_records=['held'],training_groups=['g0'],
             theta=[1.,0.,0.],gradient_active=[0.,0.],options=a.OPTIONS,initial=[1.,0.],accepted=True,success=True,status=0,
             objective=2.,projected_gradient_inf=0.)
    return records,fit


@pytest.mark.parametrize('mutation',['target_leak','failed_success','wrong_options','finite','gradient_gate'])
def test_fit_semantic_tampering_rejected(mutation):
    records,fit=fit_fixture();a.validate_fit(fit,1,a.METHODS[0],records)
    if mutation=='target_leak':fit['training_records'].append('held')
    elif mutation=='failed_success':fit['success']=False
    elif mutation=='wrong_options':fit['options']={**a.OPTIONS,'gtol':1e-6}
    elif mutation=='finite':fit['theta'][0]=np.nan
    else:fit['gradient_active'][0]=1.00001e-6;fit['projected_gradient_inf']=a.residual(np.array(fit['theta']),np.array(fit['gradient_active']),2)
    with pytest.raises(ValueError):a.validate_fit(fit,1,a.METHODS[0],records)


def test_free_beta_and_active_boundary_kkt_are_not_mixed():
    assert a.residual(np.array([0.,-2.,0.]),np.array([3.,0.,1.]),3)==0.
    assert a.residual(np.array([0.,-2.,0.]),np.array([3.,-.1,1.]),3)==pytest.approx(.1)


def test_marker_rejects_hash_valid_but_incomplete_inventory(tmp_path):
    study=tmp_path/'study';folder=study/'observations';folder.mkdir(parents=True)
    a.save(study/'freeze.json',{})
    file=folder/'a.npz';file.write_bytes(b'not read')
    marker=dict(status='complete',freeze_sha256=a.digest(study/'freeze.json'),artifacts={a.relative(file):a.digest(file)})
    a.save(study/'observation_complete.json',marker)
    with pytest.raises(ValueError,match='inventory'):
        a.completed(study,{'records':[{'id':'a'}]},a.Inputs())


def test_comparison_checks_nulls_ids_and_numeric_changes():
    a.compare_tree({'null':None,'n':2,'v':.2},{'null':None,'n':2,'v':.2})
    for bad in ({'null':0,'n':2,'v':.2},{'null':None,'n':3,'v':.2},{'null':None,'n':2,'v':.21}):
        with pytest.raises(ValueError):a.compare_tree(bad,{'null':None,'n':2,'v':.2})


def test_process_cost_requires_all_unique_fields(tmp_path):
    path=tmp_path/'time.txt';text='elapsed_seconds=1\nuser_seconds=.2\nsystem_seconds=.1\nmax_rss_kib=12\nexit_status=0\n';path.write_text(text)
    assert a.parse_timer(path)['elapsed_seconds']==1
    for altered in (text+'exit_status=0\n',text.replace('user_seconds=.2\n',''),text.replace('exit_status=0','exit_status=1')):
        path.write_text(altered)
        with pytest.raises(ValueError):a.parse_timer(path)
