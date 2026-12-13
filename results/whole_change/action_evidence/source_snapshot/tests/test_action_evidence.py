"""Synthetic action representations, conditional losses and grouped fit boundaries."""
import copy
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/"docs/research/whole_change_2026-12-08/action_evidence.py"
spec=importlib.util.spec_from_file_location("action_evidence_test",SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def native_fixture():
    times=np.array([.25,.5,1.,2.,3.]); end=np.r_[times[1:],4.]
    states=np.array([0,0,1,0,0]); E=np.zeros((5,24)); P=np.zeros((5,24))
    E[np.arange(5),states]=5.; E[:,2]=[2.,1.,3.,1.,2.]
    P[:,0]=[4.,2.,1.,3.,5.];P[:,1]=[1.,1.,4.,2.,1.]
    P[:,2]=[5.,0.,2.,0.,6.];P[:,3]=[0.,5.,1.,6.,0.]
    runs=[]
    for i,(lo,hi) in enumerate([(0,2),(2,3),(3,5)]):
        runs.append(dict(run_index=i,lo=lo,hi=hi,state=int(states[lo]),start=float(times[lo]),
                         end=float(end[hi-1]),event_count=hi-lo,
                         projection_mean=np.average(P[lo:hi],axis=0,weights=end[lo:hi]-times[lo:hi]).tolist()))
    aba=dict(run_index=1,a_state=0,b_state=1,event_start=2,event_end_exclusive=3,start=1.,end=2.)
    return dict(duration=4.,events=[{}]*5,runs=runs,abas=[aba]),dict(times=times,a=states,E=E,P=P)


def test_fixed_order_means_then_max_and_whole_geometry():
    observed,a=native_fixture();r=m.observe_record(observed,a);x=r['features'][0]
    np.testing.assert_allclose(x[:6],[np.log(.75),np.log(2),0.,0.,np.log(2),np.log(2)])
    np.testing.assert_allclose(r['run_P'][0,:4],[8/3,1,5/3,10/3])
    expected=[]
    for source in ['run_E','run_P']:
        for v in r[source]:expected += [v[1]-v[0],max(v[2:])-max(v[:2])]
    np.testing.assert_allclose(x[6:],expected)
    assert x[13]==pytest.approx(2/3)  # max after averaging, not average of maxima.
    assert r['P_replay_exact'] and r['P_replay_max_abs_delta']==0


def test_chord_permutation_leaves_relative_representation_unchanged():
    observed,a=native_fixture();baseline=m.observe_record(observed,a)['features']
    permutation=np.random.default_rng(18).permutation(24);inverse=np.argsort(permutation)
    b={**a,'E':a['E'][:,permutation],'P':a['P'][:,permutation],'a':inverse[a['a']]}
    other=copy.deepcopy(observed)
    for r in other['runs']:
        r['state']=int(inverse[r['state']]);r['projection_mean']=np.asarray(r['projection_mean'])[permutation].tolist()
    for r in other['abas']:r['a_state']=int(inverse[r['a_state']]);r['b_state']=int(inverse[r['b_state']])
    np.testing.assert_allclose(m.observe_record(other,b)['features'],baseline,atol=0,rtol=0)


@pytest.mark.parametrize('mutation', ['run_start','run_end','case_start','case_end','P','zero_clock','not_all_ABA'])
def test_native_geometry_and_bound_P_fail_closed(mutation):
    observed,a=native_fixture()
    if mutation.startswith('run_'):observed['runs'][1][mutation[4:]]+=1e-12
    elif mutation.startswith('case_'):observed['abas'][0][mutation[5:]]+=1e-12
    elif mutation=='P':observed['runs'][0]['projection_mean'][0]+=2e-12
    elif mutation=='zero_clock':a['times'][1]=a['times'][0]
    else:observed['abas']=[]
    with pytest.raises(ValueError):m.observe_record(observed,a)


def test_empty_event_inventory_remains_valid():
    observed=dict(duration=2.,events=[],runs=[],abas=[])
    a=dict(times=np.array([]),a=np.array([],int),E=np.empty((0,24)),P=np.empty((0,24)))
    r=m.observe_record(observed,a)
    assert r['features'].shape==(0,18) and r['run_E'].shape==(0,24)


def test_observe_and_score_have_no_target_arguments_or_decision_output():
    assert tuple(inspect.signature(m.observe_record).parameters)==('observed','arrays')
    assert tuple(inspect.signature(m.score).parameters)==('x','white','fitted')
    x=np.zeros((3,2));stats=m.head.group_statistics(x,np.ones(3),np.array(['a']*3))
    white=m.head.prepare_whitener(stats,['a'])
    fitted={'theta':np.array([[-1.,1.]]),'report':{'accepted':True}}
    scores=m.score(np.empty((0,2)),white,fitted)
    assert set(scores)=={'logits','log_probabilities'} and scores['logits'].shape==(0,2)


def test_fit_loads_no_heldout_target_and_heldout_change_does_not_affect_fit(tmp_path,monkeypatch):
    folds=[]
    for i,g in enumerate(['a','b','held','neutral','empty']):
        idx=[i*2,i*2+1] if g!='empty' else []
        folds.append(dict(index=i,group=g,case_indices=idx,fit_required=bool(idx)))
        y=np.array([[1.,0.],[0.,1.]]) if g!='neutral' else np.zeros((2,2))
        m.save_archive(tmp_path/'targets'/f'group_{i:03d}.npz',dict(case_indices=np.array(idx,int),targets=y if idx else np.empty((0,2))))
    manifest={'folds':folds};calls=[];original=m.archive
    def checked(path):
        calls.append(Path(path).name)
        assert Path(path).name!='group_002.npz'
        return original(path)
    monkeypatch.setattr(m,'archive',checked)
    idx,target,groups,loaded=m.load_training_targets(tmp_path,manifest,'held')
    assert loaded==['a','b','neutral'] and 'group_004.npz' not in calls
    x=np.arange(8*18,dtype=float).reshape(8,18)/10
    ids=np.array(['a','a','b','b','held','held','neutral','neutral'])
    stats=m.head.group_statistics(x,np.ones(8),ids)
    w,f=m.fit_one(x,stats,idx,target,groups,loaded,m.BLOCKS['ep'])
    assert f['report']['group_support_seconds']['neutral']==0
    assert w['training_group_seconds']['neutral']==2
    # An arbitrary held-out target file and held-out feature moments cannot enter this fit.
    (tmp_path/'targets/group_002.npz').write_bytes(b'not even an archive')
    idx2,t2,g2,loaded2=m.load_training_targets(tmp_path,manifest,'held')
    changed=copy.deepcopy(stats);changed['held']['mean'][:]=np.nan;changed['held']['cov'][:]=np.nan
    w2,f2=m.fit_one(x,changed,idx2,t2,g2,loaded2,m.BLOCKS['ep'])
    np.testing.assert_array_equal(f['theta'],f2['theta'])
    np.testing.assert_array_equal(m.score(x[4:6],w,f)['logits'],m.score(x[4:6],w2,f2)['logits'])


def test_functional_penalty_duplicate_coordinates_and_two_biases():
    x=np.array([[-2.],[-1.],[1.],[4.]])
    group=np.array(['a','a','b','b']);seconds=np.ones(4)
    whites=[];hs=[]
    for values in [x,np.column_stack([x,x])]:
        white=m.head.prepare_whitener(m.head.group_statistics(values,seconds,group),['a','b'])
        whites.append(white);hs.append(m.head.transform(values,white))
        assert white['rank']==1
    # Match the same standardized scalar function in either orthonormal basis.
    theta=np.array([[.3,-.3],[.7,-.7]])
    sign=float(np.dot(hs[0][:,1],hs[1][:,1])/np.dot(hs[0][:,1],hs[0][:,1]))
    other=theta.copy();other[1]*=sign
    np.testing.assert_allclose(hs[0]@theta,hs[1]@other,atol=1e-14)
    assert .5*np.sum(theta**2)==pytest.approx(.5*np.sum(other**2))
    assert .5*np.sum(theta**2)==pytest.approx(.25*np.sum((theta[:,1]-theta[:,0])**2))


def test_conditional_denominators_all_neutral_and_empty_groups():
    labels=np.array([1,0,0,-1,-1]);groups=np.array(['a','b','b','b','neutral'])
    logp=np.log(np.array([[.2,.8],[.9,.1],[.6,.4],[.7,.3],[.5,.5]]))
    result=m.aggregate(range(5),labels,logp,groups)
    assert result['defined_groups']==2 and result['decisive']==3
    assert result['conditional_group_mean_CE']==pytest.approx((-np.log(.8)+(-np.log(.9)-np.log(.6))/2)/2)
    assert result['conditional_case_mean_CE']==pytest.approx((-np.log(.8)-np.log(.9)-np.log(.6))/3)
    neutral=m.aggregate([4],labels,logp,groups)
    assert neutral['conditional_group_mean_CE'] is None and neutral['neutral_strong_score_distribution']['n']==1
    empty=m.aggregate([],labels,logp,groups)
    assert empty['cases']==0 and empty['conditional_group_mean_CE'] is None


def test_delete_one_positive_group_does_not_hide_single_group_dominance():
    cases=[];folds=[];records=[]
    for dataset in ['klangio','idmt']:
        for k in range(3):
            i=len(cases);g=f'{dataset}:{k}'
            cases.append(dict(fit_group=g,dataset=dataset,population=dataset))
            folds.append(dict(group=g,case_indices=[i]))
            records.append(dict(id=g,population=dataset,case_lo=i,case_hi=i+1))
    manifest=dict(cases=cases,folds=folds,records=records)
    losses=np.array([.1,1.,1.]*2);base=np.ones(6)*.9
    def lp(loss):return np.column_stack([np.log1p(-np.exp(-loss)),-loss])
    probs={k:lp(base) for k in ['g','e','p']};probs['ep']=lp(losses)
    result=m.summarize(manifest,np.ones(6,int),probs)
    assert result['primary_all_six'] and not result['positive_check_all_six']
    for row in result['comparisons']:
        assert row['fraction_strong_groups_positive']==pytest.approx(1/3)
        assert len(row['delete_one_strong_group'])==3
