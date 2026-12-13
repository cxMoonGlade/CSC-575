"""Synthetic cached-order geometry and exact-tie conditional discrimination."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
spec=importlib.util.spec_from_file_location('action_order_tests',HERE/'action_order.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture(single=False):
    states=np.array([0,1,0] if single else [0,0,1,0,0])
    times=np.array([0.,1.,2.] if single else [.25,.5,1.,2.,3.]);duration=3. if single else 4.
    E=np.eye(24)[states]*2.;P=np.zeros((len(states),24))
    P[:,0]=[2,1,2] if single else [4,2,1,3,5]
    P[:,1]=[1,3,1] if single else [1,1,4,2,1]
    a=dict(times=times,a=states,E=E,P=P);ends=np.r_[times[1:],duration]
    cuts=[0,1,2,3] if single else [0,2,3,5];runs=[]
    for i,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
        runs.append(dict(run_index=i,lo=lo,hi=hi,state=int(states[lo]),event_count=hi-lo,start=float(times[lo]),end=float(ends[hi-1]),
            projection_mean=np.average(P[lo:hi],axis=0,weights=ends[lo:hi]-times[lo:hi]).tolist()))
    abas=[dict(run_index=1,a_state=0,b_state=1,event_start=cuts[1],event_end_exclusive=cuts[2],start=float(times[cuts[1]]),end=float(ends[cuts[2]-1]))]
    o=dict(duration=duration,events=[{}]*len(times),runs=runs,abas=abas)
    record=dict(id='toy',dataset='idmt',population='toy',source_group='piece')
    return record,o,a,m.old.observe_record(o,a)


def test_complete_tuple_reversal_preserves_means_but_fixed_width_reversal_does_not():
    r,o,a,saved=fixture();result=m.observation(r,o,a,saved);case=result['cases'][0]
    assert case['native_endpoint_indices']==[1,2,2,3] and case['reversed_endpoint_indices']==[0,2,2,4]
    assert case['P_native']['entry']==4 and case['P_native']['exit']==4 and case['P_native']['T']==4
    assert case['P_reversed']['entry']==6 and case['P_reversed']['exit']==7 and case['P_reversed']['T']==6
    assert not case['tuple_order_unchanged'] and not case['P_T_unchanged']
    assert result['feature_max_abs_difference']<=1e-12
    weights=np.diff(np.r_[a['times'],o['duration']])[:2]
    wrong=np.average(a['P'][:2][::-1],axis=0,weights=weights)
    assert not np.allclose(wrong,saved['run_P'][0],atol=1e-12,rtol=0)


def test_single_cell_runs_are_kept_with_defined_zero_paired_difference():
    r,o,a,saved=fixture(True);case=m.observation(r,o,a,saved)['cases'][0]
    assert case['all_singleton'] and case['run_event_counts']==[1,1,1]
    assert case['tuple_order_unchanged'] and case['P_T_unchanged']
    assert case['P_native']==case['P_reversed']
    assert m.auc([case['P_native']['T']]*2,[0,1])==.5


@pytest.mark.parametrize('a_state,b_state',[(0,1),(1,0)])
def test_first_index_ties_still_force_both_E_contrasts_positive(a_state,b_state):
    r,o,a,_=fixture(True);states=np.array([a_state,b_state,a_state]);a['a']=states;a['E'][:]=0
    for i,state in enumerate(states):
        a['E'][i,state]=1.
        if state==0:a['E'][i,1]=1.  # A first-index top tie is valid only for class zero.
        o['runs'][i]['state']=int(state)
    o['abas'][0].update(a_state=a_state,b_state=b_state)
    saved=m.old.observe_record(o,a);row=m.observation(r,o,a,saved)['cases'][0]
    assert all(row['E_'+order][side]>0 for order in ('native','reversed') for side in ('entry','exit'))


def test_minimum_and_sign_band_are_distinct_from_exact_auc_ties():
    p=np.zeros((4,24));p[:,1]=[1.,.5,.5,2.]
    result=m.endpoint(p,0,1,[0,1,2,3]);assert result['entry']==-.5 and result['exit']==-1.5 and result['T']==-1.5
    p[:,1]=[0.,.5e-12,.5e-12,0.]
    result=m.endpoint(p,0,1,[0,1,2,3]);assert result['signs']==[0,0] and result['T']>0
    assert m.auc([result['T'],0.],[0,1])==1.


@pytest.mark.parametrize('scores,labels,expected',[([1.,2.,0.,2.],[0,0,1,1],.625),([],[],None),([1.,2.],[0,-1],None),([1.,1.],[0,1],.5)])
def test_auc_exact_ties_and_undefined_support(scores,labels,expected):
    assert m.auc(scores,labels)==expected


def summary_fixture():
    folds=[];rows=[]
    for dataset in ('klangio','idmt'):
        for j in range(3):
            group=f'{dataset}:g{j}';folds.append(dict(group=group))
            for target,T in [('preservation_failure',2.),('isolated_strong',1.)]:
                row=dict(fit_group=group,dataset=dataset,target_class=target,duration_loss=target=='preservation_failure',
                         identity_loss=False,labelled_identity_loss=False,timing_identity_loss=False,
                         tuple_order_unchanged=False,all_singleton=False,P_T_unchanged=False,E_T_unchanged=True)
                for source in ('E','P'):
                    for order in ('native','reversed'):
                        value=T if source=='P' and order=='native' else 3-T if source=='P' else 1.
                        row[source+'_'+order]=dict(T=value,signs=[1,1])
                rows.append(row)
        folds.append(dict(group=dataset+':empty'))
    return dict(folds=folds),rows


def test_all_group_omissions_and_null_groups_retained():
    manifest,rows=summary_fixture();result=m.summaries(manifest,rows)
    assert result['primary_passes'] and len(result['groups'])==8
    for p in result['primary']:
        assert p['groups']==3 and p['mixed_decisive_actions']==6 and p['native_AUC']==1 and p['native_minus_reversed']==1
        assert len(p['single_group_omissions'])==3 and p['all_omissions_pass']
    assert all(g['P_native_AUC'] is None for g in result['groups'] if g['group'].endswith('empty'))


def test_single_mixed_group_and_zero_order_effect_do_not_pass():
    manifest,rows=summary_fixture()
    for row in rows:
        if row['fit_group'].endswith('g0'):row['P_reversed']=dict(row['P_native']);row['P_T_unchanged']=True
        else:row['target_class']='remaining_neutral'
    result=m.summaries(manifest,rows)
    assert not result['primary_passes']
    for p in result['primary']:
        assert p['groups']==1 and p['native_minus_reversed']==0 and not p['all_omissions_pass']
        assert p['single_group_omissions'][0]['native_AUC'] is None


def test_saved_mean_mismatch_is_not_silently_adopted():
    r,o,a,saved=fixture();saved['run_E'][0,0]+=2e-12
    with pytest.raises(ValueError,match='Previously audited'):m.observation(r,o,a,saved)


def test_annotation_does_not_read_targets_before_complete_barrier(tmp_path,monkeypatch):
    r,o,a,saved=fixture();r.update(case_lo=0,case_hi=1,action_targets=str(tmp_path/'forbidden.json'))
    manifest=dict(records=[r],cases=m.old.case_metadata(r,o),groups={'idmt:piece':['toy']},folds=[dict(group='idmt:piece')])
    monkeypatch.setattr(m,'check',lambda p:(manifest,{}))
    reader=m.read;seen=[]
    def guarded(path):
        seen.append(Path(path).name)
        assert Path(path).name!='forbidden.json'
        return reader(path)
    monkeypatch.setattr(m,'read',guarded)
    with pytest.raises(FileNotFoundError):m.annotate(tmp_path)
    assert not (tmp_path/'annotations').exists() and seen==['observations_complete.json']


def test_completed_observation_inventory_refuses_extra_files(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'relative',lambda p:str(Path(p).resolve()))
    monkeypatch.setattr(m,'path_of',lambda p:Path(p))
    folder=tmp_path/'observations';folder.mkdir();m.save(tmp_path/'freeze.json',{})
    p=folder/'a.json';m.save(p,dict(id='a',cases=[]))
    manifest=dict(records=[dict(id='a',case_lo=0,case_hi=0)],cases=[])
    m.save(tmp_path/'observations_complete.json',dict(status='complete',freeze_sha256=m.digest(tmp_path/'freeze.json'),targets_read=False,cases=0,records=1,artifacts={str(p):m.digest(p)}))
    m.completed_observations(tmp_path,manifest)
    (folder/'extra.json').write_text('{}')
    with pytest.raises(ValueError,match='Exact observation inventory'):m.completed_observations(tmp_path,manifest)


def test_small_observe_then_annotate_workflow_preserves_all_support_fields(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'relative',lambda p:str(Path(p).resolve()))
    monkeypatch.setattr(m,'path_of',lambda p:Path(p))
    study=tmp_path/'study';study.mkdir();m.save(study/'freeze.json',{})
    records=[];cases=[];folds=[];groups={};targets=set()
    for dataset in ('klangio','idmt'):
        group=dataset+':pair';folds.append(dict(group=group));groups[group]=[]
        for i in range(2):
            r,o,a,saved=fixture(True);rid=dataset+str(i)
            r.update(id=rid,dataset=dataset,population=dataset,source_group='pair',fit_group=group,case_lo=len(cases),case_hi=len(cases)+1)
            for key,suffix in [('original_runs','.json'),('observation_npz','.npz'),('previous_observation','_saved.npz'),('action_targets','_targets.json')]:r[key]=str(tmp_path/(rid+suffix))
            m.save(Path(r['original_runs']),o);m.old.save_archive(r['observation_npz'],a)
            m.old.save_archive(r['previous_observation'],{k:saved[k] for k in ('features','run_E','run_P')})
            row=m.old.case_metadata(r,o)[0];cases.append(row)
            action={**row,'target_class':'isolated_strong' if i==0 else 'preservation_failure','duration_effect':'gain' if i==0 else 'loss',
                'correct_seconds_delta':.5 if i==0 else -.5,'middle_A_seconds':.2,'middle_B_seconds':.8,'middle_other_supported_seconds':0.,
                'middle_reference_support_seconds':1.,'middle_cell_seconds':1.,'zero_middle_reference_support':False,
                'labelled_trace':{'lost':[] if i==0 else [{'reference_time':1.}]},'timing_trace':{'lost':[]}}
            m.save(Path(r['action_targets']),dict(id=rid,actions=[action]));targets.add(Path(r['action_targets']))
            records.append(r);groups[group].append(rid)
    manifest=dict(records=records,cases=cases,groups=groups,folds=folds,expected_mixed_coverage=[[1,2],[1,2]])
    monkeypatch.setattr(m,'check',lambda p:(manifest,{}));original=m.read;reads=[]
    def guard(path):
        if Path(path) in targets:
            assert (study/'observations_complete.json').exists();reads.append(path)
        return original(path)
    monkeypatch.setattr(m,'read',guard)
    m.observe(study);assert not reads
    m.annotate(study);assert len(reads)==4
    rows=m.read(study/'annotations/cases.json');report=m.read(study/'annotations/summaries.json')
    assert len(rows)==4 and all(r['all_singleton'] for r in rows)
    assert all(r['middle_reference_support_seconds']==1. and r['middle_B_seconds']==.8 for r in rows)
    assert sum(r['duration_loss'] for r in rows)==2 and sum(r['identity_loss'] for r in rows)==2
    assert not report['primary_passes'] and all(p['native_minus_reversed']==0. for p in report['primary'])
