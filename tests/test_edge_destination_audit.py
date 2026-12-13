"""Independent interval/identity accounting counterexamples; no real study reads."""
import copy
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'))
import edge_destination_audit as a
A,B,C=a.LABELS[:3]


def pair(ref,pred,before=None,after=None):return dict(reference_time=ref,prediction_time=pred,before=before,after=after)


def metric(labelled=(),timing=(),stable=()):
    return dict(change_pairs=list(labelled),boundary_pairs=list(timing),stable_switch_times=list(stable),change_reference_count=5,boundary_reference_count=5)


def full_trace(old,new,kind):
    result=a.io.trace(old,new,kind);key='change_pairs' if kind=='labelled' else 'boundary_pairs';after={a.io.identity(p,kind):p for p in new[key]}
    result['previous_matches']=[{**p,'reference_still_matched':a.io.identity(p,kind) in after,'new_prediction_time':after[a.io.identity(p,kind)]['prediction_time'] if a.io.identity(p,kind) in after else None} for p in sorted(old[key],key=lambda p:a.io.identity(p,kind))]
    return result


def fixture():
    record=dict(id='toy',dataset='klangio',source_group='g',fit_group='klangio:g',fold=0,duration=1.,event_count=3,prefix_support_seconds=.1,full_support_seconds=.6)
    times=np.array([.1,.3,.6]);intervals={a.OLD:[[0.,.1,'N'],[.1,.3,A],[.3,.6,B],[.6,1.,A]],a.METHODS[0]:[[0.,.1,'N'],[.1,1.,A]],a.METHODS[1]:[[0.,.1,'N'],[.1,.3,C],[.3,.6,B],[.6,1.,A]]}
    old=metric([pair(.31,.3,A,B),pair(.61,.6,B,A)],[pair(.11,.1),pair(.31,.3),pair(.61,.6)],[.3])
    metrics={a.OLD:old,a.METHODS[0]:metric([], [pair(.11,.1)],[]),a.METHODS[1]:metric([pair(.61,.6,B,A)],[pair(.11,.1),pair(.31,.3),pair(.61,.6)],[.3])}
    target=np.zeros((3,24));target[0,0]=.2;target[1,1]=.3
    q=np.zeros_like(target);q[0,0]=q[1,1]=1
    targets=dict(target_seconds=target,q=q,blocks=np.array([[0,2]]))
    full=[]
    for method in (a.OLD,*a.METHODS):
        full.append(dict(id='toy',dataset='klangio',group='klangio:g',method=method,intervals=intervals[method],metrics=metrics[method],original=old,
            correct_seconds_delta={a.OLD:0.,a.METHODS[0]:-.3,a.METHODS[1]:-.2}[method],stable_switches_delta=len(metrics[method]['stable_switch_times'])-len(old['stable_switch_times']),
            labelled_trace=full_trace(old,metrics[method],'labelled'),timing_trace=full_trace(old,metrics[method],'timing')))
    return record,times,full,targets


def test_right_continuous_interval_recovery_includes_constant_zero_start():
    labels,changes=a.interval_labels(np.array([0.,.4]),[[0.,1.,B]],1.)
    assert labels==[B,B] and changes=={}
    assert a.interval_labels(np.array([.1,.3]),[[0.,.1,'N'],[.1,.3,A],[.3,1.,B]],1.)[0]==[A,B]
    assert a.interval_labels([],[[0.,1.,'N']],1.)==([],{})


@pytest.mark.parametrize('times,intervals',[
    ([0.,.4],[[0.,.5,A],[.5,1.,B]]), # off-grid transition inside a cell
    ([0.,.4],[[0.,.4,A],[.4,1.,A]]), # unmerged
    ([.1,.4],[[0.,1.,A]]), # missing prefix
    ([0.,0.],[[0.,1.,A]]), # duplicate native time
])
def test_bad_canonical_interval_or_clock_rejected(times,intervals):
    with pytest.raises(ValueError):a.interval_labels(times,intervals,1.)


def test_complete_recount_keeps_prefix_timing_pair_replace_and_zero_cell():
    observed,result,labels=a.reconstruct(*fixture())
    assert observed['target_contents_read'] is False and len(result['cells'])==3 and len(result['native_edges'])==2
    assert [e['outputs'][a.METHODS[0]]['status'] for e in result['native_edges']]==['change_stay','change_stay']
    assert result['cells'][2]['positive_block_index'] is None and result['block_count']==1
    assert not result['all_cells_positive_support']
    prefix=result['identity_destinations'][a.METHODS[1]]['timing']['old_matched'][0]
    assert prefix['original_edge_key']['kind']=='prefix' and prefix['observable_edge_status']=='change_change_changed_pair'
    assert prefix['destination_status']=='retained_same_time'
    assert result['correct_seconds_delta'][a.METHODS[0]]==pytest.approx(-.3)
    assert result['prefix']['correct_seconds_delta']=={m:0. for m in a.METHODS}


def test_same_edge_can_lose_id_while_removed_edge_id_is_reassigned():
    times=np.array([0.,.2,.4,.6]);oldchanges={.2:[A,B],.4:[B,A],.6:[A,B]};newchanges={.2:[A,B]}
    old=metric([pair(.21,.2,A,B),pair(.61,.6,A,B)]);new=metric([pair(.61,.2,A,B)])
    result,_,_=a.identity_inventory(old,new,oldchanges,newchanges,times,['change_change_same_pair','change_stay','change_stay'],None,'labelled',full_trace(old,new,'labelled'))
    rows=result['old_matched'];assert rows[0]['destination_status']=='lost' and rows[0]['observable_edge_status']=='change_change_same_pair'
    assert rows[0]['original_time_new_reference_id']==[.61,A,B]
    assert rows[1]['destination_status']=='retained_different_time' and rows[1]['observable_edge_status']=='change_stay'
    assert result['unmatched_in_both_count']==3


def test_new_only_match_is_not_net_count_increase_or_old_id_survival():
    times=np.array([0.,.2]);changes={.2:[A,B]};old=metric([pair(.21,.2,A,B)]);new=metric([pair(.22,.2,A,B)])
    result,_,_=a.identity_inventory(old,new,changes,changes,times,['change_change_same_pair'],None,'labelled',full_trace(old,new,'labelled'))
    assert result['old_matched'][0]['destination_status']=='lost' and len(result['new_only_matches'])==1


def test_constant_region_relabel_is_a_cell_loss_even_without_edge_change():
    record,times,full,target=fixture();times=np.array([0.,.3,.6]);target['target_seconds'][:]=0;target['target_seconds'][:,0]=[.3,.3,.4];target['q'][:]=0;target['q'][:,0]=1;target['blocks']=np.array([[0,3]])
    old=metric();record['prefix_support_seconds']=0
    for row in full:
        label=A if row['method']==a.OLD else B;row.update(intervals=[[0.,1.,label]],metrics=old,original=old,correct_seconds_delta=0. if row['method']==a.OLD else -1.,stable_switches_delta=0,
            labelled_trace=full_trace(old,old,'labelled'),timing_trace=full_trace(old,old,'timing'))
    _,result,_=a.reconstruct(record,times,full,target)
    assert all(e['outputs'][a.METHODS[0]]['status']=='stay_stay' for e in result['native_edges'])
    assert result['correct_seconds_delta'][a.METHODS[0]]==-1. and result['all_cells_full_support']


def test_exact_id_join_not_covered_by_numeric_duration_tolerance():
    record,times,full,target=fixture();full[1]['timing_trace']['previous_matches'][0]['new_prediction_time']+=1e-12
    with pytest.raises(ValueError,match='trace'):a.reconstruct(record,times,full,target)


def test_group_counts_and_overlapping_controls_preserve_all_records():
    _,result,_=a.reconstruct(*fixture());rows=a.summarize([result],[dict(group='klangio:g')])
    assert len(rows)==4
    candidate=next(r for r in rows if r['level']=='dataset' and r['method']==a.METHODS[1])
    assert candidate['cells']==3 and candidate['native_edges']==2
    assert candidate['original_control_by_status']['stable_switch']['change_change_changed_pair']==1
    assert candidate['original_control_by_status']['timing_matched']['change_change_changed_pair']==1
    assert candidate['control_flags_overlap']


def test_delta_and_block_tamper_rejected():
    values=list(fixture());values[2][1]['correct_seconds_delta']+=1e-5
    with pytest.raises(ValueError,match='duration accounting'):a.reconstruct(*values)
    values=list(fixture());values[3]['blocks']=np.array([[0,1],[1,2]])
    with pytest.raises(ValueError,match='blocks'):a.reconstruct(*values)
