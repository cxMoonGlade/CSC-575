import copy
import json
from pathlib import Path
import sys
import numpy as np
import pytest
HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
sys.path.insert(0,str(HERE))
import edge_destination as e


def record(n,duration=.2):return dict(id='toy',dataset='klangio',source_group='toy',fit_group='klangio:toy',fold=0,duration=duration,event_count=n,prefix_support_seconds=0.,full_support_seconds=duration)


def intervals(times,path,duration):
    starts=[0.] if len(times) and times[0]>0 else [];ends=[float(times[0])] if starts else [];labels=['N'] if starts else []
    if not len(times):return [[0.,duration,'N']]
    for a,b,c in zip(times,np.r_[times[1:],duration],path):
        label=e.LABELS[int(c)]
        if labels and labels[-1]==label:ends[-1]=float(b)
        else:starts.append(float(a));ends.append(float(b));labels.append(label)
    return [list(row) for row in zip(starts,ends,labels)]


def trace(old,new,kind):
    key=lambda p:(p['reference_time'],p['before'],p['after']) if kind=='labelled' else (p['reference_time'],)
    before={key(p):p for p in old};after={key(p):p for p in new};shared=before.keys()&after.keys()
    return dict(original_count=len(old),retained_count=len(shared),lost=[before[k] for k in sorted(before.keys()-after.keys())],new=[after[k] for k in sorted(after.keys()-before.keys())],
                reassigned=[dict(original=before[k],edited=after[k]) for k in sorted(shared) if before[k]['prediction_time']!=after[k]['prediction_time']],
                previous_matches=[{**before[k],'reference_still_matched':k in after,'new_prediction_time':after[k]['prediction_time'] if k in after else None} for k in sorted(before)])


def pair(ref,pred,a=None,b=None):return dict(reference_time=ref,prediction_time=pred,before=a,after=b)


def fixture(times=None,old=None,paths=None,seconds=None,stable=None,lab=None,timing=None,duration=.2):
    times=np.array([.1,.12,.14,.16] if times is None else times,float)
    old=np.array([0,1,0,1] if old is None else old,int)
    paths={e.METHODS[0]:np.array([0,1,1,1]),e.METHODS[1]:old.copy()} if paths is None else {m:np.array(p,int) for m,p in paths.items()}
    r=record(len(times),duration);obs=e.observe_record(r,times,old,paths)
    if seconds is None:
        seconds=np.zeros((len(times),24));seconds[np.arange(len(times)),old]=np.diff(np.r_[times,duration])
    seconds=np.asarray(seconds,float);support=seconds.sum(axis=1);cuts=np.diff(np.r_[False,support>0,False].astype(int))
    target=dict(target_seconds=seconds,q=np.divide(seconds,support[:,None],out=np.zeros_like(seconds),where=support[:,None]>0),blocks=np.column_stack((np.flatnonzero(cuts==1),np.flatnonzero(cuts==-1))))
    lab=lab or {m:[] for m in (e.ORIGINAL,*e.METHODS)};timing=timing or {m:[] for m in lab};stable=stable or {m:[] for m in lab}
    metric={m:dict(change_pairs=lab[m],boundary_pairs=timing[m],stable_switch_times=stable[m],change_reference_count=6,boundary_reference_count=6) for m in lab}
    full=[]
    for m,p in {e.ORIGINAL:old,**paths}.items():
        delta=float(sum(seconds[i,int(c)]-seconds[i,old[i]] for i,c in enumerate(p)))
        full.append(dict(id=r['id'],group=r['fit_group'],dataset=r['dataset'],method=m,intervals=intervals(times,p,duration),metrics=metric[m],original=metric[e.ORIGINAL],
                         correct_seconds_delta=delta,stable_switches_delta=len(stable[m])-len(stable[e.ORIGINAL]),
                         labelled_trace=trace(lab[e.ORIGINAL],lab[m],'labelled'),timing_trace=trace(timing[e.ORIGINAL],timing[m],'timing')))
    return r,obs,target,full,times,old,paths


def test_five_native_states_are_identity_aware():
    cases=[([0,0],[1,1],'stay_stay'),([0,0],[0,1],'stay_change'),([0,1],[1,1],'change_stay'),([0,1],[0,1],'change_change_same_pair'),([0,1],[2,1],'change_change_changed_pair')]
    for old,new,state in cases:assert e.edge_state(old,new)==state


def test_original_id_destination_is_independent_of_physical_edge_fate():
    A,B=e.LABELS[:2]
    old=[pair(.11,.12,A,B),pair(.12,.16,A,B),pair(.13,.14,B,A)]
    # Removing the second A->B edge leaves its reference ID assigned to the first.
    # The first triple survives, but its original reference ID is lost.
    new=[pair(.12,.12,A,B)]
    labs={e.ORIGINAL:old,e.METHODS[0]:new,e.METHODS[1]:old}
    values=fixture(lab=labs);result=e.annotate_record(*values[:4])
    rows={tuple(r['reference_id']):r for r in result['identity_destinations'][e.METHODS[0]]['labelled']['old_matched']}
    assert rows[(.11,A,B)]['observable_edge_status']=='change_change_same_pair'
    assert rows[(.11,A,B)]['destination_status']=='lost'
    assert rows[(.11,A,B)]['original_time_new_reference_id']==[.12,A,B]
    assert rows[(.12,A,B)]['observable_edge_status']=='change_stay'
    assert rows[(.12,A,B)]['destination_status']=='retained_different_time'
    assert rows[(.12,A,B)]['new_edge_key']==dict(kind='native',edge_index=0)
    assert all(r['destination_status']=='retained_same_time' for r in result['identity_destinations'][e.METHODS[1]]['labelled']['old_matched'])


def test_prefix_timing_assignment_and_stable_switch_are_not_dropped():
    timing={m:[pair(.099,.1)] for m in (e.ORIGINAL,*e.METHODS)}
    f=fixture(timing=timing);out=e.annotate_record(*f[:4])
    row=out['identity_destinations'][e.METHODS[0]]['timing']['old_matched'][0]
    assert row['original_edge_key']==dict(kind='prefix',edge_index=None)
    assert row['destination_status']=='retained_same_time'
    assert out['prefix']['left_positive_block'] is None and out['prefix']['right_positive_block']==0
    assert out['prefix']['correct_seconds_delta']=={m:0. for m in e.METHODS}
    # Stable support is separately represented; it is not equated with timing support.
    f=fixture(stable={m:[.1] for m in (e.ORIGINAL,*e.METHODS)});out=e.annotate_record(*f[:4])
    assert out['prefix']['original_stable_switch'] and out['stable_switches_delta'][e.METHODS[0]]==0


def test_prefix_pair_replacement_does_not_remove_timing_identity():
    timing={m:[pair(.199,.2)] for m in (e.ORIGINAL,*e.METHODS)}
    f=fixture(times=[.2,.4],old=[0,0],paths={m:[1,1] for m in e.METHODS},timing=timing,duration=.6)
    out=e.annotate_record(*f[:4]);row=out['identity_destinations'][e.METHODS[0]]['timing']['old_matched'][0]
    assert row['observable_edge_status']=='change_change_changed_pair'
    assert row['destination_status']=='retained_same_time'
    assert out['prefix']['original_assignments']['labelled'] is None


def test_constant_relabel_duration_loss_exists_without_native_edge_removal():
    times=[.2,.4];old=[0,0];paths={m:[1,1] for m in e.METHODS};seconds=np.zeros((2,24));seconds[:,0]=.2
    f=fixture(times,old,paths,seconds,duration=.6);out=e.annotate_record(*f[:4])
    assert out['native_edges'][0]['outputs'][e.METHODS[0]]['status']=='stay_stay'
    assert out['correct_seconds_delta'][e.METHODS[0]]==pytest.approx(-.4)
    assert len(out['cells'])==2 and sum(c['correct_seconds_delta'][e.METHODS[0]] for c in out['cells'])==pytest.approx(-.4)
    assert out['prefix']['outputs'][e.METHODS[0]]['status']=='change_change_changed_pair'


def test_positive_partial_zero_and_full_support_are_distinct():
    t=np.zeros((4,24));t[0,0]=.005;t[1,1]=.02;t[3,1]=.04
    f=fixture(seconds=t);out=e.annotate_record(*f[:4])
    assert [c['positive_support'] for c in out['cells']]==[True,True,False,True]
    assert [c['full_support'] for c in out['cells']]==[False,True,False,True]
    assert [c['positive_block_index'] for c in out['cells']]==[0,0,None,1]
    assert not out['all_cells_positive_support'] and not out['all_cells_full_support'] and out['block_count']==2
    assert out['native_edges'][0]['same_positive_block'] and not out['native_edges'][1]['same_positive_block']


def test_zero_support_and_empty_events_are_kept():
    f=fixture(seconds=np.zeros((4,24)));out=e.annotate_record(*f[:4])
    assert out['zero_event_support'] and out['block_count']==0 and len(out['cells'])==4
    assert out['correct_seconds_delta']=={m:0. for m in e.METHODS}
    f=fixture([],[],{m:[] for m in e.METHODS},np.empty((0,24)),duration=1.);out=e.annotate_record(*f[:4])
    assert out['cells']==out['native_edges']==[] and not out['prefix']['has_transition']
    assert out['prefix']['prefix_seconds']==1. and not out['all_positive_one_block']


def test_zero_start_has_no_prefix_and_single_cell_has_no_native_edge():
    row=e.observe_record(record(1,1.),np.array([0.]),np.array([0]),{m:np.array([1]) for m in e.METHODS})
    assert not row['prefix']['has_transition'] and row['native_edges']==[] and len(row['cells'])==1


def test_new_only_reference_identity_is_saved_with_its_new_native_edge():
    A,B=e.LABELS[:2];paths={m:[0,1,0,1] for m in e.METHODS}
    lab={e.ORIGINAL:[],**{m:[pair(.12,.12,A,B)] for m in e.METHODS}}
    f=fixture(old=[0,0,0,0],paths=paths,lab=lab);out=e.annotate_record(*f[:4])
    row=out['identity_destinations'][e.METHODS[0]]['labelled']
    assert row['old_matched']==[] and row['new_only_matches'][0]['edge_key']==dict(kind='native',edge_index=0)
    assert row['unmatched_in_both_count']==5
    assert out['native_edges'][0]['outputs'][e.METHODS[0]]['status']=='stay_change'


def test_stable_insertion_and_suppression_reconcile_without_pair_contribution():
    stable={e.ORIGINAL:[.14],e.METHODS[0]:[],e.METHODS[1]:[.14]}
    f=fixture(stable=stable);out=e.annotate_record(*f[:4]);assert out['stable_switches_delta'][e.METHODS[0]]==-1
    assert out['native_edges'][1]['original_stable_switch'] and out['native_edges'][1]['original_unmatched']['timing']


@pytest.mark.parametrize('field',['prediction_time','interval','delta','trace','block'])
def test_exact_clock_and_ledger_tampering_is_rejected(field):
    timing={m:[pair(.11,.12)] for m in (e.ORIGINAL,*e.METHODS)};f=list(fixture(timing=timing))
    if field=='prediction_time':f[3][1]['metrics']['boundary_pairs'][0]['prediction_time']+=1e-12
    elif field=='interval':f[3][1]['intervals'][1][1]+=1e-12
    elif field=='delta':f[3][1]['correct_seconds_delta']+=1e-5
    elif field=='trace':f[3][1]['timing_trace']['retained_count']=0
    else:f[2]['blocks']=np.array([[0,2],[2,4]])
    with pytest.raises(ValueError):e.annotate_record(*f[:4])


def test_constant_zero_start_interval_label_tamper_is_not_hidden_by_zero_targets():
    f=list(fixture(times=[0.,.1],old=[0,0],paths={m:[0,0] for m in e.METHODS},seconds=np.zeros((2,24))))
    assert e.annotate_record(*f[:4])['correct_seconds_delta'][e.METHODS[0]]==0.
    f[3][1]['intervals'][0][2]=e.LABELS[1]
    with pytest.raises(ValueError,match='Initial label'):e.annotate_record(*f[:4])


def pipeline(tmp_path,monkeypatch):
    f=fixture();r,obs,target,full,times,old,paths=f;source=Path(e.__file__)
    monkeypatch.setattr(e,'HERE',tmp_path);monkeypatch.setattr(e,'source_paths',lambda:[source])
    files={k:tmp_path/(k+'.npz') for k in ('observation','target',*e.METHODS)};files['full_output']=tmp_path/'full.json'
    np.savez(files['observation'],times=times,original=old);np.savez(files['target'],**target)
    for m in e.METHODS:np.savez(files[m],times=times,path=paths[m])
    e.save(files['full_output'],full);r={**r,'paths':{k:str(p) for k,p in files.items()}}
    manifest=dict(records=[r],groups=[dict(group=r['fit_group'],dataset=r['dataset'],fold=0)],methods=list(e.METHODS),counts=dict(records=1,groups=1,cells=4,native_edges=3))
    def build(inputs):
        for p in files.values():inputs.track(p)
        return manifest
    monkeypatch.setattr(e,'build_manifest',build)
    e.save(tmp_path/'edge_destination_pre_execution_tests.json',dict(status='passed',sources_unchanged=True,sources={e.relative(source):e.digest(source)}))
    study=tmp_path/'study';e.prepare(study);return study,files


def test_synthetic_full_workflow_has_observation_before_target_contents(tmp_path,monkeypatch):
    study,files=pipeline(tmp_path,monkeypatch);original_read=e.read;original_npz=e.read_npz
    def read(path):
        assert Path(path)!=files['full_output'],'Outcome JSON read during observe'
        return original_read(path)
    def npz(path):
        assert Path(path)!=files['target'],'Target array read during observe'
        return original_npz(path)
    monkeypatch.setattr(e,'read',read);monkeypatch.setattr(e,'read_npz',npz);e.observe(study)
    monkeypatch.setattr(e,'read',original_read);monkeypatch.setattr(e,'read_npz',original_npz)
    e.annotate(study)
    assert e.read(study/'annotation_complete.json')['new_matching_called'] is False
    summary=e.read(study/'annotations/summary.json')
    assert len(summary['rows'])==4 and all(r['cells']==4 for r in summary['rows'])


def test_missing_or_extra_observation_refuses_attachment(tmp_path,monkeypatch):
    study,_=pipeline(tmp_path,monkeypatch)
    with pytest.raises(FileNotFoundError):e.annotate(study)
    assert not (study/'annotations').exists()
    e.observe(study);(study/'observations/stale.json').write_text('{}')
    with pytest.raises(ValueError):e.annotate(study)
    assert not (study/'annotations').exists()
