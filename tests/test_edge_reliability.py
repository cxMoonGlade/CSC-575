"""Synthetic same-edge targets, inherited ties and hierarchical paired discrimination."""
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08/edge_reliability.py'
spec=importlib.util.spec_from_file_location('edge_reliability_test',SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture(ident='toy'):
    rec=dict(id=ident,dataset='idmt',population='toy',source_group='piece',fit_group='idmt:piece',duration=3.,event_count=3)
    times=np.array([0.,1.,2.]);path=np.array([0,1,1]);E=np.eye(24)[path];P=np.eye(24)[[0,1,2]]
    arrays=dict(times=times,path=path,neural=E,projection=P,top_masks=np.zeros((4,2,24,24),bool))
    pairs=dict(id=ident,score_order=['N','S','R','Q'],reference_contents_read=False,edges=[])
    target=dict(id=ident,edges=[],zero_reference_support=False)
    for i in range(2):
        scores={};targets=[0,2] if i==0 else [1,2]
        for j,(name,values) in enumerate([('N',E),('S',P)]):
            matrix=values[i,:,None]+values[i+1,None,:];top=matrix>=matrix.max()-1e-12;arrays['top_masks'][j,i]=top
            diagonal=np.eye(24,dtype=bool);change=float(matrix[~diagonal].max());stay=float(matrix[diagonal].max())
            scores[name]=dict(top_size=int(top.sum()),top_change_count=int(top[~diagonal].sum()),top_stay_count=int(top[diagonal].sum()),change_minus_stay=change-stay)
        row=dict(edge_index=i,time=float(times[i+1]),joint_pair=path[i:i+2].tolist(),original_edge_type='run_boundary' if i==0 else 'internal',scores=scores)
        pairs['edges'].append(row)
        annotated=copy.deepcopy(row);annotated.update(reference_category='matched_reference_change',target_pair=targets,reference_id=[float(i+1),str(targets[0]),str(targets[1])],original_labelled_identity_matched=False,original_timing_identity_matched=True)
        for j,name in enumerate(('N','S')):annotated['scores'][name]['unique_correct']=bool(arrays['top_masks'][j,i].sum()==1 and arrays['top_masks'][j,i,targets[0],targets[1]])
        target['edges'].append(annotated)
    coverage=[dict(retained_fraction=1.,retained_weight_seconds=1.,total_weight_seconds=1.,zero_frame_weight_fraction=0.,nominal_crossing_weight_fraction=.2)]*3
    acoustic=dict(grid_id=ident,measured_audio_id=ident,own_grid=True,duration=3.,times=times.tolist(),path=path.tolist(),edge_times=times[1:].tolist(),signals={},coverage={})
    for view in ('full','internal'):
        acoustic['signals']['projected_'+view]=dict(distance=[.1,.7],rank=[.25,.75],reason=[None,None]);acoustic['coverage']['projected_'+view]=coverage
    n11=dict(id=ident,reference_attachment=dict(reference_changes=[dict(reference_id=[1.,'0','2'])],unmatched_reference_changes=[[2.7,'3','4']]))
    return rec,acoustic,pairs,arrays,target,n11

def test_same_edge_targets_and_matched_wrong_labels_are_negative():
    rec,a,p,x,t,n11=fixture();observed=m.observe_record(rec,a,p,x);attached=m.attach_record(rec,observed,t,n11)
    first,second=attached['edges']
    assert first['in_A'] and first['primary_usable'] and first['N_correct'] is False
    assert first['reference_category']=='matched_reference_change' and first['original_timing_identity_matched'] is True
    assert second['in_B'] and second['S_correct'] is True and second['fourway']=='S_only'
    assert attached['reference_attachment']==n11['reference_attachment']

def test_stable_false_and_unknown_are_not_both_negative():
    rec,a,p,x,t,n11=fixture();observed=m.observe_record(rec,a,p,x)
    t['edges'][0]['target_pair']=[0,0];t['edges'][0]['reference_category']='stable_interior'
    t['edges'][1]['target_pair']=None;t['edges'][1]['reference_category']='outside_reference'
    for name in ('N','S'):t['edges'][1]['scores'][name]['unique_correct']=None
    rows=m.attach_record(rec,observed,t,n11)['edges']
    assert rows[0]['N_correct'] is False and rows[0]['primary_usable']
    assert rows[1]['N_correct'] is None and rows[1]['fourway']=='target_unknown' and not rows[1]['primary_usable']

def test_candidate_uses_inherited_tolerant_top_set_not_first_argmax():
    rec,a,p,x,_,_=fixture();x['neural'][0,2]=1.-5e-13
    x['top_masks'][0,0,2,1]=True;p['edges'][0]['scores']['N'].update(top_size=2,top_change_count=2)
    row=m.observe_record(rec,a,p,x)['edges'][0]
    assert row['original_edge_type']=='run_boundary' and row['N_pair'] is None and not row['in_A']

@pytest.mark.parametrize('mutation',['time','owner','top'])
def test_mismatched_cached_geometry_and_sets_rejected(mutation):
    rec,a,p,x,_,_=fixture()
    if mutation=='time':p['edges'][0]['time']+=1e-12
    elif mutation=='owner':a['measured_audio_id']='other'
    else:x['top_masks'][0,0,3,4]=True
    with pytest.raises(ValueError):m.observe_record(rec,a,p,x)

@pytest.mark.parametrize('scores,labels,answer',[([],[],None),([1,2],[True,True],None),([1,1],[True,False],.5),([1,1+1e-13],[False,True],1.),([1,2,0,2],[True,True,False,False],.625)])
def test_exact_auc_ties_and_nulls(scores,labels,answer):assert m.auc(scores,labels)==answer

def summary_fixture():
    records=[];rows=[]
    for dataset in ('klangio','idmt'):
        for group in ('a','b','empty'):
            for channel in ('one','two') if group=='a' else ('one',):
                ident=dataset+'_'+group+'_'+channel;records.append(dict(id=ident,dataset=dataset,fit_group=dataset+':'+group))
                if group=='empty':continue
                # Unequal event counts must not weight records or groups.
                repeats=5 if channel=='one' and group=='a' else 1
                for label in [True,False]*repeats:
                    p=float(label) if channel=='one' else float(not label)
                    rows.append(dict(id=ident,dataset=dataset,fit_group=dataset+':'+group,in_A=True,in_B=False,primary_usable=True,target_pair=[0,1],N_correct=label,S_correct=False,N_change_minus_stay=0.,P_full=dict(rank=p,reason=None,left_coverage=dict(retained_fraction=1.),right_coverage=dict(retained_fraction=1.)),P_internal=dict(rank=None,reason='empty_internal_support',left_coverage=dict(retained_fraction=0.),right_coverage=dict(retained_fraction=0.)),original_edge_type='run_boundary',reference_category='matched_reference_change',fourway='N_only' if label else 'neither'))
    return dict(records=records,groups=sorted({r['fit_group'] for r in records})),rows

def test_equal_record_then_group_hierarchy_not_event_pooling():
    manifest,rows=summary_fixture();report=m.summarize(manifest,rows)
    assert all(r['P_AUC']==.75 and r['P_minus_N']==.25 for r in report['primary'])
    assert all(g['P_AUC']==.5 for g in report['group_auc'] if g['group'].endswith(':a'))
    assert all(g['P_AUC'] is None for g in report['group_auc'] if g['group'].endswith(':empty'))
    assert not report['primary_passes']  # Omitting b leaves a at exactly chance.
    for p in report['primary']:assert len(p['single_group_omissions'])==2 and not p['all_omissions_pass']

def test_shared_paired_mask_and_secondary_do_not_rescue_primary():
    manifest,rows=summary_fixture()
    for row in rows:
        if row['N_correct']:
            row['P_full']['rank']=None;row['P_full']['reason']='zero_mean';row['primary_usable']=False
        row['in_B']=True;row['S_correct']=True
    report=m.summarize(manifest,rows)
    assert not report['primary_passes'] and all(r['P_AUC'] is None and r['N_AUC'] is None for r in report['record_auc'])
    assert all(r['valid_groups']==0 for r in report['primary'])
    assert sum(r['edges'] for r in report['secondary_B'] if r['correct'] is True)==len(rows)

def test_at_least_two_valid_groups_required_even_when_single_group_passes():
    manifest,rows=summary_fixture();rows=[r for r in rows if r['fit_group'].endswith(':b')]
    report=m.summarize(manifest,rows)
    assert all(r['passes'] and r['valid_groups']==1 and not r['all_omissions_pass'] for r in report['primary'])
    assert not report['primary_passes']

def test_no_target_read_without_complete_observation_marker(tmp_path,monkeypatch):
    rec,*_=fixture();rec.update(n12_annotation='FORBIDDEN',n11_annotation='FORBIDDEN')
    manifest=dict(records=[rec],groups=['idmt:piece'],counts=dict(records=1,events=3,edges=2,groups=1,zero_reference_records=0))
    monkeypatch.setattr(m,'check',lambda study:(manifest,{}));reader=m.read;seen=[]
    def guarded(path):
        seen.append(str(path));assert 'FORBIDDEN' not in str(path);return reader(path)
    monkeypatch.setattr(m,'read',guarded)
    with pytest.raises(FileNotFoundError):m.annotate(tmp_path)
    assert not (tmp_path/'annotations').exists()

def test_toy_observe_attach_and_inventory_tampering(tmp_path,monkeypatch):
    rec,a,p,x,t,n11=fixture();study=tmp_path/'study';study.mkdir();m.save(study/'freeze.json',{})
    for key,obj in [('n11_acoustic',a),('n12_observation',p),('n12_annotation',t),('n11_annotation',n11)]:
        f=tmp_path/(key+'.json');m.save(f,obj);rec[key]=str(f)
    f=tmp_path/'arrays.npz';np.savez(f,**x);rec['n12_archive']=str(f)
    manifest=dict(records=[rec],groups=['idmt:piece'],counts=dict(records=1,events=3,edges=2,groups=1,zero_reference_records=0))
    monkeypatch.setattr(m,'check',lambda s:(manifest,{}))
    assert m.observe(study)['edges']==2
    marker=m.completed_observations(study,manifest);assert marker['targets_read'] is False
    assert m.annotate(study)['edges']==2
    saved=m.read(study/'annotations/records/toy.json');assert len(saved['edges'])==2 and saved['reference_attachment']==n11['reference_attachment']
    m.save(study/'observations/extra.json',{})
    with pytest.raises(ValueError,match='inventory'):m.completed_observations(study,manifest)
