"""Synthetic score-set, rank, AUC and reference-assignment checks."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08/edge_reliability_audit.py'
spec=importlib.util.spec_from_file_location('edge_audit_tests',SOURCE)
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_unique_top_pair_uses_inherited_tolerance_not_exact_argmax():
    left=np.zeros(24);right=np.zeros(24);left[0]=1.;right[1]=1.
    r=a.reconstructed_pair_summary(left,right)
    assert r['pair']==[0,1] and r['unique_change'] and r['summary']['change_minus_stay']==1
    right[2]=1.-.5e-12
    r=a.reconstructed_pair_summary(left,right)
    assert r['pair'] is None and r['summary']['top_size']==2
    assert np.argmax(right)==1


def test_stay_is_a_candidate_and_not_role_A_or_B_change():
    left=np.eye(24)[4];right=left.copy();r=a.reconstructed_pair_summary(left,right)
    assert r['pair']==[4,4] and not r['unique_change'] and r['summary']['preference']=='strict_stay'


def test_file_ranks_use_all_finite_edges_and_exact_ties():
    assert a.reconstructed_ranks([.4,None,.1,.4,.8])==[.5,None,.125,.5,.875]
    assert a.reconstructed_ranks([None,None])==[None,None]
    ranked=a.reconstructed_ranks([0.,.5e-12]);assert ranked==[.25,.75]


def test_pair_count_auc_exact_ties_and_single_class_null():
    assert a.pair_count_auc([2.,1.,1.,0.],[1,1,0,0])==.875
    assert a.pair_count_auc([1.,1.],[1,0])==.5
    assert a.pair_count_auc([1.],[0]) is None
    assert a.pair_count_auc([],[]) is None


def test_hierarchy_equal_records_then_groups_not_pooled_edges():
    records=[dict(group='klangio:a',P_auc=1.,N_auc=.5),dict(group='klangio:a',P_auc=.5,N_auc=.5),
             dict(group='klangio:b',P_auc=.9,N_auc=.6),dict(group='klangio:empty',P_auc=None,N_auc=None)]
    groups,primary=a.hierarchical_means(records,['klangio:a','klangio:b','klangio:empty'])
    assert groups[0]['P_auc']==.75 and groups[0]['defined_records']==2
    assert groups[2]['P_auc'] is None
    assert primary[0]['P_auc']==pytest.approx(.825) and primary[0]['all_omissions_pass']
    assert primary[1]['P_auc'] is None and not primary[1]['all_omissions_pass']


def test_one_group_cannot_pass_and_source_control_advantage_required():
    _,p=a.hierarchical_means([dict(group='idmt:a',P_auc=.9,N_auc=.8)],['idmt:a'])
    assert p[1]['passes'] and not p[1]['all_omissions_pass']
    _,p=a.hierarchical_means([dict(group='idmt:a',P_auc=.9,N_auc=.95),dict(group='idmt:b',P_auc=.9,N_auc=.95)],['idmt:a','idmt:b'])
    assert not p[1]['passes']


def test_reference_assignment_not_old_path_match_or_fresh_rematching():
    attachment={'edge_categories':['matched_reference_change','stable_interior','outside_reference'],
       'edge_reference_times':[1.,None,None],
       'reference_changes':[{'matched_event_edge_index':0,'matched_event_time':1.04,'reference_id':[1.,'C:maj','F:maj'],
                            'original_labelled_identity_matched':False,'original_timing_identity_matched':True}],
       'normalized_reference':[[0.,1.,'C:maj'],[1.,3.,'F:maj']]}
    pair,change=a.inherited_target(0,1.04,attachment)
    assert pair==[a.io.LABELS.index('C:maj'),a.io.LABELS.index('F:maj')]
    assert not change['original_labelled_identity_matched'] and change['original_timing_identity_matched']
    assert a.inherited_target(1,2.,attachment)[0]==[pair[1],pair[1]]
    assert a.inherited_target(2,3.1,attachment)==(None,None)
    with pytest.raises(ValueError,match='ownership'):a.inherited_target(0,1.05,attachment)


def producer_fixture_module():
    path=SOURCE.parents[3]/'tests/test_edge_reliability.py'
    spec=importlib.util.spec_from_file_location('edge_producer_fixture',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_all_summary_fields_and_concentration_match_independent_pair_count():
    fixture=producer_fixture_module();manifest,rows=fixture.summary_fixture()
    actual=a.summary_from_rows(manifest,rows)
    assert actual==fixture.m.summarize(manifest,rows)
    assert len(actual['group_auc'])==6
    assert all(len(r['fourway_by_edge_category'])==8 for r in actual['group_auc'])
    assert not actual['primary_passes']
    assert actual['primary'][0]['P_AUC']==.75
    # A missing cue removes the identical edge from both AUCs, not all coverage.
    for r in rows:
        if r['N_correct']:
            r['P_full']['rank']=None;r['P_full']['reason']='missing';r['primary_usable']=False
    actual=a.summary_from_rows(manifest,rows)
    assert actual==fixture.m.summarize(manifest,rows)
    assert all(r['P_AUC'] is None and r['N_AUC'] is None for r in actual['record_auc'])
    assert sum(r['edges'] for r in actual['descriptive'])==len(rows)


def complete_join_fixture():
    import copy
    fixture=producer_fixture_module();rec,acoustic,pairs,arrays,target,n11=fixture.fixture()
    changes=[]
    for i in range(2):
        t=target['edges'][i];labels=[a.io.LABELS[j] for j in t['target_pair']]
        t['reference_id']=[float(i+1),*labels]
        changes.append(dict(matched_event_edge_index=i,matched_event_time=float(i+1),reference_id=t['reference_id'],original_labelled_identity_matched=False,original_timing_identity_matched=True))
        for name,key in [('N','neural'),('S','projection')]:
            computed=a.reconstructed_pair_summary(arrays[key][i],arrays[key][i+1]);matrix=computed['matrix']
            old={**computed['summary'],'joint_pair_ranking':a.ranking(matrix,pairs['edges'][i]['joint_pair'])}
            pairs['edges'][i]['scores'][name]=old
            t['scores'][name]={**old,**a.ranking(matrix,t['target_pair'])}
    n11['reference_attachment']=dict(edge_categories=['matched_reference_change']*2,edge_reference_times=[1.,2.],reference_changes=changes,normalized_reference=[],zero_reference_support=False,unmatched_reference_changes=[[2.7,'C:maj','D:maj']])
    observed=fixture.m.observe_record(rec,acoustic,pairs,arrays)
    annotated=fixture.m.attach_record(rec,observed,target,n11)
    return rec,acoustic,pairs,arrays,observed,target,n11,annotated


def test_full_join_preserves_wrong_matched_identity_and_unmatched_reference():
    args=complete_join_fixture();rows,check=a.verify_record(*args)
    assert len(rows)==2 and check['unmatched_reference_changes']==1
    assert rows[0]['primary_usable'] and not rows[0]['N_correct']
    assert rows[0]['original_timing_identity_matched']
    assert rows[1]['in_B'] and rows[1]['S_correct'] and rows[1]['fourway']=='S_only'


@pytest.mark.parametrize('mutation',['reference_time','reference_pair','old_identity_flag','rank','top'])
def test_same_record_but_wrong_reference_assignment_or_cached_rank_is_rejected(mutation):
    args=complete_join_fixture();rec,acoustic,pairs,arrays,observed,target,n11,annotated=args
    if mutation=='reference_time':n11['reference_attachment']['edge_reference_times'][0]+=.01
    elif mutation=='reference_pair':target['edges'][0]['target_pair']=[0,1]
    elif mutation=='old_identity_flag':target['edges'][0]['original_labelled_identity_matched']=True
    elif mutation=='rank':acoustic['signals']['projected_full']['rank'][0]=.5
    else:arrays['top_masks'][0,0,4,5]=True
    with pytest.raises(ValueError):a.verify_record(*args)


def test_bound_inputs_require_explicit_freeze_membership_and_digest(tmp_path):
    path=tmp_path/'old.json';path.write_text('{}')
    inputs=a.io.Inputs();freeze={'inputs':{}}
    with pytest.raises(ValueError,match='absent'):a.require_bound(inputs,freeze,path)
    freeze['inputs'][str(path)]='wrong'
    with pytest.raises(ValueError):a.require_bound(inputs,freeze,path,a.io.digest(path))
    freeze['inputs'][str(path)]=a.io.digest(path)
    assert a.require_bound(inputs,freeze,path)=={}


def test_stage_exact_inventory_and_bytes(tmp_path):
    folder=tmp_path/'observations';folder.mkdir();p=folder/'toy.json';p.write_text('{}')
    expected={str(p)};marker=dict(status='complete',freeze_sha256='f',counts={'n':1},artifacts={str(p):a.io.digest(p)},artifact_payload_bytes=2)
    a.verify_stage(a.io.Inputs(),tmp_path,marker,expected,'observations','f',{'n':1})
    marker['artifact_payload_bytes']=3
    with pytest.raises(ValueError,match='bytes'):a.verify_stage(a.io.Inputs(),tmp_path,marker,expected,'observations','f',{'n':1})
    marker['artifact_payload_bytes']=2;(folder/'extra').write_text('')
    with pytest.raises(ValueError,match='inventory'):a.verify_stage(a.io.Inputs(),tmp_path,marker,expected,'observations','f',{'n':1})
