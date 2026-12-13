"""Small independent full-output identity and aggregation checks, no real data."""
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08/structured_sequence_output_audit.py'
spec=importlib.util.spec_from_file_location('structured_output_independent_tests',SOURCE)
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def toy_record(dataset='klangio',ident='toy',empty=False):
    record=dict(id=ident,dataset=dataset,fit_group=dataset+':'+ident,fold=0,duration=4.)
    times=np.array([.25,1.,3.]);original=np.array([0,1,0]);edited=np.array([0,0,0])
    labels=[a.io.LABELS[c] for c in [0,1]]
    reference=[] if empty else [(0.,1.,labels[0]),(1.,1.1,labels[1]),(1.1,4.,labels[0])]
    metric=a.evaluate_intervals(reference,a.path_intervals(times,original,4.),4.,tolerance=.1,stable_margin=.1)
    return record,times,dict(joint_model=original,E_sequence=original,E_P_sequence=edited),reference,metric


def test_prefix_and_brief_correct_middle_cannot_be_erased_despite_duration_gain():
    rows=a.score_record(*toy_record())
    assert rows[0]['intervals'][0]==(0.,.25,'N')
    edited=rows[2];assert edited['correct_seconds_delta']>0 and edited['stable_switches_delta']<0
    assert edited['labelled_trace']['lost'] and edited['timing_trace']['lost']
    report=a.summary_from_rows(rows)
    assert not report['joint_candidate_passes']
    candidate=next(r for r in report['rows'] if r['level']=='dataset' and r['method']=='E_P_sequence')
    assert not candidate['strong_output_criterion'] and candidate['files_losing_labelled_ids']==['toy']


@pytest.mark.parametrize('key',['change_pairs','boundary_pairs','stable_switch_times'])
def test_original_assignment_must_be_exact_even_inside_scalar_tolerance(key):
    *_,metric=toy_record();prior=copy.deepcopy(metric)
    if key=='stable_switch_times':prior[key][0]+=1e-12
    else:prior[key][0]['prediction_time']+=1e-12
    with pytest.raises(ValueError,match='Exact original assignment'):a.baseline(metric,prior)


def test_equal_match_counts_do_not_hide_lost_ids_and_reassignments():
    _,_,_,_,original=toy_record();after=copy.deepcopy(original)
    for key in ('change_pairs','boundary_pairs'):after[key][0]['reference_time']+=2.
    trace=a.identity_trace(original,after,'labelled')
    assert trace['original_count']==1 and trace['retained_count']==0
    assert len(trace['lost'])==len(trace['new'])==1
    assert not trace['previous_matches'][0]['reference_still_matched']
    after=copy.deepcopy(original);after['boundary_pairs'][0]['prediction_time']+=.02
    trace=a.identity_trace(original,after,'timing')
    assert not trace['lost'] and not trace['new'] and len(trace['reassigned'])==1
    assert trace['previous_matches'][0]['new_prediction_time']==after['boundary_pairs'][0]['prediction_time']


def test_zero_reference_group_stays_null():
    rows=a.score_record(*toy_record(empty=True));result=a.summary_from_rows(rows)
    assert all(r['duration_accuracy'] is None and r['zero_support_records']==1 and not r['strong_output_criterion'] for r in result['rows'])
    assert result['complete_goal_by_method']=={'E_sequence':False,'E_P_sequence':False}


def test_winning_control_does_not_rescue_failing_joint():
    rows=[]
    for dataset in ('klangio','idmt'):
        local=a.score_record(*toy_record(dataset,ident=dataset))
        # A declared synthetic control row with a switch reduction and no ID loss.
        control=local[1];control['metrics']=copy.deepcopy(control['original'])
        control['metrics']['stable_switches']-=1
        control.update(a.comparison(control['original'],control['metrics']))
        rows.extend(local)
    report=a.summary_from_rows(rows)
    assert report['complete_goal_by_method']['E_sequence'] is True
    assert report['complete_goal_by_method']['E_P_sequence'] is False
    assert not report['joint_candidate_passes'] and report['control_cannot_rescue_candidate']


def test_metric_stub_tampering_is_rejected():
    rows=a.score_record(*toy_record());saved=copy.deepcopy(rows)
    saved[2]['metrics']['correct_seconds']+=1e-4
    with pytest.raises(ValueError):a.compare(saved,rows,'saved full metrics')
    saved=copy.deepcopy(rows);saved[2]['labelled_trace']['lost']=[]
    with pytest.raises(ValueError):a.compare(saved,rows,'saved ID trace')


def test_declared_stage_hashes_do_not_allow_omitted_file(tmp_path):
    folder=tmp_path/'full_output';folder.mkdir();p=folder/'one.json';p.write_text('{}')
    marker=dict(status='complete',freeze_sha256='f',artifacts={str(p):a.io.digest(p)})
    a.io.save(tmp_path/'full_output_complete.json',marker)
    a.verify_marker(a.io.Inputs(),tmp_path,'full_output',{str(p)},folder,'f')
    extra=folder/'undeclared.json';extra.write_text('{}')
    with pytest.raises(ValueError,match='Exact'):a.verify_marker(a.io.Inputs(),tmp_path,'full_output',{str(p)},folder,'f')


def conditional_binding_fixture(tmp_path,monkeypatch):
    import importlib.metadata
    study=tmp_path/'structured_sequence';study.mkdir();folder=tmp_path/'structured_sequence_audit';folder.mkdir()
    monkeypatch.setattr(a,'BASE',tmp_path)
    def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);a.io.save(path,value)
    put(study/'freeze.json',{});put(study/'manifest.json',{})
    freeze_sha=a.io.digest(study/'freeze.json');ledger={}
    for name in ('observation','target','prediction','evaluation'):
        p=study/(name+'_complete.json');put(p,dict(artifacts={}));ledger[str(p)]=a.io.digest(p)
    old=tmp_path/'grouped_identity/freeze.json';version=importlib.metadata.version('mir_eval');put(old,dict(versions=dict(mir_eval=version)))
    env=tmp_path/'structured_sequence_environment_binding.json';put(env,dict(status='passed',study_freeze_sha256=freeze_sha,audited_source_freeze_sha256=a.io.digest(old),versions=dict(mir_eval=version)))
    ledger[str(env)]=a.io.digest(env);put(folder/'input_hashes.json',ledger)
    run=dict(status='passed',primary_passes=True,study_freeze_sha256=freeze_sha,manifest_sha256=a.io.digest(study/'manifest.json'),
        prediction_complete_sha256=a.io.digest(study/'prediction_complete.json'),evaluation_complete_sha256=a.io.digest(study/'evaluation_complete.json'),
        counts=dict(records=418,groups=145,fits=10,paths=836),optimization_called=False,full_output_effect_metrics_computed=False,
        sources={},test_record={},artifacts={str(folder/'input_hashes.json'):a.io.digest(folder/'input_hashes.json')})
    put(folder/'run.json',run)
    process=tmp_path/'structured_sequence_audit_process_binding.json'
    put(process,dict(status='passed',artifacts={str(p):a.io.digest(p) for p in (folder/'run.json',folder/'input_hashes.json')}))
    pre=tmp_path/'structured_sequence_full_output_prerequisites.json'
    put(pre,dict(status='passed',recorded_utc='2026-12-08T12:00:00+00:00',primary_passes=True,full_output_started=False,
        artifacts={str(p):a.io.digest(p) for p in (folder/'run.json',process,study/'freeze.json',study/'prediction_complete.json',study/'evaluation_complete.json',env)}))
    return study,folder,process,pre


def test_conditional_audit_is_bound_to_same_generation_before_output(tmp_path,monkeypatch):
    study,folder,process,pre=conditional_binding_fixture(tmp_path,monkeypatch)
    assert a.bind_conditional_audit(a.io.Inputs(),study,a.io.digest(study/'freeze.json'))==a.io.digest(folder/'run.json')
    with pytest.raises(ValueError,match='generation'):a.bind_conditional_audit(a.io.Inputs(),study,'different-freeze')


def test_unbound_conditional_ledger_is_rejected_even_if_process_and_preflight_rehashed(tmp_path,monkeypatch):
    import json
    study,folder,process,pre=conditional_binding_fixture(tmp_path,monkeypatch)
    data=json.loads(process.read_text());del data['artifacts'][str(folder/'input_hashes.json')];process.write_text(json.dumps(data))
    data=json.loads(pre.read_text());data['artifacts'][str(process)]=a.io.digest(process);pre.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Process-bound'):a.bind_conditional_audit(a.io.Inputs(),study,a.io.digest(study/'freeze.json'))
