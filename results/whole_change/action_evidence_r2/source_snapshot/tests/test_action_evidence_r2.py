"""Numerical-attempt lineage and private-pipeline isolation; no real study reads."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
spec=importlib.util.spec_from_file_location('action_r2_tests',HERE/'action_evidence_r2.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


@pytest.fixture
def prefix(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'relative',lambda p:str(Path(p).resolve().relative_to(tmp_path)))
    monkeypatch.setattr(m,'path_of',lambda p:tmp_path/p)
    parent=tmp_path/'r1';parent.mkdir();artifacts={}
    for i in range(282):
        for tail in (f'fits/{i}/fit.json',f'fits/{i}/arrays.npz',f'scores/{i}/score.npz'):
            p=parent/tail;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'hash-only fixture')
            artifacts[m.relative(p)]=m.digest(p)
    failure=dict(status='failed',proper_losses_evaluated=False,completed_fits=[{}]*282,
        completed_predictions=[{}]*282,artifacts=artifacts,
        numerical_report=dict(failure_kind='gradient_gate',accepted=False,optimizer_success=True,grad_inf=1.1e-6))
    m.save(parent/'fit_failure.json',failure)
    for name in ('freeze.json','manifest.json','fit_predict_failure.json','observations_complete.json','targets_complete.json'):
        m.save(parent/name,dict(fixture=name))
    return parent,failure


def test_old_partial_payloads_are_hash_only_and_inventory_exact(prefix,monkeypatch):
    parent,failure=prefix;reader=m.read
    def only_failure(path):
        assert Path(path).name=='fit_failure.json'
        return reader(path)
    monkeypatch.setattr(m,'read',only_failure)
    assert len(m.parent_inventory(parent)['artifacts'])==846
    (parent/'scores/extra.npz').write_bytes(b'extra')
    with pytest.raises(ValueError,match='Exact 282'):m.parent_inventory(parent)


@pytest.mark.parametrize('field,value', [('accepted',True),('optimizer_success',False),('grad_inf',1e-6)])
def test_original_failure_cannot_be_reinterpreted(prefix,field,value):
    parent,failure=prefix;failure['numerical_report'][field]=value
    (parent/'fit_failure.json').write_text(json.dumps(failure))
    with pytest.raises(ValueError,match='original numerical failure'):m.parent_inventory(parent)


def test_partial_evaluation_invalidates_reuse(prefix):
    parent,_=prefix;(parent/'evaluation').mkdir()
    with pytest.raises(ValueError,match='not completed or evaluated'):m.parent_inventory(parent)


def test_failed_audit_and_claimed_score_reads_refuse(prefix,tmp_path,monkeypatch):
    parent,_=prefix;audit=tmp_path/'audit';audit.mkdir();process=tmp_path/'process.json'
    run=dict(status='passed',study_freeze_sha256=m.digest(parent/'freeze.json'),accepted_fits=282,
        partial_score_archives=282,complete_score_or_evaluation_markers=False,partial_score_contents_read=True,
        own_heldout_target_contents_read=False,optimizer_or_inference_called=False,heldout_metrics_computed=False,
        failed_numeric_reconstruction={'combined_acceptance_passes':False})
    m.save(audit/'run.json',run);m.save(process,{'status':'passed'})
    monkeypatch.setattr(m,'FAILURE_AUDIT',audit);monkeypatch.setattr(m,'FAILURE_PROCESS',process)
    with pytest.raises(ValueError,match='training-only failure audit'):
        m.failure_evidence(m.BASE.core.Inputs(),parent)
    run['partial_score_contents_read']=False;run['status']='failed';(audit/'run.json').write_text(json.dumps(run))
    with pytest.raises(ValueError,match='training-only failure audit'):
        m.failure_evidence(m.BASE.core.Inputs(),parent)


def test_two_private_modules_do_not_modify_original_pipeline_or_head():
    assert m.BASE is not m.PARENT and m.BASE.head is m.NEWTON
    assert m.PARENT.head.OPTIONS=={'ftol':0.,'gtol':1e-6,'maxiter':1000}
    assert m.BASE.head.OPTIONS=={'method':'analytic_damped_centered_newton','maxiter':1000}
    original=importlib.util.spec_from_file_location('unmodified_pipeline_again',HERE/'action_evidence.py')
    other=importlib.util.module_from_spec(original);original.loader.exec_module(other)
    assert other.head is m.PARENT.head and other.check is not m.check
    assert 'optimizer_success' in repr(m.PARENT.completed_predictions.__code__.co_consts)
    constants=repr(m.BASE.completed_predictions.__code__.co_consts)
    assert 'optimizer_success' not in constants and 'solver_success' in constants
    assert 'solver_objective' in constants and 'optimizer_objective' not in constants


def test_original_markers_keep_parent_scope_and_own_predictions_keep_r2(tmp_path,monkeypatch):
    parent=tmp_path/'r1';child=tmp_path/'r2';parent.mkdir();child.mkdir()
    monkeypatch.setattr(m,'path_of',lambda p:Path(p))
    m.save(child/'freeze.json',{'parent_study':str(parent)})
    data={'status':'complete','freeze_sha256':'parent-generation'}
    m.save(parent/'targets_complete.json',data);m.save(child/'targets_complete.json',data)
    calls=[]
    def old(study,name):calls.append((study,name));return data
    monkeypatch.setattr(m.PARENT,'complete_marker',old)
    assert m.complete_marker(child,'targets_complete.json')['freeze_sha256']=='parent-generation'
    assert calls==[(parent,'targets_complete.json')]
    (child/'targets_complete.json').write_text(json.dumps(dict(data,freeze_sha256='r2-generation')))
    with pytest.raises(ValueError,match='marker bytes'):m.complete_marker(child,'targets_complete.json')


def test_symlink_redirection_refused_even_when_bytes_same(tmp_path,monkeypatch):
    parent=tmp_path/'r1';child=tmp_path/'r2';other=tmp_path/'copy'
    for p in (parent,child,other):p.mkdir()
    for name in ('observations','targets'):
        (parent/name).mkdir();(other/name).mkdir();(child/name).symlink_to(parent/name,target_is_directory=True)
    m.save(parent/'freeze.json',{})
    for name in ('manifest.json','observations_complete.json','targets_complete.json'):
        data={'freeze_sha256':m.digest(parent/'freeze.json')}
        m.save(parent/name,data);m.save(child/name,data)
    frozen=dict(schema='action_evidence_numerical_r2_v1',versions=m.BASE.versions(),head_options=m.NEWTON.OPTIONS,
        head_gradient_gate=m.NEWTON.ACCEPT_GRAD_INF,blocks={k:v.tolist() for k,v in m.BASE.BLOCKS.items()},
        parent_study=str(parent),parent_freeze_sha256=m.digest(parent/'freeze.json'),
        manifest_sha256=m.digest(child/'manifest.json'),sources={},inputs={})
    m.save(child/'freeze.json',frozen);monkeypatch.setattr(m,'path_of',lambda p:Path(p))
    monkeypatch.setattr(m.PARENT,'check',lambda p:None);monkeypatch.setattr(m,'parent_inventory',lambda p:None)
    m.check(child)
    (child/'targets').unlink();(child/'targets').symlink_to(other/'targets',target_is_directory=True)
    with pytest.raises(ValueError,match='reuse location'):m.check(child)
