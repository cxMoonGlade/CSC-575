"""Tiny saved-artifact workflow; no real recordings, optimization or metrics."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
sys.path.insert(0, str(HERE))
import structured_sequence_output as out

s = out.sequence


@pytest.fixture
def study(tmp_path, monkeypatch):
    s.save(tmp_path/'freeze.json', {})
    records = []
    for i, dataset in enumerate(('klangio', 'klangio', 'klangio', 'idmt', 'idmt')):
        ident, group = f'r{i}', f'{dataset}:g{i}'
        times, original = np.array([.25, 1., 3.]), np.array([0, 1, 0])
        neural = np.zeros((3, 24)); neural[np.arange(3), original] = 1.
        reference = out.path_intervals(times, original, 4.) if i == 0 else []
        metrics = out.evaluate_intervals(reference, out.path_intervals(times, original, 4.), 4.)
        rp = tmp_path/'reference'/f'{ident}.json'
        s.save(rp, dict(id=ident, reference=reference, old_joint_metrics=metrics))
        records.append(dict(id=ident, dataset=dataset, fit_group=group, fold=i,
                            event_count=3, duration=4., reference=str(rp)))
        for name in ('observations', 'targets'):
            (tmp_path/name).mkdir(exist_ok=True)
        np.savez_compressed(tmp_path/'observations'/f'{ident}.npz', times=times,
                            original=original, neural=neural, rank=np.array([.3, .7]))
        np.savez_compressed(tmp_path/'targets'/f'{ident}.npz', q=np.zeros((3, 24)))
    manifest = dict(records=records, fits=10)
    s.save(tmp_path/'manifest.json', manifest)
    monkeypatch.setattr(s, 'check', lambda p: (manifest, {}))
    for name, marker in (('observations', 'observation'), ('targets', 'target')):
        s.save(tmp_path/name/'inventory.json', {})
        extra = {} if marker == 'observation' else {'observation_complete_sha256': s.digest(tmp_path/'observation_complete.json')}
        s.marker(tmp_path, marker, sorted((tmp_path/name).iterdir()), **extra)
    files = []
    for record in records:
        for method in s.METHODS:
            other = [r for r in records if r != record]
            fit = dict(fold=record['fold'], method=method, theta=[1., 0., 0.], center={'mean': .5},
                training_records=[r['id'] for r in other], heldout_records=[record['id']],
                training_groups=sorted(r['fit_group'] for r in other), accepted=True, success=True,
                options=s.OPTIONS, objective=1., gradient_active=[0.]*(2 if method == s.METHODS[0] else 3), projected_gradient_inf=0.)
            p = tmp_path/'predictions'/f"fold_{record['fold']}_{method}.json"
            s.save(p, fit); files.append(p)
            p = tmp_path/'predictions'/method/(record['id']+'.npz')
            p.parent.mkdir(exist_ok=True)
            item = s.load_item(tmp_path, record, False)
            np.savez_compressed(p, times=item['times'], path=item['original'], theta=fit['theta'])
            files.append(p)
    s.marker(tmp_path, 'prediction', files, fits=10, output_paths=10,
             target_complete_sha256=s.digest(tmp_path/'target_complete.json'))
    s.save(tmp_path/'evaluation/records.json', [])
    s.save(tmp_path/'evaluation/summary.json', {'primary_passes': True})
    refresh_evaluation(tmp_path)
    return tmp_path, manifest


def refresh_evaluation(path, passes=True):
    s.marker(path, 'evaluation', [path/'evaluation/records.json', path/'evaluation/summary.json'],
        primary_passes=passes, prediction_complete_sha256=s.digest(path/'prediction_complete.json'))


@pytest.mark.parametrize('failure', ['primary', 'generation', 'summary'])
def test_gate_refuses_before_reference_read_or_metric_call(study, monkeypatch, failure):
    path, _ = study
    if failure == 'primary':
        refresh_evaluation(path, False)
    elif failure == 'generation':
        m = s.read(path/'target_complete.json'); m['observation_complete_sha256'] = 'bad'
        s.save(path/'target_complete.json', m)
    else:
        s.save(path/'evaluation/summary.json', {'primary_passes': False})
        refresh_evaluation(path)
    read = s.read
    def guarded_read(p):
        assert Path(p).parent.name != 'reference'
        return read(p)
    monkeypatch.setattr(s, 'read', guarded_read)
    monkeypatch.setattr(out, 'evaluate_intervals', lambda *a, **k: pytest.fail('Metric gate bypassed'))
    with pytest.raises(ValueError):
        out.evaluate(path)
    assert not (path/'full_output').exists()


def test_saved_path_must_reproduce_even_if_marker_is_rehashed(study, monkeypatch):
    path, _ = study
    p = path/'predictions'/s.METHODS[1]/'r0.npz'
    with np.load(p) as a: values = {k: a[k].copy() for k in a.files}
    values['path'][1] = 2
    np.savez_compressed(p, **values)
    m = s.read(path/'prediction_complete.json'); m['artifacts'][s.relative(p)] = s.digest(p)
    s.save(path/'prediction_complete.json', m); refresh_evaluation(path)
    monkeypatch.setattr(out, 'evaluate_intervals', lambda *a, **k: pytest.fail('Scored before path reproduction'))
    with pytest.raises(ValueError, match='Saved full path'):
        out.evaluate(path)
    assert not (path/'full_output').exists()


def test_complete_toy_output_keeps_both_methods_zero_support_and_old_ids(study):
    path, _ = study
    result = out.evaluate(path)
    assert result['method_rows'] == 15
    assert set(result['complete_goal_by_method']) == set(s.METHODS)
    marker = s.verify_marker(path, 'full_output')
    assert marker['evaluation_complete_sha256'] == s.digest(path/'evaluation_complete.json')
    first = s.read(path/'full_output/records/r0.json')
    assert first[0]['intervals'][0] == [0., .25, 'N']
    assert all(not r['labelled_trace']['lost'] and not r['timing_trace']['lost'] for r in first)
    summary = s.read(path/'full_output/summary.json')
    assert not summary['joint_candidate_passes']  # unchanged stable counts are not a decrease
    assert all(r['zero_support_records'] > 0 and r['duration_accuracy'] is None
               for r in summary['rows'] if r['name'] in ('idmt', 'idmt:g3', 'idmt:g4'))


def test_duration_gain_and_fewer_switches_cannot_cancel_old_identity_loss():
    times, duration = np.array([0., 1., 3.]), 4.
    old = out.path_intervals(times, np.array([0, 1, 0]), duration)
    labels = (old[0][2], old[1][2])
    reference = [(0., 1., labels[0]), (1., 1.1, labels[1]), (1.1, 4., labels[0])]
    original = out.evaluate_intervals(reference, old, duration)
    edited = out.evaluate_intervals(reference, out.path_intervals(times, np.array([0, 0, 0]), duration), duration)
    row = dict(id='brief_correct_middle', group='g', method=s.METHODS[1], metrics=edited,
               original=original, **out.compare_metrics(original, edited))
    result = out.aggregate([row])
    assert result['correct_seconds_delta'] > 0 and result['stable_switches_delta'] < 0
    assert result['labelled_identity_lost'] > 0 and result['timing_identity_lost'] > 0
    assert not result['strong_output_criterion']
