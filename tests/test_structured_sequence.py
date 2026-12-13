import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / 'docs/research/whole_change_2026-12-08'
sys.path.insert(0, str(HERE))
import structured_sequence as s


def item(group, rank, support, q=None):
    support = np.asarray(support, float)
    n = len(support)
    return dict(group=group, rank=np.asarray(rank, float), blocks=s.blocks(support),
                neural=np.arange(n*3).reshape(n, 3)/10,
                q=np.tile([.2, .3, .5], (n, 1)) if q is None else np.asarray(q, float))


def test_unknowns_split_training_but_partial_support_stays():
    assert s.blocks([0, 1e-20, 2, 0, 3, 0]) == [(1, 3), (4, 5)]
    assert s.blocks([]) == []
    assert s.blocks([0, 0]) == []


def test_center_is_group_weighted_and_uses_only_internal_finite_edges():
    items = [item('a', [.1, .9, .99], [1,1,1,0]), item('b', [.7, np.nan], [1,1,1])]
    report = s.training_mean(items, {'a': 3, 'b': 6})
    assert report['mean'] == pytest.approx((.1/3+.9/3+.7/6)/(2/3+1/6))
    assert report['finite_edges'] == 3 and report['missing_edges'] == 1
    assert abs(report['weighted_centered_sum']) < 1e-14
    assert s.centered_rank([np.nan], report['mean'])[0] == 0


def test_constant_source_cannot_split_the_continuity_penalty():
    items = [item('a', [.8, np.nan, .8], [1,1,1,1])]
    center = s.training_mean(items, {'a': 4})
    training = s.make_training(items, {'a': 4}, center['mean'])
    np.testing.assert_array_equal(training[0][1], 0)
    base, _ = s.objective(np.array([1., -.4]), training, s.METHODS[0])
    joint, grad = s.objective(np.array([1., -.4, 2.]), training, s.METHODS[1])
    assert joint == pytest.approx(base+2.)
    assert grad[2] == pytest.approx(2.)


def test_no_finite_training_edges_has_fixed_fallback():
    report = s.training_mean([item('a', [np.nan], [1,1]), item('z', [], [0])], {'a': 2, 'z': 0})
    assert report['mean'] == .5 and report['no_finite_edges']
    assert report['weighted_centered_sum'] == 0


def test_objective_gradient_against_finite_difference():
    items = [item('a', [.2,.8], [1,1,1]), item('b', [.7], [1,1])]
    counts = {'a':3, 'b':2}
    center = s.training_mean(items, counts)
    training = s.make_training(items, counts, center['mean'])
    theta = np.array([.9,-.6,.4])
    _, gradient = s.objective(theta, training, s.METHODS[1])
    for j in range(3):
        step = np.eye(3)[j]*1e-5
        numeric = (s.objective(theta+step, training, s.METHODS[1])[0]-s.objective(theta-step, training, s.METHODS[1])[0])/2e-5
        assert gradient[j] == pytest.approx(numeric, abs=1e-8)


def test_full_path_is_globally_optimal_not_hard_gated():
    e = np.array([[.9,.2,.1],[.1,.7,.5],[.8,.3,.2]])
    x = np.array([-.4,.3])
    theta = np.array([2.,-.6,1.1])
    def energy(path):
        return theta[0]*sum(e[i,c] for i,c in enumerate(path))+sum((theta[1]+theta[2]*x[i])*(path[i]!=path[i+1]) for i in range(2))
    path = s.max_path(e,x,theta)
    assert energy(path) == pytest.approx(max(energy(p) for p in itertools.product(range(3), repeat=3)))
    np.testing.assert_array_equal(s.max_path(np.zeros((4,3)), np.zeros(3), np.zeros(3)), [0,0,0,0])


def test_group_score_weights_and_single_omission_rule():
    groups = [dict(group=f'{d}{j}', dataset=d, fold=j) for d in ('klangio','idmt') for j in range(3)]
    rows=[]
    for g in groups:
        for m, loss in zip(s.METHODS, (2.,1.9)):
            rows.append(dict(group=g['group'],method=m,positive_cells=10,block_nll=10*loss))
    result=s.summarize(rows, groups)
    assert result['primary_passes']
    # A large gain in one group cannot conceal deterioration in both others.
    for r in rows:
        if r['method']==s.METHODS[1] and r['group']=='klangio0': r['block_nll']=0.
        elif r['method']==s.METHODS[1] and r['group'].startswith('klangio'): r['block_nll']=21.
    result=s.summarize(rows,groups)
    assert result['datasets'][0]['delta']<0 and not result['primary_passes']


def test_zero_group_remains_null_and_cannot_satisfy_two_group_rule():
    groups=[dict(group=d+str(j),dataset=d,fold=j) for d in ('klangio','idmt') for j in range(2)]
    rows=[dict(group=g['group'],method=m,positive_cells=int(g['fold']==0),block_nll=(2.-i)*int(g['fold']==0))
          for g in groups for i,m in enumerate(s.METHODS)]
    result=s.summarize(rows,groups)
    assert not result['primary_passes']
    assert sum(g['delta'] is None for g in result['groups'])==2


def test_evaluation_refuses_missing_prediction_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(s,'check',lambda p: ({'records':[]},{}))
    seen=[]
    def verify(p,name):
        seen.append(name)
        if name=='prediction': raise ValueError('Incomplete predictions')
    monkeypatch.setattr(s,'verify_marker',verify)
    with pytest.raises(ValueError,match='Incomplete'):
        s.evaluate(tmp_path)
    assert seen==['observation','target','prediction']
    assert not (tmp_path/'evaluation').exists()


def test_fit_fold_reference_access_and_target_free_prediction(tmp_path, monkeypatch):
    records=[dict(id=f'r{i}',fit_group=f'g{i}',fold=i) for i in range(5)]
    monkeypatch.setattr(s,'check',lambda p: ({'records':records},{}))
    monkeypatch.setattr(s,'verify_marker',lambda p,n: {})
    monkeypatch.setattr(s,'read',lambda p: {'positive_cells_by_group':{f'g{i}':2 for i in range(5)}})
    access=[]
    def load(p,r,with_target):
        access.append((r['id'],with_target))
        out=item(r['fit_group'],[.4],[1,1])
        out['times']=np.array([0.,1.])
        return out
    monkeypatch.setattr(s,'load_item',load)
    fitted=[]
    def fit(training,method):
        fitted.append(method)
        return dict(accepted=True,theta=[1.,0.,0.])
    monkeypatch.setattr(s,'fit_one',fit)
    monkeypatch.setattr(s,'marker',lambda *a,**k: None)
    (tmp_path/'target_complete.json').write_text('{}')
    s.fit_predict(tmp_path)
    assert len(fitted)==10
    for i in range(5):
        segment=access[i*6:(i+1)*6]
        assert segment[:4]==[(f'r{j}',True) for j in range(5) if j!=i]
        assert segment[4:]==[(f'r{i}',False),(f'r{i}',False)]


def test_marker_rejects_a_valid_hash_subset_or_an_extra_file(tmp_path):
    (tmp_path/'freeze.json').write_text('{}')
    s.save(tmp_path/'manifest.json',dict(records=[dict(id='a'),dict(id='b')]))
    folder=tmp_path/'observations';folder.mkdir()
    paths=[folder/'a.npz',folder/'b.npz',folder/'inventory.json']
    for p in paths:p.write_text('{}')
    s.marker(tmp_path,'observation',paths[:1])
    with pytest.raises(ValueError,match='Exact complete'):
        s.verify_marker(tmp_path,'observation')
    s.marker(tmp_path,'observation',paths)
    assert s.verify_marker(tmp_path,'observation')['status']=='complete'
    (folder/'stale.json').write_text('{}')
    with pytest.raises(ValueError,match='Exact complete'):
        s.verify_marker(tmp_path,'observation')


def test_first_optimizer_exception_is_preserved_without_completion(tmp_path,monkeypatch):
    records=[dict(id=f'r{i}',fit_group=f'g{i}',fold=i) for i in range(5)]
    monkeypatch.setattr(s,'check',lambda p: ({'records':records},{}))
    monkeypatch.setattr(s,'verify_marker',lambda p,n:{})
    monkeypatch.setattr(s,'read',lambda p:{'positive_cells_by_group':{f'g{i}':2 for i in range(5)}})
    monkeypatch.setattr(s,'load_item',lambda p,r,t:item(r['fit_group'],[.3],[1,1]))
    def fail(*args):raise FloatingPointError('synthetic nonfinite objective')
    monkeypatch.setattr(s,'fit_one',fail)
    with pytest.raises(FloatingPointError):s.fit_predict(tmp_path)
    failure=json.loads((tmp_path/'fit_failure.json').read_text())
    report=json.loads((tmp_path/'predictions/fold_0_E_sequence.json').read_text())
    assert failure['fold']==0 and report['exception_type']=='FloatingPointError'
    assert not report['accepted'] and not (tmp_path/'prediction_complete.json').exists()
