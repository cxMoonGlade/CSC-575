"""Sequence fitting, decoding and group weighting on toy event arrays."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chordrec import structured_sequence as s


def item(group, rank, support):
    support = np.asarray(support, float)
    n = len(support)
    return dict(
        group=group,
        rank=np.asarray(rank, float),
        blocks=s.blocks(support),
        neural=np.arange(n * 3).reshape(n, 3) / 10,
        q=np.tile([0.2, 0.3, 0.5], (n, 1)),
    )


def test_unknowns_split_training_but_partial_support_stays():
    assert s.blocks([0, 1e-20, 2, 0, 3, 0]) == [(1, 3), (4, 5)]
    assert s.blocks([]) == []
    assert s.blocks([0, 0]) == []


def test_center_is_group_weighted_and_uses_only_internal_finite_edges():
    items = [item('a', [0.1, 0.9, 0.99], [1, 1, 1, 0]), item('b', [0.7, np.nan], [1, 1, 1])]
    report = s.training_mean(items, {'a': 3, 'b': 6})
    assert report['mean'] == pytest.approx((0.1 / 3 + 0.9 / 3 + 0.7 / 6) / (2 / 3 + 1 / 6))
    assert report['finite_edges'] == 3 and report['missing_edges'] == 1
    assert abs(report['weighted_centered_sum']) < 1e-14
    assert s.centered_rank([np.nan], report['mean'])[0] == 0


def test_constant_source_cannot_split_the_continuity_penalty():
    items = [item('a', [0.8, np.nan, 0.8], [1, 1, 1, 1])]
    center = s.training_mean(items, {'a': 4})
    training = s.make_training(items, {'a': 4}, center['mean'])
    np.testing.assert_array_equal(training[0][1], 0)
    base, _ = s.objective(np.array([1.0, -0.4]), training, s.METHODS[0])
    joint, grad = s.objective(np.array([1.0, -0.4, 2.0]), training, s.METHODS[1])
    assert joint == pytest.approx(base + 2.0)
    assert grad[2] == pytest.approx(2.0)


def test_no_finite_training_edges_has_fixed_fallback():
    report = s.training_mean([item('a', [np.nan], [1, 1]), item('z', [], [0])], {'a': 2, 'z': 0})
    assert report['mean'] == 0.5 and report['no_finite_edges']
    assert report['weighted_centered_sum'] == 0


def test_objective_gradient_against_finite_difference():
    items = [item('a', [0.2, 0.8], [1, 1, 1]), item('b', [0.7], [1, 1])]
    counts = {'a': 3, 'b': 2}
    center = s.training_mean(items, counts)
    training = s.make_training(items, counts, center['mean'])
    theta = np.array([0.9, -0.6, 0.4])
    _, gradient = s.objective(theta, training, s.METHODS[1])
    for j in range(3):
        step = np.eye(3)[j] * 1e-5
        numeric = (
            s.objective(theta + step, training, s.METHODS[1])[0]
            - s.objective(theta - step, training, s.METHODS[1])[0]
        ) / 2e-5
        assert gradient[j] == pytest.approx(numeric, abs=1e-8)


def test_full_path_is_globally_optimal_not_hard_gated():
    e = np.array([[0.9, 0.2, 0.1], [0.1, 0.7, 0.5], [0.8, 0.3, 0.2]])
    x = np.array([-0.4, 0.3])
    theta = np.array([2.0, -0.6, 1.1])

    def energy(path):
        return theta[0] * sum(e[i, c] for i, c in enumerate(path)) + sum(
            (theta[1] + theta[2] * x[i]) * (path[i] != path[i + 1]) for i in range(2)
        )

    path = s.max_path(e, x, theta)
    assert energy(path) == pytest.approx(max(energy(p) for p in itertools.product(range(3), repeat=3)))
    np.testing.assert_array_equal(s.max_path(np.zeros((4, 3)), np.zeros(3), np.zeros(3)), [0, 0, 0, 0])


def test_group_score_weights_and_single_omission_rule():
    groups = [dict(group=f'{d}{j}', dataset=d, fold=j) for d in ('klangio', 'idmt') for j in range(3)]
    rows = []
    for g in groups:
        for m, loss in zip(s.METHODS, (2.0, 1.9)):
            rows.append(dict(group=g['group'], method=m, positive_cells=10, block_nll=10 * loss))
    result = s.summarize(rows, groups)
    assert result['primary_passes']
    # A large gain in one group cannot conceal deterioration in both others.
    for r in rows:
        if r['method'] == s.METHODS[1] and r['group'] == 'klangio0':
            r['block_nll'] = 0.0
        elif r['method'] == s.METHODS[1] and r['group'].startswith('klangio'):
            r['block_nll'] = 21.0
    result = s.summarize(rows, groups)
    assert result['datasets'][0]['delta'] < 0 and not result['primary_passes']


def test_zero_group_remains_null_and_cannot_satisfy_two_group_rule():
    groups = [dict(group=d + str(j), dataset=d, fold=j) for d in ('klangio', 'idmt') for j in range(2)]
    rows = [
        dict(
            group=g['group'],
            method=m,
            positive_cells=int(g['fold'] == 0),
            block_nll=(2.0 - i) * int(g['fold'] == 0),
        )
        for g in groups
        for i, m in enumerate(s.METHODS)
    ]
    result = s.summarize(rows, groups)
    assert not result['primary_passes']
    assert sum(g['delta'] is None for g in result['groups']) == 2


def test_fit_rejects_failed_optimizer_or_large_projected_gradient(monkeypatch):
    def optimize(*args, **kwargs):
        return SimpleNamespace(x=np.zeros(3), success=success, status=0, message='test', nit=0, nfev=1)

    monkeypatch.setattr(s, 'minimize', optimize)
    monkeypatch.setattr(s, 'objective', lambda *args: (1.0, np.array([2.0, gradient, 3.0])))
    success, gradient = True, 0.0
    assert s.fit_one([], s.METHODS[1])['accepted']
    success = False
    assert not s.fit_one([], s.METHODS[1])['accepted']
    success, gradient = True, 1.0001e-6
    assert not s.fit_one([], s.METHODS[1])['accepted']


def test_fit_fold_uses_only_training_targets(tmp_path, monkeypatch):
    records = [dict(id='train', fit_group='a', fold=0), dict(id='test', fit_group='b', fold=1)]
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(records=records)))
    (tmp_path / 'observations').mkdir()
    (tmp_path / 'targets').mkdir()
    neural = np.eye(24)[:3]
    np.savez(tmp_path / 'observations/train.npz', neural=neural, rank=[0.25, 0.75])
    np.savez(tmp_path / 'observations/test.npz', neural=neural, rank=[0.9, 0.9])
    np.savez(tmp_path / 'targets/train.npz', target_seconds=neural * [[1.0], [2.0], [0.0]])

    def fit(training, method):
        assert len(training) == 1
        scores, centered, target, weight = training[0]
        np.testing.assert_array_equal(scores, neural[:2])
        np.testing.assert_array_equal(centered, [0.0])
        np.testing.assert_array_equal(target, [2.0, 1.0, 0.0])
        assert weight == 0.5
        return dict(accepted=True, theta=[1.0, -1.0, 0.0 if method == s.METHODS[0] else 2.0])

    monkeypatch.setattr(s, 'fit_one', fit)
    fits, paths = s.fit_fold(tmp_path, 1)
    for method in s.METHODS:
        assert fits[method]['center']['mean'] == 0.25
        assert set(paths[method]) == {'test'}
    np.testing.assert_array_equal(paths[s.METHODS[0]]['test'], [0, 0, 0])
    np.testing.assert_array_equal(paths[s.METHODS[1]]['test'], [0, 1, 2])


def test_fold_rejects_group_leakage_before_loading_arrays(tmp_path):
    records = [dict(id='a', fit_group='same', fold=0), dict(id='b', fit_group='same', fold=1)]
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(records=records)))
    with pytest.raises(ValueError, match='whole source groups'):
        s.fit_fold(tmp_path, 1)


def test_projection_ranks_weight_partial_frames_and_ignore_silence():
    chroma = np.eye(12)[:, [0, 0, 1, 1, 0, 0]]
    chroma[:, -1] = 0.
    features = dict(times=np.arange(.5, 6.), harmonic=chroma, duration=6.)
    np.testing.assert_array_equal(s.projection_ranks(features, np.arange(6)),
                                  [.25, .75, .25, .75, np.nan])
    # The middle cell contains 0.25 seconds of C and 0.75 seconds of C sharp.
    short = dict(times=features["times"][:4], harmonic=chroma[:, :4], duration=4.)
    np.testing.assert_array_equal(s.projection_ranks(short, [0., 1.75, 2.75]), [.75, .25])
    assert s.projection_ranks(features, []).size == s.projection_ranks(features, [0.]).size == 0
    with pytest.raises(ValueError, match="increasing event times"):
        s.projection_ranks(features, [0., 1., 1.])


@pytest.mark.parametrize('method', s.METHODS)
def test_saved_player_recording_reproduces_held_out_path(method):
    study = Path(__file__).resolve().parents[1] / 'results/whole_change/structured_sequence'
    recording = 'recording_1003_line'
    fit = json.loads((study / 'predictions' / f'fold_4_{method}.json').read_text())
    assert fit['accepted'] and recording in fit['heldout_records']
    with np.load(study / 'observations' / f'{recording}.npz') as events:
        path = s.predict(events['neural'], events['rank'], fit)
    with np.load(study / 'predictions' / method / f'{recording}.npz') as expected:
        np.testing.assert_array_equal(path, expected['path'])
