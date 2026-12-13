"""Check the constrained score objective against exhaustive paths."""
import itertools

import numpy as np
import pytest

from chordrec.complement_decode import constrained_path, path_intervals, projection_cells
from chordrec.model import LABELS, chord_templates


EPS = 1e-12
MODES = ("relative", "absolute", "neural", "rolled", "unrestricted")


def allowed(neural, projection, mode, event, before, after):
    if before == after or mode == "unrestricted":
        return True
    if mode == "absolute":
        return (
            projection[event - 1, before] >= projection[event - 1, after] - EPS
            and projection[event, after] > projection[event, before] + EPS
        )
    scores = neural if mode == "neural" else projection
    position = event
    if mode == "rolled":
        changes = len(scores) - 1
        position = 1 + (event - 1 - changes // 2) % changes
    old_contrast = scores[position - 1, after] - scores[position - 1, before]
    new_contrast = scores[position, after] - scores[position, before]
    return new_contrast - old_contrast > EPS


def objective(neural, path):
    return sum(neural[event, state] for event, state in enumerate(path))


@pytest.mark.parametrize("mode", MODES)
def test_path_matches_exhaustive_optimum(mode):
    rng = np.random.default_rng(9217)
    for events, states in ((2, 2), (3, 3), (4, 3), (5, 2)):
        for _ in range(8):
            neural = rng.random((events, states))
            projection = rng.random((events, states))
            path = constrained_path(neural, projection, mode=mode)
            feasible = [
                candidate
                for candidate in itertools.product(range(states), repeat=events)
                if all(allowed(neural, projection, mode, event, candidate[event - 1], candidate[event])
                       for event in range(1, events))
            ]
            assert path.shape == (events,)
            assert np.issubdtype(path.dtype, np.integer)
            assert all(allowed(neural, projection, mode, event, path[event - 1], path[event])
                       for event in range(1, events))
            assert objective(neural, path) == pytest.approx(
                max(objective(neural, candidate) for candidate in feasible), abs=1e-12
            )


def test_relative_evidence_ignores_fixed_chord_bias_and_common_offsets():
    rng = np.random.default_rng(891)
    neural = rng.random((25, 7))
    projection = rng.random((25, 7))
    expected = constrained_path(neural, projection)
    transformed = 3 * projection + rng.random((1, 7)) + rng.random((25, 1))
    np.testing.assert_array_equal(constrained_path(neural, transformed), expected)


def test_relative_change_can_survive_wrong_absolute_projection_ranking():
    neural = np.array([[1.0, 0.0], [0.0, 1.0]])
    projection = np.array([[0.9, 0.1], [0.9, 0.2]])
    assert constrained_path(neural, projection, mode="relative").tolist() == [0, 1]
    assert constrained_path(neural, projection, mode="absolute").tolist() == [0, 0]


@pytest.mark.parametrize("mode", ("neural", "unrestricted"))
def test_neural_contrast_preserves_strict_neural_argmax(mode):
    rng = np.random.default_rng(719)
    neural = rng.random((80, 24))
    projection = rng.random((80, 24))
    np.testing.assert_array_equal(
        constrained_path(neural, projection, mode=mode), np.argmax(neural, axis=1)
    )


def test_constraint_can_introduce_a_third_label_and_an_extra_switch():
    neural = np.array([[1.0, 0.0, 0.0], [1.0, 0.9, 0.0], [0.0, 0.0, 1.0]])
    projection = np.array([[0.2, 0.2, 0.2], [0.2, 0.3, 0.4], [0.4, 0.3, 0.5]])
    raw = np.argmax(neural, axis=1)
    path = constrained_path(neural, projection)
    assert raw.tolist() == [0, 0, 2]
    assert path.tolist() == [0, 1, 2]
    assert np.count_nonzero(np.diff(path)) > np.count_nonzero(np.diff(raw))


def test_zero_change_evidence_selects_the_best_constant_chord():
    neural = np.array([[0.9, 0.1], [0.1, 0.8], [0.1, 0.8]])
    projection = np.ones_like(neural)
    assert constrained_path(neural, projection).tolist() == [1, 1, 1]


def test_tied_predecessors_prefer_staying_then_lowest_index():
    neural = np.array([[1.0, 1.0], [0.0, 2.0]])
    projection = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert constrained_path(neural, projection).tolist() == [1, 1]
    neural = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
    projection = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert constrained_path(neural, projection).tolist() == [0, 2]


def test_tied_final_states_use_lowest_index():
    neural = np.ones((3, 2))
    assert constrained_path(neural, neural).tolist() == [0, 0, 0]


def test_roundoff_tolerance_is_the_only_positive_contrast_cutoff():
    neural = np.array([[1.0, 0.0], [0.0, 1.0]])
    blocked = np.array([[0.0, 0.0], [0.0, EPS / 2]])
    supported = np.array([[0.0, 0.0], [0.0, EPS * 2]])
    assert constrained_path(neural, blocked).tolist() == [0, 0]
    assert constrained_path(neural, supported).tolist() == [0, 1]


@pytest.mark.parametrize("mode", MODES)
def test_empty_single_event_and_single_state(mode):
    empty = constrained_path(np.empty((0, 3)), np.empty((0, 3)), mode=mode)
    assert empty.shape == (0,)
    assert np.issubdtype(empty.dtype, np.integer)
    assert constrained_path([[0.2, 0.8, 0.8]], [[0.7, 0.2, 0.1]], mode=mode).tolist() == [1]
    assert constrained_path([[0.1], [0.9]], [[0.4], [0.2]], mode=mode).tolist() == [0, 0]


@pytest.mark.parametrize("neural,projection", [
    (np.zeros(3), np.zeros(3)),
    (np.zeros((2, 3)), np.zeros((3, 2))),
    (np.zeros((2, 0)), np.zeros((2, 0))),
    (np.zeros((0, 0)), np.zeros((0, 0))),
    (np.zeros((1, 2, 3)), np.zeros((1, 2, 3))),
])
def test_rejects_invalid_dimensions(neural, projection):
    with pytest.raises(ValueError):
        constrained_path(neural, projection)


@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
@pytest.mark.parametrize("field", ("neural", "projection"))
def test_rejects_nonfinite_scores(bad, field):
    inputs = {"neural": np.ones((2, 2)), "projection": np.ones((2, 2))}
    inputs[field][0, 0] = bad
    with pytest.raises(ValueError):
        constrained_path(inputs["neural"], inputs["projection"])


def test_rejects_unknown_mode():
    with pytest.raises(ValueError):
        constrained_path(np.ones((2, 2)), np.ones((2, 2)), mode="unknown")


def test_inputs_are_not_modified():
    neural = np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
    projection = np.array([[0.2, 0.7], [0.4, 0.3], [0.5, 0.2]])
    saved_neural, saved_projection = neural.copy(), projection.copy()
    for mode in MODES:
        constrained_path(neural, projection, mode=mode)
    np.testing.assert_array_equal(neural, saved_neural)
    np.testing.assert_array_equal(projection, saved_projection)


def test_projection_integration_matches_direct_cell_overlap():
    rng = np.random.default_rng(814)
    times = np.array([0.0, 0.2, 0.65, 0.9])
    chroma = rng.random((12, len(times)))
    chroma /= np.linalg.norm(chroma, axis=0)
    starts = np.array([0.07, 0.22, 0.61, 0.96])
    ends = np.r_[starts[1:], 1.0]
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, 1.0]
    expected = []
    for start, end in zip(starts, ends):
        overlap = np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        expected.append(chord_templates() @ (chroma @ overlap / (end - start)))
    actual = projection_cells({"times": times, "chroma": chroma, "duration": 1.0}, starts)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)


def test_projection_cells_match_existing_linear_mean_scores():
    from chordrec.onset_mechanisms import segment_evidence

    rng = np.random.default_rng(887)
    times = np.arange(20) * 0.05
    chroma = rng.random((12, len(times)))
    chroma /= np.linalg.norm(chroma, axis=0)
    features = {"times": times, "chroma": chroma, "rms": np.ones(len(times)), "duration": 1.0}
    onsets = np.array([0.0, 0.013, 0.133, 0.33, 0.995])
    config = {"sample_rate": 22050, "hop_length": 512, "silence_db": -45}
    existing = segment_evidence(features, onsets, config)
    duration_weights = np.diff(np.r_[onsets, 1.0]) * 22050 / 512
    unweighted = existing["emissions"]["mean"][:24].T / duration_weights[:, None]
    np.testing.assert_allclose(projection_cells(features, onsets), unweighted, atol=1e-13, rtol=0)


def test_projection_handles_empty_onsets_and_one_frame():
    features = {"times": [0.0], "chroma": np.ones((12, 1)) / np.sqrt(12), "duration": 1.0}
    assert projection_cells(features, []).shape == (0, 24)
    scores = projection_cells(features, [0.1, 0.9])
    np.testing.assert_allclose(scores[0], scores[1], atol=1e-14, rtol=0)


@pytest.mark.parametrize("onsets", ([0.2, 0.2], [0.3, 0.2], [-0.1], [1.0], [np.nan], [[0.2]]))
def test_projection_rejects_invalid_onsets(onsets):
    features = {"times": [0.0, 0.5], "chroma": np.ones((12, 2)), "duration": 1.0}
    with pytest.raises(ValueError):
        projection_cells(features, onsets)


def test_intervals_keep_event_times_merge_repeats_and_cover_audio():
    actual = path_intervals([0.1, 0.3, 0.6, 0.9], [0, 0, 7, 7], 1.0)
    assert actual == [(0.0, 0.1, "N"), (0.1, 0.6, LABELS[0]), (0.6, 1.0, LABELS[7])]
    assert path_intervals([0.0], [0], 1.0) == [(0.0, 1.0, LABELS[0])]
    assert path_intervals([], np.array([], dtype=int), 1.0) == [(0.0, 1.0, "N")]


@pytest.mark.parametrize("starts,path,duration", [
    ([0.1, 0.2], [0], 1.0),
    ([0.1], [0.0], 1.0),
    ([0.1], [-1], 1.0),
    ([0.1], [24], 1.0),
    ([0.1, 0.1], [0, 1], 1.0),
    ([0.2, 0.1], [0, 1], 1.0),
    ([-0.1], [0], 1.0),
    ([1.0], [0], 1.0),
    ([np.nan], [0], 1.0),
    ([0.1], [0], 0.0),
    ([0.1], [0], np.inf),
])
def test_intervals_reject_invalid_alignment(starts, path, duration):
    with pytest.raises(ValueError):
        path_intervals(starts, path, duration)
