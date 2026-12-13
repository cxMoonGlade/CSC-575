"""Check fixed evidence decisions, simultaneous deletions and their limits."""
import itertools
import json
import math

import numpy as np
import pytest

from chordrec.complement_decode import path_intervals, projection_cells
from chordrec.model import LABELS, chord_templates
from chordrec.strum_metrics import evaluate_intervals
from chordrec.whole_decode import EPS, anchored_excursion_path


def scores_for(path):
    scores = np.zeros((len(path), 24))
    scores[np.arange(len(path)), path] = 1.0
    return scores


def projection_rows(values):
    values = np.asarray(values, dtype=float)
    result = np.full((len(values), 24), -10.0)
    result[:, :values.shape[1]] = values
    return result


def simple_oracle(times, neural, projection, duration):
    """Use scalar sums and Python tie order, without the implementation helpers."""
    original = [max(range(24), key=lambda c: neural[i, c]) for i in range(len(times))]
    groups = [list(group) for _, group in itertools.groupby(range(len(times)), key=lambda i: original[i])]
    ends = list(times[1:]) + [duration]
    means = []
    for group in groups:
        weight = math.fsum(ends[i] - times[i] for i in group)
        means.append([math.fsum(float(projection[i, c]) * (ends[i] - times[i]) for i in group) / weight
                      for c in range(24)])
    selected = []
    for i in range(1, len(groups) - 1):
        a, b, c = [original[groups[j][0]] for j in (i - 1, i, i + 1)]
        if a != c:
            continue
        if any(max(range(24), key=lambda state: means[j][state]) != a for j in (i - 1, i + 1)):
            continue
        delta = [means[j][b] - means[j][a] for j in (i - 1, i, i + 1)]
        if delta[1] < min(delta[0], delta[2]) - 1e-12:
            selected.append(i)
    edited = list(original)
    for i in selected:
        for event in groups[i]:
            edited[event] = original[groups[i - 1][0]]
    return edited, selected


def edges(times, path):
    return {(float(times[i]), int(path[i - 1]), int(path[i])) for i in range(1, len(path))
            if path[i] != path[i - 1]}


def assert_structure(times, original, edited, evidence):
    before, after = edges(times, original), edges(times, edited)
    selected = evidence["selected_run_indices"]
    assert after <= before
    assert len(before - after) == 2 * len(selected)
    assert not any(a + 1 == b for a, b in zip(selected, selected[1:]))
    if len(original):
        assert edited[0] == original[0] and edited[-1] == original[-1]
    if not selected:
        np.testing.assert_array_equal(edited, original)


def test_exhaustive_small_paths_match_scalar_oracle_and_exact_edge_deletion():
    for events in range(1, 6):
        weights = np.array([.125, .25, .5, .125, .25])[:events]
        times = .125 + np.r_[0.0, np.cumsum(weights[:-1])]
        duration = float(times[-1] + weights[-1])
        for original in itertools.product(range(2), repeat=events):
            neural = scores_for(original)
            for margins in itertools.product((-1.0, 0.0, 1.0), repeat=events):
                projection = projection_rows([[0.0, x] for x in margins])
                actual, evidence = anchored_excursion_path(times, neural, projection, duration)
                expected, selected = simple_oracle(times, neural, projection, duration)
                assert actual.tolist() == expected
                assert evidence["selected_run_indices"] == selected
                assert_structure(times, original, actual, evidence)


def test_random_repeated_events_match_oracle_without_mutating_inputs():
    rng = np.random.default_rng(12062026)
    for _ in range(200):
        events = int(rng.integers(1, 25))
        original = rng.integers(0, 4, events)
        times = np.cumsum(rng.uniform(.03, 2.0, events))
        duration = float(times[-1] + rng.uniform(.03, 2.0))
        neural = scores_for(original) + rng.uniform(0.0, .2, (events, 24))
        projection = projection_rows(rng.normal(size=(events, 4)))
        saved = [a.copy() for a in (times, neural, projection)]
        actual, evidence = anchored_excursion_path(times, neural, projection, duration)
        expected, selected = simple_oracle(times, neural, projection, duration)
        assert actual.tolist() == expected
        assert evidence["selected_run_indices"] == selected
        assert_structure(times, original, actual, evidence)
        for before, after in zip(saved, (times, neural, projection)):
            np.testing.assert_array_equal(before, after)
        json.dumps(evidence, allow_nan=False)


def test_two_excursions_sharing_an_anchor_are_removed_together():
    original = [0, 1, 0, 2, 0]
    projection = projection_rows([[1, 0, 0], [2, 0, 0], [1, 0, 0], [2, 0, 0], [1, 0, 0]])
    actual, evidence = anchored_excursion_path(np.arange(5), scores_for(original), projection, 5)
    assert actual.tolist() == [0] * 5
    assert evidence["selected_run_indices"] == [1, 3]
    assert_structure(np.arange(5), original, actual, evidence)


def test_exact_anchor_argmax_prevents_adjacent_epsilon_candidates():
    original = [0, 1, 0, 1]
    projection = projection_rows([[0.0, x * EPS] for x in (.75, -.75, .75, -.75)])
    actual, evidence = anchored_excursion_path(np.arange(4), scores_for(original), projection, 4)
    assert [row["inner_below_both"] for row in evidence["aba_rows"]] == [True, True]
    assert [row["anchors_agree"] for row in evidence["aba_rows"]] == [False, False]
    assert evidence["selected_run_indices"] == []
    assert actual.tolist() == original


def test_no_recursive_pass_after_original_middle_deletion():
    original = [0, 1, 2, 1, 0]
    projection = projection_rows([[1, 0, 0], [0, 1, 0], [100, 2, 0], [0, 1, 0], [1, 0, 0]])
    actual, evidence = anchored_excursion_path(np.arange(5), scores_for(original), projection, 5)
    assert actual.tolist() == [0, 1, 1, 1, 0]
    assert evidence["selected_run_indices"] == [2]
    assert len(evidence["aba_rows"]) == 1
    second, _ = anchored_excursion_path(np.arange(5), scores_for(actual), projection, 5)
    assert second.tolist() == [0] * 5


def test_run_projection_uses_duration_weights_and_last_cell_end():
    times = np.array([.2, 1.2, 2.1, 2.2])
    projection = projection_rows([[.25, 0], [0, 1], [2, 0], [.25, 0]])
    actual, evidence = anchored_excursion_path(times, scores_for([0, 1, 1, 0]), projection, 3.2)
    middle = evidence["runs"][1]
    assert (middle["event_start"], middle["event_end_exclusive"], middle["event_count"]) == (1, 3, 2)
    np.testing.assert_allclose(middle["projection_mean"][:2], [.2, .9], atol=1e-14, rtol=0)
    assert evidence["runs"][-1]["end"] == 3.2
    assert evidence["aba_rows"][0]["middle_margin"] == pytest.approx(.7)
    assert actual.tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize("gap,selected", [(0.0, False), (EPS / 2, False), (EPS, False),
                                           (np.nextafter(EPS, np.inf), True), (2 * EPS, True)])
def test_strict_epsilon_boundary_and_exact_tied_anchor_order(gap, selected):
    projection = projection_rows([[0, 0], [gap, 0], [0, 0]])
    actual, evidence = anchored_excursion_path([0, 1, 2], scores_for([0, 1, 0]), projection, 3)
    assert evidence["aba_rows"][0]["selected"] == selected
    assert actual.tolist() == ([0, 0, 0] if selected else [0, 1, 0])
    wrong_tie, wrong_evidence = anchored_excursion_path([0, 1, 2], scores_for([1, 0, 1]), projection, 3)
    assert not wrong_evidence["aba_rows"][0]["anchors_agree"]
    assert wrong_tie.tolist() == [1, 0, 1]


def test_neural_ties_use_existing_lowest_label_order():
    neural = np.zeros((1, 24))
    neural[0, [3, 9]] = 1.0
    actual, evidence = anchored_excursion_path([.1], neural, np.zeros((1, 24)), 1)
    assert actual.tolist() == [3]
    assert evidence["runs"][0]["label"] == LABELS[3]


def test_empty_events_and_prefix_keep_existing_interval_semantics():
    empty, evidence = anchored_excursion_path([], np.empty((0, 24)), np.empty((0, 24)), 3)
    assert empty.shape == (0,) and np.issubdtype(empty.dtype, np.integer)
    assert evidence["runs"] == evidence["aba_rows"] == evidence["selected_run_indices"] == []
    assert path_intervals([], empty, 3) == [(0.0, 3.0, "N")]
    times = [.4, 1, 2]
    actual, _ = anchored_excursion_path(times, scores_for([0, 1, 0]), projection_rows([[1, 0], [2, 0], [1, 0]]), 3)
    assert path_intervals(times, actual, 3) == [(0.0, .4, "N"), (.4, 3.0, LABELS[0])]


def test_observable_rule_can_remove_a_correct_real_excursion():
    times = [0, 1, 2]
    original = np.array([0, 1, 0])
    reference = path_intervals(times, original, 3)
    templates = chord_templates()
    anchor = templates[0] + .2 * templates[1]
    anchor /= np.linalg.norm(anchor)
    features = {"times": [.5, 1.5, 2.5], "chroma": np.column_stack([anchor, templates[0], anchor]), "duration": 3}
    projection = projection_cells(features, times)
    actual, evidence = anchored_excursion_path(times, scores_for(original), projection, 3)
    before = evaluate_intervals(reference, reference, 3)
    after = evaluate_intervals(reference, path_intervals(times, actual, 3), 3)
    assert evidence["selected_run_indices"] == [1]
    assert before["change_matches"] == 2 and after["change_matches"] == 0
    assert before["duration_accuracy"] == 1.0 and after["duration_accuracy"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("times,neural,projection,duration", [
    ([[.1]], np.zeros((1, 24)), np.zeros((1, 24)), 1),
    ([.1], np.zeros(24), np.zeros(24), 1),
    ([.1], np.zeros((1, 23)), np.zeros((1, 23)), 1),
    ([.1], np.zeros((1, 24)), np.zeros((2, 24)), 1),
    ([], np.zeros((0, 0)), np.zeros((0, 0)), 1),
    ([.1, .1], np.zeros((2, 24)), np.zeros((2, 24)), 1),
    ([.2, .1], np.zeros((2, 24)), np.zeros((2, 24)), 1),
    ([-.1], np.zeros((1, 24)), np.zeros((1, 24)), 1),
    ([1.0], np.zeros((1, 24)), np.zeros((1, 24)), 1),
    ([], np.zeros((0, 24)), np.zeros((0, 24)), 0),
    ([.1], np.zeros((1, 24)), np.zeros((1, 24)), [1]),
    ([.1j], np.zeros((1, 24)), np.zeros((1, 24)), 1),
])
def test_rejects_invalid_dimensions_times_and_duration(times, neural, projection, duration):
    with pytest.raises(ValueError):
        anchored_excursion_path(times, neural, projection, duration)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["times", "neural_scores", "projection_scores", "duration"])
def test_rejects_nonfinite_input(bad, field):
    inputs = {"times": [.1], "neural_scores": np.zeros((1, 24)), "projection_scores": np.zeros((1, 24)), "duration": 1.0}
    if field == "duration":
        inputs[field] = bad
    elif field == "times":
        inputs[field][0] = bad
    else:
        inputs[field][0, 0] = bad
    with pytest.raises(ValueError):
        anchored_excursion_path(**inputs)
