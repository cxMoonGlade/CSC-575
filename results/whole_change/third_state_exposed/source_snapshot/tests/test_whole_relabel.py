"""Check fixed eligibility, retained times and label-correction limitations."""
import itertools
import json
import math

import numpy as np
import pytest

from chordrec.complement_decode import path_intervals, projection_cells
from chordrec.model import LABELS, chord_templates
from chordrec.whole_decode import EPS, anchored_excursion_path
from chordrec.whole_relabel import full_state_excursion_path


def neural_for(path):
    scores = np.zeros((len(path), 24))
    scores[np.arange(len(path)), path] = 1.0
    return scores


def projection_rows(values):
    values = np.asarray(values, dtype=float)
    result = np.full((len(values), 24), -10.0)
    result[:, :values.shape[1]] = values
    return result


def triples(times, path):
    return {(float(times[i]), int(path[i - 1]), int(path[i])) for i in range(1, len(path))
            if path[i] != path[i - 1]}


def scalar_oracle(times, neural, projection, duration, action):
    """Independently average scalar scores and apply the stated run rule."""
    original = [max(range(24), key=lambda c: neural[i, c]) for i in range(len(times))]
    groups = [list(g) for _, g in itertools.groupby(range(len(times)), key=lambda i: original[i])]
    ends = list(times[1:]) + [duration]
    means = [[math.fsum(float(projection[j, c]) * (ends[j] - times[j]) for j in group)
              / math.fsum(ends[j] - times[j] for j in group) for c in range(24)] for group in groups]
    tops = [max(range(24), key=lambda c: mean[c]) for mean in means]
    output, eligible, deleted, relabelled, vetoed = list(original), [], [], [], []
    for i in range(1, len(groups) - 1):
        a, b, right = [original[groups[j][0]] for j in (i - 1, i, i + 1)]
        if a != right or tops[i - 1] != a or tops[i + 1] != a:
            continue
        x = [means[j][b] - means[j][a] for j in (i - 1, i, i + 1)]
        if not x[1] < min(x[0], x[2]) - 1e-12:
            continue
        eligible.append(i)
        c = tops[i]
        if c == a:
            deleted.append(i)
        elif action == "relabel":
            relabelled.append(i)
        else:
            vetoed.append(i)
            c = b
        for event in groups[i]:
            output[event] = c
    return output, eligible, deleted, relabelled, vetoed


def assert_structure(times, original, edited, evidence):
    old_edges, new_edges = triples(times, original), triples(times, edited)
    old_times, new_times = {e[0] for e in old_edges}, {e[0] for e in new_edges}
    deleted = evidence["deleted_run_indices"]
    expected_removed = {evidence["runs"][i][key] for i in deleted for key in ("start", "end")}
    assert new_times <= old_times
    assert old_times - new_times == expected_removed
    assert len(old_times - new_times) == 2 * len(deleted)
    eligible = evidence["eligible_run_indices"]
    assert not any(a + 1 == b for a, b in zip(eligible, eligible[1:]))
    for i in eligible:
        for j in (i - 1, i + 1):
            anchor = evidence["runs"][j]
            lo, hi = anchor["event_start"], anchor["event_end_exclusive"]
            assert list(edited[lo:hi]) == list(original[lo:hi])
    if len(original):
        assert edited[0] == original[0] and edited[-1] == original[-1]
    if evidence["action"] == "veto_only":
        assert new_edges <= old_edges
    assert "selected_run_indices" not in evidence
    assert all("selected" not in row for row in evidence["aba_rows"])
    for row in evidence["aba_rows"]:
        assert sum(row[k] for k in ("deleted", "relabelled", "vetoed")) == int(row["eligible"])
        if row["eligible"]:
            assert row["middle_projection_top1_state"] != row["b_state"]


def check_both(times, neural, projection, duration):
    original = np.argmax(neural, axis=1)
    _, fixed = anchored_excursion_path(times, neural, projection, duration)
    outputs = []
    for action in ("relabel", "veto_only"):
        actual, evidence = full_state_excursion_path(times, neural, projection, duration, action=action)
        expected = scalar_oracle(times, neural, projection, duration, action)
        assert actual.tolist() == expected[0]
        for field, value in zip(("eligible_run_indices", "deleted_run_indices", "relabelled_run_indices", "vetoed_run_indices"), expected[1:]):
            assert evidence[field] == value
        assert evidence["eligible_run_indices"] == fixed["selected_run_indices"]
        assert evidence["runs"] == fixed["runs"]
        for old, new in zip(fixed["aba_rows"], evidence["aba_rows"]):
            assert {k: v for k, v in old.items() if k != "selected"} == {k: new[k] for k in old if k != "selected"}
        assert_structure(times, original, actual, evidence)
        json.dumps(evidence, allow_nan=False)
        outputs.append((actual, evidence))
    assert {e[0] for e in triples(times, outputs[0][0])} == {e[0] for e in triples(times, outputs[1][0])}
    return outputs


def test_exhaustive_small_paths_follow_independent_oracle_and_preserve_time_subset():
    values = ([.5, .5, 0], [1, 0, 0], [1, 0, 2], [0, 1, 2])
    for n in range(1, 5):
        weights = np.array([.125, .25, .5, .125])[:n]
        times = .125 + np.r_[0.0, np.cumsum(weights[:-1])]
        duration = float(times[-1] + weights[-1])
        for original in itertools.product(range(2), repeat=n):
            for rows in itertools.product(values, repeat=n):
                check_both(times, neural_for(original), projection_rows(rows), duration)


def test_random_repeated_events_preserve_inputs_and_original_eligibility():
    rng = np.random.default_rng(6122026)
    for _ in range(200):
        n = int(rng.integers(1, 25))
        times = np.cumsum(rng.uniform(.03, 2, n))
        duration = float(times[-1] + rng.uniform(.03, 2))
        neural = neural_for(rng.integers(0, 4, n)) + rng.uniform(0, .2, (n, 24))
        projection = projection_rows(rng.normal(size=(n, 4)))
        saved = [a.copy() for a in (times, neural, projection)]
        check_both(times, neural, projection, duration)
        for before, after in zip(saved, (times, neural, projection)):
            np.testing.assert_array_equal(before, after)


def test_shared_anchor_supports_simultaneous_deletion_and_third_state_relabel():
    original = [0, 1, 0, 1, 0]
    projection = projection_rows([[1, .5, 0], [1, 0, 0], [1, .5, 0], [1, 0, 2], [1, .5, 0]])
    (relabel, first), (veto, second) = check_both(np.arange(5), neural_for(original), projection, 5)
    assert first["eligible_run_indices"] == second["eligible_run_indices"] == [1, 3]
    assert first["deleted_run_indices"] == second["deleted_run_indices"] == [1]
    assert first["relabelled_run_indices"] == second["vetoed_run_indices"] == [3]
    assert relabel.tolist() == [0, 0, 0, 2, 0]
    assert veto.tolist() == [0, 0, 0, 1, 0]
    assert not triples(np.arange(5), relabel) <= triples(np.arange(5), original)


def legal_projection(third):
    templates = chord_templates()
    anchor = templates[0] + (.8 if third else .2) * templates[1]
    anchor /= np.linalg.norm(anchor)
    middle = templates[7] if third else templates[0]
    features = {"times": [.5, 1.5, 2.5], "chroma": np.column_stack([anchor, middle, anchor]), "duration": 3}
    return projection_cells(features, [0, 1, 2])


def test_third_state_can_correct_wrong_middle_label_without_removing_true_times():
    original, reference = [0, 1, 0], [0, 7, 0]
    (edited, evidence), (veto, _) = check_both([0, 1, 2], neural_for(original), legal_projection(True), 3)
    assert evidence["relabelled_run_indices"] == [1]
    assert edited.tolist() == reference
    assert veto.tolist() == original
    assert {e[0] for e in triples([0, 1, 2], reference)} == {e[0] for e in triples([0, 1, 2], edited)}


def test_legal_scores_can_relabel_a_correct_middle_and_create_wrong_label_transitions():
    reference = [0, 1, 0]
    (edited, evidence), (veto, _) = check_both([0, 1, 2], neural_for(reference), legal_projection(True), 3)
    assert evidence["relabelled_run_indices"] == [1]
    assert edited.tolist() == [0, 7, 0]
    assert triples([0, 1, 2], edited).isdisjoint(triples([0, 1, 2], reference))
    assert veto.tolist() == reference


def test_legal_scores_can_still_delete_both_true_boundaries():
    reference = [0, 1, 0]
    for edited, evidence in check_both([0, 1, 2], neural_for(reference), legal_projection(False), 3):
        assert evidence["deleted_run_indices"] == [1]
        assert edited.tolist() == [0, 0, 0]
        assert triples([0, 1, 2], reference) and not triples([0, 1, 2], edited)


@pytest.mark.parametrize("gap,eligible", [(0.0, False), (EPS / 2, False), (EPS, False),
                                          (np.nextafter(EPS, np.inf), True), (2 * EPS, True)])
def test_original_strict_epsilon_is_unchanged(gap, eligible):
    for _, evidence in check_both([0, 1, 2], neural_for([0, 1, 0]), projection_rows([[0, 0], [gap, 0], [0, 0]]), 3):
        assert evidence["aba_rows"][0]["eligible"] == eligible


@pytest.mark.parametrize("middle,expected", [([1, 0, 1], 0), ([1, 0, 2, 2], 2)])
def test_middle_argmax_uses_existing_lowest_index_ties(middle, expected):
    width = len(middle)
    anchor = [1, .5] + [0] * (width - 2)
    (edited, evidence), _ = check_both([0, 1, 2], neural_for([0, 1, 0]), projection_rows([anchor, middle, anchor]), 3)
    assert evidence["aba_rows"][0]["middle_projection_top1_state"] == expected
    assert edited[1] == expected


def test_empty_events_and_initial_n_keep_existing_semantics():
    for action in ("relabel", "veto_only"):
        path, evidence = full_state_excursion_path([], np.empty((0, 24)), np.empty((0, 24)), 3, action=action)
        assert path.shape == (0,) and path.dtype.kind in "iu"
        assert evidence["runs"] == evidence["aba_rows"] == evidence["eligible_run_indices"] == []
        assert path_intervals([], path, 3) == [(0.0, 3.0, "N")]
    for path, _ in check_both([.25, 1, 2], neural_for([0, 1, 0]), projection_rows([[1, .5], [1, 0], [1, .5]]), 3):
        assert path_intervals([.25, 1, 2], path, 3) == [(0.0, .25, "N"), (.25, 3.0, LABELS[0])]


@pytest.mark.parametrize("action", ["unknown", "", None])
def test_rejects_unknown_action(action):
    with pytest.raises(ValueError, match="action"):
        full_state_excursion_path([], np.empty((0, 24)), np.empty((0, 24)), 3, action=action)


@pytest.mark.parametrize("action", ["relabel", "veto_only"])
def test_inherits_original_time_shape_and_finite_input_validation(action):
    invalid = [([0, 0], np.zeros((2, 24)), np.zeros((2, 24)), 3),
               ([0], np.zeros((1, 23)), np.zeros((1, 23)), 3),
               ([0], np.zeros((1, 24)), np.full((1, 24), np.nan), 3),
               ([], np.zeros((0, 24)), np.zeros((0, 24)), 0)]
    for args in invalid:
        with pytest.raises(ValueError):
            full_state_excursion_path(*args, action=action)
