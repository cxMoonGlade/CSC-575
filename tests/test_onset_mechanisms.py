import numpy as np
import pytest

from chordrec.model import chord_templates
from chordrec.onset_mechanisms import move_boundaries, predict_segments, segment_evidence
from chordrec.strum_hybrid import event_emissions


CONFIG = {"sample_rate": 4, "hop_length": 1, "silence_db": -45}


def features():
    templates = chord_templates()
    return {"times": np.array([0, .25, .5, .75]),
            "chroma": np.array([templates[0], templates[0], templates[7], templates[0]]).T,
            "rms": np.ones(4), "duration": 1.0}


def test_pooling_can_change_label_on_an_identical_partition():
    evidence = segment_evidence(features(), [0], CONFIG)
    assert predict_segments(evidence, "midpoint", 0) == [(0.0, 1.0, "G:maj")]
    assert predict_segments(evidence, "mean", 0) == [(0.0, 1.0, "C:maj")]
    assert predict_segments(evidence, "normalized", 0) == [(0.0, 1.0, "C:maj")]


def test_normalization_scales_scores_and_reproduces_previous_emissions():
    data = features()
    evidence = segment_evidence(data, [0, .3, .8], CONFIG)
    linear = evidence["emissions"]["mean"][:24]
    normalized = evidence["emissions"]["normalized"][:24]
    np.testing.assert_allclose(normalized * evidence["mean_norms"], linear, atol=1e-14)
    starts, ends, previous = event_emissions(data, [0, .3, .8], CONFIG)
    np.testing.assert_array_equal(evidence["starts"], starts)
    np.testing.assert_array_equal(evidence["ends"], ends)
    np.testing.assert_allclose(evidence["emissions"]["normalized"], previous, atol=1e-14)


def test_all_segment_modes_use_the_same_silence_gate():
    data = features()
    data["rms"][:] = 0
    evidence = segment_evidence(data, [0, .3], CONFIG)
    for mode in evidence["emissions"]:
        assert predict_segments(evidence, mode, 8) == [(0.0, 1.0, "N")]


def test_boundary_movement_keeps_labels_order_and_n_transitions():
    intervals = [(0, .2, "N"), (.2, 1, "C:maj"), (1, 1.2, "G:maj"), (1.2, 2, "D:maj")]
    moved, log = move_boundaries(intervals, onsets=[.19, .99, 1.1, 1.21], radius=.3)
    assert [r[2] for r in moved] == [r[2] for r in intervals]
    assert moved[0] == intervals[0]
    assert all(b > a for a, b, _ in moved)
    assert [r[1] for r in moved] == pytest.approx([.2, .99, 1.21, 2])
    assert [r["boundary_id"] for r in log] == [1, 2, 3]
    no_match, _ = move_boundaries(intervals, onsets=[], radius=.3)
    assert no_match == intervals


def test_shared_cell_endpoint_cannot_collapse_a_chord():
    intervals = [(0, 1, "C:maj"), (1, 1.2, "G:maj"), (1.2, 2, "D:maj")]
    unchanged, _ = move_boundaries(intervals, onsets=[1.1], radius=.3)
    assert unchanged == intervals
    shifted, _ = move_boundaries(intervals, shift=.3)
    assert all(b > a for a, b, _ in shifted)
    assert [r[2] for r in shifted] == [r[2] for r in intervals]


def test_empty_onsets_leave_no_chord_prediction():
    evidence = segment_evidence(features(), [], CONFIG)
    assert predict_segments(evidence, "mean", 8) == [(0, 1, "N")]
