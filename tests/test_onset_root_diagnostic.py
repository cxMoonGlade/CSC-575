import numpy as np
import pytest

from chordrec.onset_root_diagnostic import forced_path_contrast, frame_edges, gap_summary, intersect_spans, interval_weights


def test_overlap_uses_partial_frame_duration_and_disjoint_spans():
    edges = np.array([0, 1, 2, 3], dtype=float)
    weights = interval_weights(edges, [(0.5, 1.5), (2.25, 2.5)])
    np.testing.assert_allclose(weights, [0.5, 0.5, 0.25])
    assert weights.sum() == pytest.approx(1.25)


def test_intersection_handles_gaps_without_joining_them():
    assert intersect_spans([(0, 1), (2, 3)], [(0.5, 2.5)]) == [(0.5, 1), (2, 2.5)]
    with pytest.raises(ValueError, match="ordered, disjoint"):
        interval_weights([0, 1, 2], [(0, 1.5), (1, 2)])


def test_gap_mean_and_sign_durations_use_time_weights():
    result = gap_summary(np.array([1, -1, 0]), np.array([0.1, 0.9, 0.5]))
    assert result["mean_gap"] == pytest.approx(-0.8 / 1.5)
    assert result["e_above_b_seconds"] == pytest.approx(0.1)
    assert result["b_above_e_seconds"] == pytest.approx(0.9)
    assert result["tie_seconds"] == pytest.approx(0.5)
    assert gap_summary([1], [0])["mean_gap"] is None


def test_frame_cells_include_edges_and_reject_invalid_times():
    np.testing.assert_allclose(frame_edges([0, 1, 2], 2.25), [0, 0.5, 1.5, 2.25])
    with pytest.raises(ValueError, match="positive duration"):
        frame_edges([0, 0], 1)


def test_forced_path_uses_actual_neighbours_and_switch_count():
    emissions = np.array([[1, 3, 4, 1], [2, 2, 2, 2]], dtype=float)
    result = forced_path_contrast(emissions, [0, 1, 1, 1], [1, 2], 0, 8)
    assert result["emission_gain"] == 3
    assert result["extra_switches"] == 0
    assert result["objective_delta"] == 3
    result = forced_path_contrast(emissions, [1, 1, 1, 1], [1, 2], 0, 8)
    assert result["extra_switches"] == 2
    assert result["objective_delta"] == -13
