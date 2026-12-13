import json

import pytest

from chordrec.strum_metrics import evaluate_intervals, pair_complementarity


def test_exact_duration_partition_includes_missing_and_n():
    ref = [(0, 1, "C:maj"), (1, 2, "C:min"), (2, 3, "N"), (3, 4, "X")]
    pred = [(0, 0.2, "C:maj"), (0.2, 0.6, "C:min"), (0.6, 0.8, "N"),
            (1, 1.5, "G:maj"), (1.5, 2, "C:min"), (2, 4, "C:maj")]
    result = evaluate_intervals(ref, pred, 4)
    assert result["scoreable_seconds"] == 2
    assert result["coverage"] == 0.5
    assert result["correct_seconds"] == pytest.approx(0.7)
    assert result["same_root_wrong_quality_seconds"] == pytest.approx(0.4)
    assert result["chord_to_n_seconds"] == pytest.approx(0.2)
    assert result["missing_or_unsupported_seconds"] == pytest.approx(0.2)
    assert result["other_root_seconds"] == pytest.approx(0.5)
    assert result["root_accuracy"] == pytest.approx(1.1 / 2)
    assert result["duration_accuracy"] == pytest.approx(0.35)
    json.dumps(result, allow_nan=False)


def test_repeated_reference_events_and_enharmonic_labels_are_merged():
    ref = [(0, 0.5, "Db:maj"), (0.5, 1, "C#:maj"), (1, 2, "D:min")]
    pred = [(0, 1.04, "C#:maj"), (1.04, 2, "D:min")]
    result = evaluate_intervals(ref, pred, 2)
    assert result["change_reference_count"] == 1
    assert result["change_matches"] == 1
    assert result["change_timing_errors_seconds"] == pytest.approx([0.04])
    assert result["stable_seconds"] == pytest.approx(1.6)
    assert result["stable_switches"] == 0


def test_labelled_changes_require_correct_ordered_labels():
    ref = [(0, 1, "C:maj"), (1, 2, "G:maj")]
    pred = [(0, 1, "G:maj"), (1, 2, "C:maj")]
    result = evaluate_intervals(ref, pred, 2)
    assert result["boundary_matches"] == 1
    assert result["change_matches"] == 0
    assert result["change_misses"] == 1
    assert result["change_unmatched_predictions"] == 1
    assert result["change_mae_seconds"] is None


def test_one_prediction_change_cannot_match_two_references():
    ref = [(0, 1, "C:maj"), (1, 1.04, "G:maj"),
           (1.04, 1.08, "C:maj"), (1.08, 2, "G:maj")]
    pred = [(0, 1.07, "C:maj"), (1.07, 2, "G:maj")]
    result = evaluate_intervals(ref, pred, 2)
    assert result["change_matches"] == 1
    assert result["change_pairs"][0]["reference_time"] == 1.08
    assert result["change_mae_seconds"] == pytest.approx(0.01)


def test_label_matching_does_not_assume_global_time_order_when_labels_differ():
    ref = [(0, 1, "C:maj"), (1, 1.05, "G:maj"), (1.05, 2, "D:maj")]
    pred = [(0, 0.99, "G:maj"), (0.99, 1, "D:maj"),
            (1, 1.01, "C:maj"), (1.01, 2, "G:maj")]
    result = evaluate_intervals(ref, pred, 2)
    assert result["change_matches"] == 2
    assert result["change_timing_errors_seconds"] == pytest.approx([0.01, -0.06])
    assert result["change_unmatched_predictions"] == 1


def test_gap_edges_and_matches_across_gaps_are_excluded():
    ref = [(0, 0.4, "C:maj"), (0.4, 0.5, "G:maj"),
           (0.55, 0.6, "C:maj"), (0.6, 1, "G:maj")]
    pred = [(0, 0.57, "C:maj"), (0.57, 1, "G:maj")]
    result = evaluate_intervals(ref, pred, 1, tolerance=0.2)
    assert result["change_matches"] == 1
    assert result["change_pairs"][0]["reference_time"] == 0.6
    assert result["stable_seconds"] == pytest.approx(0.4)
    gap_pred = [(0, 0.525, "C:maj"), (0.525, 1, "G:maj")]
    assert evaluate_intervals(ref, gap_pred, 1)["change_predicted_count"] == 0


def test_reference_n_breaks_the_scoreable_span():
    ref = [(0, 0.5, "C:maj"), (0.5, 0.6, "N"), (0.6, 1, "G:maj")]
    pred = [(0, 0.6, "C:maj"), (0.6, 1, "G:maj")]
    result = evaluate_intervals(ref, pred, 1)
    assert result["duration_accuracy"] == 1
    assert result["change_reference_count"] == 0
    assert result["change_predicted_count"] == 0


def test_stable_rate_uses_retained_constant_label_time_and_counts_n():
    ref = [(0, 1, "C:maj"), (1, 2, "G:maj")]
    pred = [(0, 0.05, "C:maj"), (0.05, 0.5, "D:maj"),
            (0.5, 0.7, "N"), (0.7, 0.95, "C:maj"), (0.95, 2, "G:maj")]
    result = evaluate_intervals(ref, pred, 2)
    assert result["stable_seconds"] == pytest.approx(1.6)
    assert result["stable_switch_times"] == [0.5, 0.7]
    assert result["stable_switches_per_minute"] == pytest.approx(75)
    assert result["change_matches"] == 1
    assert result["change_unmatched_predictions"] == 3


def test_wrong_constant_label_has_no_switches_but_zero_accuracy():
    result = evaluate_intervals([(0, 1, "C:maj")], [(0, 1, "D:maj")], 1)
    assert result["stable_switches"] == 0
    assert result["duration_accuracy"] == 0
    assert result["root_accuracy"] == 0


def test_empty_reference_and_empty_prediction_have_explicit_denominators():
    empty_ref = evaluate_intervals([], [(0, 1, "C:maj")], 1)
    assert empty_ref["scoreable_seconds"] == 0
    assert empty_ref["duration_accuracy"] is None
    assert empty_ref["stable_switches_per_minute"] is None
    assert empty_ref["change_recall"] == 0
    empty_pred = evaluate_intervals([(0, 1, "C:maj")], [], 1)
    assert empty_pred["duration_accuracy"] == 0
    assert empty_pred["missing_or_unsupported_seconds"] == 1


def test_pair_complementarity_uses_exact_common_duration_mask():
    ref = [(0, 9, "C:maj"), (9, 10, "G:maj"), (10, 11, "N")]
    a = [(0, 8, "C:maj"), (8, 10, "D:maj")]
    b = [(0, 7, "C:maj"), (7, 8, "D:maj"), (8, 9, "C:maj"), (9, 11, "G:maj")]
    result = pair_complementarity(ref, a, b, 11)
    assert result["scoreable_seconds"] == 10
    assert result["both_correct_seconds"] == 7
    assert result["only_a_correct_seconds"] == 1
    assert result["only_b_correct_seconds"] == 2
    assert result["both_wrong_seconds"] == 0
    assert result["a_accuracy"] == 0.8
    assert result["b_accuracy"] == 0.9
    assert result["reference_selected_accuracy"] == 1
    assert result["reference_selection_gain_over_best_seconds"] == 1
    assert result["disagreement_seconds"] == 3


def test_pair_missing_and_shared_errors_are_not_complementary_successes():
    result = pair_complementarity([(0, 1, "C:maj")], [], [(0, 1, "N")], 1)
    assert result["both_wrong_seconds"] == 1
    assert result["reference_selected_accuracy"] == 0
    assert result["disagreement_seconds"] == 1
    assert pair_complementarity([], [], [], 1)["reference_selected_accuracy"] is None


def test_error_regions_are_disjoint_when_strum_and_change_windows_overlap():
    ref = [(0, 1, "C:maj"), (1, 2, "G:maj")]
    result = evaluate_intervals(ref, [(0, 2, "C:maj")], 2, repeated_strum_times=[0.5, 0.95])
    regions = result["strum_regions"]
    assert regions["near_change"]["scoreable_seconds"] == pytest.approx(0.2)
    assert regions["near_repeated_strum"]["scoreable_seconds"] == pytest.approx(0.25)
    assert regions["remaining"]["scoreable_seconds"] == pytest.approx(1.55)
    assert sum(r["scoreable_seconds"] for r in regions.values()) == pytest.approx(2)
    assert sum(r["error_seconds"] for r in regions.values()) == pytest.approx(1)


@pytest.mark.parametrize("kwargs", [{"duration": 0}, {"duration": float("nan")},
                                     {"duration": 1, "tolerance": -0.1},
                                     {"duration": 1, "stable_margin": float("inf")}])
def test_invalid_settings_fail(kwargs):
    with pytest.raises(ValueError):
        evaluate_intervals([], [], **kwargs)


def test_overlaps_and_invalid_strum_times_fail():
    with pytest.raises(ValueError):
        evaluate_intervals([(0, 0.7, "C:maj"), (0.6, 1, "G:maj")], [], 1)
    with pytest.raises(ValueError):
        evaluate_intervals([], [], 1, repeated_strum_times=[1.1])
