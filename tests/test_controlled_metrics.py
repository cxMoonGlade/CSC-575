import json

import numpy as np
import pytest

from chordrec.controlled_metrics import frame_statistics, transition_statistics
from chordrec.model import LABELS, chord_templates


def _indices(*labels):
    return np.array([LABELS.index(label) for label in labels], dtype=np.int64)


def _row(rows, decoder="raw", quality="maj", region="all"):
    return next(row for row in rows if (
        row["decoder"], row["reference_quality"], row["region"]
    ) == (decoder, quality, region))


def test_frame_cells_split_at_reference_and_interior_boundaries():
    rows = frame_statistics(
        [0.0, 1.0, 2.0], np.ones((12, 3)),
        {"raw": _indices("C:maj", "C:maj", "C:min")},
        [(0.0, 0.8, "C:maj"), (0.8, 2.4, "C:min")], 2.4,
        interior_margin=0.2,
    )
    assert len(rows) == 4
    major, minor = _row(rows), _row(rows, quality="min")
    assert major["scoreable_seconds"] == pytest.approx(0.8)
    assert major["correct_seconds"] == pytest.approx(0.8)
    assert minor["scoreable_seconds"] == pytest.approx(1.6)
    assert minor["correct_seconds"] == pytest.approx(0.9)
    assert minor["same_root_wrong_quality_seconds"] == pytest.approx(0.7)
    assert _row(rows, region="interior")["scoreable_seconds"] == pytest.approx(0.4)
    interior = _row(rows, quality="min", region="interior")
    assert interior["scoreable_seconds"] == pytest.approx(1.2)
    assert interior["correct_seconds"] == pytest.approx(0.7)
    assert interior["same_root_wrong_quality_seconds"] == pytest.approx(0.5)


def test_error_categories_partition_scored_duration_and_include_n():
    reference = [(0, 1, "C:maj"), (1, 2, "C:min"), (2, 3, "G:maj")]
    correct = _indices("C:maj", "C:min", "G:maj")
    predictions = {
        "perfect": correct,
        "swap": _indices("C:min", "C:maj", "G:min"),
        "other": _indices("D:maj", "D:min", "D:maj"),
        "silence": _indices("N", "N", "N"),
    }
    rows = frame_statistics([0.5, 1.5, 2.5], chord_templates()[correct].T,
                            predictions, reference, 3, interior_margin=0)
    for quality, seconds in (("maj", 2.0), ("min", 1.0)):
        perfect = _row(rows, "perfect", quality)
        assert perfect["correct_seconds"] == seconds
        assert perfect["margin_sum"] == pytest.approx(seconds / 3)
        assert perfect["positive_margin_seconds"] == seconds
        assert _row(rows, "swap", quality)["same_root_wrong_quality_seconds"] == seconds
        assert _row(rows, "other", quality)["other_root_seconds"] == seconds
        silence = _row(rows, "silence", quality)
        assert silence["chord_to_n_seconds"] == seconds
        assert silence["root_error_seconds"] == seconds
        assert silence["other_root_seconds"] == 0
    for row in rows:
        assert sum(row[key] for key in (
            "correct_seconds", "other_root_seconds", "same_root_wrong_quality_seconds", "chord_to_n_seconds",
        )) == pytest.approx(row["scoreable_seconds"])


@pytest.mark.parametrize("third_strength", [1.0, 0.5, 0.25])
def test_cm7_maximizer_membership_does_not_override_argmax_error(third_strength):
    chroma = np.zeros((12, 1))
    chroma[[0, 3, 7, 10], 0] = [1.0, third_strength, 1.0, 1.0]
    argmax = np.argmax(chord_templates() @ chroma, axis=0)
    assert LABELS[int(argmax[0])] == "D#:maj"
    row = _row(frame_statistics(
        [0.5], chroma, {"raw": argmax}, [(0, 1, "C:min")], 1,
    ), quality="min")
    assert row["top_tie_seconds"] == 1
    assert row["reference_in_maximizers_seconds"] == 1
    assert row["correct_seconds"] == 0
    assert row["other_root_seconds"] == 1
    assert row["positive_margin_seconds"] == 1
    assert row["quality_tie_seconds"] == 0
    assert row["margin_sum"] == pytest.approx(third_strength / np.sqrt(3 * (3 + third_strength**2)))


def test_quality_margin_sign_tolerance_and_zero_features():
    chroma = np.zeros((12, 3))
    chroma[[0, 3, 7], 0] = 1
    chroma[[0, 3, 4, 7], 1] = [1, 1, 1 + 1e-13, 1]
    rows = frame_statistics([0.5, 1.5, 2.5], chroma,
                            {"raw": _indices("C:min", "C:maj", "N")},
                            [(0, 3, "C:maj")], 3, interior_margin=0)
    row = _row(rows)
    assert row["negative_margin_seconds"] == 1
    assert row["quality_tie_seconds"] == 2
    assert row["positive_margin_seconds"] == 0
    assert row["margin_sum"] == pytest.approx(-1 / 3)
    assert row["top_tie_seconds"] == 2
    json.dumps(rows, allow_nan=False)


def test_gaps_and_empty_interiors_do_not_add_duration():
    rows = frame_statistics([0.25, 0.75], np.ones((12, 2)),
                            {"raw": _indices("C:maj", "C:maj")},
                            [(0.1, 0.2, "C:maj"), (0.8, 0.9, "C:maj")], 1,
                            interior_margin=0.2)
    assert _row(rows)["scoreable_seconds"] == pytest.approx(0.2)
    assert _row(rows, region="interior")["scoreable_seconds"] == 0
    assert _row(rows, quality="min")["scoreable_seconds"] == 0
    json.dumps(rows, allow_nan=False)


def test_chroma_scaling_preserves_finite_scores():
    reference = [(0, 1, "C:maj")]
    chroma = chord_templates()[0, :, None]
    original = frame_statistics([0.5], chroma, {"raw": _indices("C:maj")}, reference, 1)
    scaled = frame_statistics([0.5], chroma * 1e300, {"raw": _indices("C:maj")}, reference, 1)
    assert _row(scaled)["margin_sum"] == pytest.approx(_row(original)["margin_sum"])
    json.dumps(scaled, allow_nan=False)


def test_subthreshold_chroma_is_zeroed_as_in_decoder():
    chroma = chord_templates()[0, :, None] * 1e-13
    row = _row(frame_statistics([0.5], chroma, {"raw": _indices("C:maj")},
                                [(0, 1, "C:maj")], 1))
    assert row["margin_sum"] == 0
    assert row["quality_tie_seconds"] == 1
    assert row["top_tie_seconds"] == 1


def test_transition_types_count_exact_ordered_labels():
    reference = [(0, 1, "C:maj"), (1, 2, "C:min"), (2, 3, "G:min"), (3, 4, "G:maj")]
    result = transition_statistics([0.5, 1.5, 2.5, 3.5],
                                   _indices("C:maj", "C:min", "G:min", "G:maj"), reference, 4)
    assert result == {
        "root_reference_changes": 1, "root_predicted_changes": 1,
        "root_change_matches": 1, "root_change_misses": 0, "root_false_switches": 0,
        "quality_reference_changes": 2, "quality_predicted_changes": 2,
        "quality_change_matches": 2, "quality_change_misses": 0, "quality_false_switches": 0,
    }


@pytest.mark.parametrize("predicted", [
    ("D:maj", "D:min"), ("C:min", "C:maj"), ("C:maj", "D:min"),
])
def test_transition_at_right_time_with_wrong_labels_is_not_a_match(predicted):
    result = transition_statistics([0.5, 1.5], _indices(*predicted),
                                   [(0, 1, "C:maj"), (1, 2, "C:min")], 2)
    assert result["quality_change_matches"] == 0
    assert result["quality_change_misses"] == 1
    assert result["root_change_matches"] == 0
    assert result["root_false_switches"] + result["quality_false_switches"] == 1


def test_transition_tolerance_is_inclusive_and_matching_is_one_to_one():
    reference = [(0, 1, "C:maj"), (1, 2, "C:min")]
    # Two identical forward changes surround one reference change.
    result = transition_statistics([0.85, 0.95, 1.05, 1.15],
                                   _indices("C:maj", "C:min", "C:maj", "C:min"), reference, 2)
    assert result["quality_predicted_changes"] == 3
    assert result["quality_change_matches"] == 1
    assert result["quality_false_switches"] == 2
    outside = transition_statistics([0.90, 1.31], _indices("C:maj", "C:min"), reference, 2)
    assert outside["quality_change_matches"] == 0


def test_predicted_n_changes_are_false_root_switches():
    result = transition_statistics([0.5, 1.5, 2.5], _indices("C:maj", "N", "C:maj"),
                                   [(0, 3, "C:maj")], 3)
    assert result["root_predicted_changes"] == 2
    assert result["root_false_switches"] == 2
    assert result["root_change_matches"] == 0
    assert result["quality_predicted_changes"] == 0


def test_transition_matching_does_not_cross_annotation_gaps():
    reference = [(0, 0.95, "C:maj"), (0.95, 1, "C:min"), (1.01, 2, "C:maj")]
    result = transition_statistics([0.5, 1.54], _indices("C:maj", "C:min"), reference, 2)
    assert result["quality_reference_changes"] == 1
    assert result["quality_predicted_changes"] == 1
    assert result["quality_change_matches"] == 0
    assert result["quality_change_misses"] == 1
    assert result["quality_false_switches"] == 1


@pytest.mark.parametrize("times", [[], [0.5, 0.5], [0.5, np.nan], [-0.1], [1.1]])
def test_invalid_frame_grids_are_rejected(times):
    with pytest.raises(ValueError):
        frame_statistics(times, np.ones((12, len(times))), {"raw": np.zeros(len(times), dtype=int)}, [], 1)
    with pytest.raises(ValueError):
        transition_statistics(times, np.zeros(len(times), dtype=int), [], 1)


@pytest.mark.parametrize("prediction", [[0.0], [-1], [25], [0, 0], [True]])
def test_invalid_predictions_are_rejected(prediction):
    with pytest.raises(ValueError):
        frame_statistics([0.5], np.ones((12, 1)), {"raw": prediction}, [(0, 1, "C:maj")], 1)
    with pytest.raises(ValueError):
        transition_statistics([0.5], prediction, [(0, 1, "C:maj")], 1)


@pytest.mark.parametrize("reference", [
    [(0, 1, "C:7")], [(0, 1, "Db:maj")], [(0, 1, "N")],
    [(0, 0.7, "C:maj"), (0.5, 1, "C:min")], [(0, 2, "C:maj")],
    [(0.7, 1, "C:maj"), (0, 0.5, "C:min")], [(0, np.nan, "C:maj")],
])
def test_invalid_reference_intervals_are_rejected(reference):
    with pytest.raises(ValueError):
        frame_statistics([0.5], np.ones((12, 1)), {"raw": [0]}, reference, 1)
    with pytest.raises(ValueError):
        transition_statistics([0.5], [0], reference, 1)


@pytest.mark.parametrize("chroma", [np.ones((11, 1)), np.full((12, 1), np.nan), -np.ones((12, 1))])
def test_invalid_chroma_is_rejected(chroma):
    with pytest.raises(ValueError):
        frame_statistics([0.5], chroma, {"raw": [0]}, [(0, 1, "C:maj")], 1)


@pytest.mark.parametrize("keyword", ["interior_margin", "tie_tolerance"])
@pytest.mark.parametrize("value", [-1, np.inf, np.nan])
def test_invalid_scoring_parameters_are_rejected(keyword, value):
    with pytest.raises(ValueError):
        frame_statistics([0.5], np.ones((12, 1)), {"raw": [0]}, [], 1, **{keyword: value})


@pytest.mark.parametrize("value", [-1, np.inf, np.nan])
def test_invalid_transition_tolerance_is_rejected(value):
    with pytest.raises(ValueError):
        transition_statistics([0.5], [0], [], 1, tolerance=value)
