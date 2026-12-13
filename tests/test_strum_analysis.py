import pytest

from chordrec.strum_analysis import bootstrap_accuracy, common_boundaries


def test_resampling_keeps_paired_channels_in_each_performance():
    first, second = [], []
    for recording, duration, gain in (("a", 1, 1), ("b", 3, 0)):
        for channel in ("phone", "line"):
            row = {"recording": recording, "channel": channel,
                   "correct_seconds": 0, "scoreable_seconds": duration}
            first.append(row)
            second.append({**row, "correct_seconds": gain})
    result = bootstrap_accuracy(first, second, repetitions=1000)
    assert result["performances"] == 2
    assert result["accuracy_delta"] == pytest.approx(0.25)
    assert result["percentile_2_5"] == 0
    assert result["percentile_97_5"] == 1
    assert result == bootstrap_accuracy(first, second, repetitions=1000)


def test_resampling_rejects_changed_reference_support():
    first = [{"recording": "a", "correct_seconds": 1, "scoreable_seconds": 2}]
    second = [{"recording": "a", "correct_seconds": 1, "scoreable_seconds": 3}]
    with pytest.raises(ValueError, match="different reference support"):
        bootstrap_accuracy(first, second)


def test_common_changes_require_matching_recording_channel_and_labels():
    def row(recording, channel, prediction, after="G:maj"):
        return {"recording": recording, "channel": channel, "change_pairs": [
            {"reference_time": 1, "prediction_time": prediction,
             "before": "C:maj", "after": after}]}
    first = [row("a", "phone", 0.92), row("b", "line", 1.02)]
    second = [row("a", "phone", 1.01), row("a", "line", 1.03),
              row("b", "line", 1.04, "A:min")]
    result = common_boundaries(first, second)
    assert result["matched_by_both"] == 1
    assert result["only_first_matched"] == 1
    assert result["only_second_matched"] == 2
    assert result["first_mae_seconds"] == pytest.approx(0.08)
    assert result["second_mae_seconds"] == pytest.approx(0.01)
    assert result["first_bias_seconds"] == pytest.approx(-0.08)
    assert result["second_closer"] == 1


def test_common_changes_can_be_empty():
    result = common_boundaries([], [])
    assert result["matched_by_both"] == 0
    assert result["first_mae_seconds"] is None
    assert result["second_mae_seconds"] is None
