"""Check event timing and the boundary between real audio and model padding."""

import numpy as np
import pytest

from chordrec.strum_external import CHORD_LABELS, crop_frame_outputs, event_intervals


def test_event_hold_uses_event_times_not_midpoints():
    assert event_intervals([0.2, 0.4, 0.8], ["C:maj", "C:maj", "G:maj"], 1.0) == [
        (0.0, 0.2, "N"), (0.2, 0.8, "C:maj"), (0.8, 1.0, "G:maj")]


def test_padding_events_do_not_change_audio_intervals():
    assert event_intervals([2.2, 0.3, 1.0, -0.1], ["G:maj", "C:maj", "D:min", "E:min"], 1) == [
        (0.0, 0.3, "N"), (0.3, 1.0, "C:maj")]


def test_no_events_and_event_at_zero():
    assert event_intervals([], [], 1) == [(0.0, 1.0, "N")]
    assert event_intervals([0], ["D:min"], 1) == [(0.0, 1.0, "D:min")]


def test_duplicate_time_has_no_zero_length_interval():
    assert event_intervals([0.2, 0.2], ["C:maj", "G:maj"], 1) == [
        (0.0, 0.2, "N"), (0.2, 1.0, "G:maj")]


def test_crop_excludes_endpoint_and_padded_frames():
    c, s = np.ones((1000, 24)), np.ones((1000, 3))
    times, chords, strums = crop_frame_outputs(c, s, 2.0, 100)
    assert len(times) == len(chords) == len(strums) == 200
    assert times[-1] == pytest.approx(1.99)


def test_label_order_matches_project():
    from chordrec.model import LABELS
    assert CHORD_LABELS == LABELS[:-1]


@pytest.mark.parametrize("times,labels,duration", [
    ([float("nan")], ["C:maj"], 1), ([0], [], 1), ([0], ["C:7"], 1), ([], [], 0),
])
def test_reject_invalid_events(times, labels, duration):
    with pytest.raises(ValueError):
        event_intervals(times, labels, duration)
