"""Check event aggregation without moving boundaries to frame centres."""
import numpy as np
import pytest

from chordrec.model import chord_templates
from chordrec.strum_study import segment_prediction


def test_repeated_strums_preserve_a_constant_chord():
    times = np.arange(10) / 10
    chroma = np.repeat(chord_templates()[0, :, None], len(times), axis=1)
    intervals = segment_prediction(times, chroma, np.ones(10), [0.03, 0.22, 0.51, 0.79], 1.0)
    assert intervals == [(0.0, 0.03, "N"), (0.03, 1.0, "C:maj")]


def test_detected_boundary_is_not_replaced_by_a_frame_midpoint():
    times = np.arange(5) / 10
    chroma = np.column_stack([chord_templates()[i] for i in (0, 0, 0, 7, 7)])
    intervals = segment_prediction(times, chroma, np.ones(5), [0.02, 0.23], 0.5)
    assert intervals == [(0.0, 0.02, "N"), (0.02, 0.23, "C:maj"), (0.23, 0.5, "G:maj")]


def test_silence_and_missing_events_do_not_invent_a_chord():
    times = np.arange(5) / 10
    chroma = np.repeat(chord_templates()[0, :, None], 5, axis=1)
    assert segment_prediction(times, chroma, np.zeros(5), [0.1], 0.5) == [(0.0, 0.5, "N")]
    assert segment_prediction(times, chroma, np.ones(5), [], 0.5) == [(0.0, 0.5, "N")]


def test_nonfinite_event_time_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        segment_prediction(np.array([0.0]), np.ones((12, 1)), np.ones(1), [np.nan], 1.0)
