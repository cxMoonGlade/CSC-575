import json

import numpy as np
import pytest

from chordrec.calibrate import (cached_features, checked_selection, compare_intervals, development_records,
                                frame_label_weights, select_penalty)
from chordrec.evaluate import evaluate, prediction_intervals
from chordrec.model import LABELS


def test_frame_weights_match_interval_scoring_with_gaps_and_no_chord():
    times = np.array([0, .3, .6, .9])
    reference = [(-.1, .2, "C:maj"), (.2, .43, "N"), (.5, .7, "C:dim"),
                 (.7, 1.1, "D:min7")]
    weights = frame_label_weights(reference, times, 1.0)
    for labels in ([0, 24, 14, 14], [24, 0, 14, 0], [0, 0, 0, 0]):
        indices = np.array(labels)
        expected = evaluate(reference, prediction_intervals(times, indices, 1., LABELS), 1.)
        assert weights.sum() == pytest.approx(expected["scoreable_seconds"])
        assert weights[np.arange(len(indices)), indices].sum() == pytest.approx(expected["correct_seconds"])


def test_reference_overlap_cannot_inflate_calibration_score():
    with pytest.raises(ValueError, match="overlap"):
        frame_label_weights([(0, .8, "C:maj"), (.6, 1, "D:maj")], np.array([0., .5]), 1.)


def test_selection_tolerance_and_smallest_penalty_are_order_independent():
    rows = [dict(penalty=4, duration_accuracy=.8), dict(penalty=2, duration_accuracy=.8-5e-13),
            dict(penalty=1, duration_accuracy=.8-2e-12)]
    assert select_penalty(rows) == select_penalty(rows[::-1]) == 2
    with pytest.raises(ValueError):
        select_penalty(rows + [rows[0]])
    with pytest.raises(ValueError):
        select_penalty([dict(penalty=0, duration_accuracy=float("nan"))])


def test_development_rejects_test_progression_before_loading_annotations(tmp_path):
    (tmp_path / "configs").mkdir()
    records = [dict(id=str(i), split="development", progression=1 if i else 3) for i in range(119)]
    (tmp_path / "configs/guitarset_split.json").write_text(json.dumps(dict(records=records)))
    with pytest.raises(ValueError, match="progression-1/2"):
        development_records(tmp_path)


def test_idmt_requires_completed_frozen_development(tmp_path):
    with pytest.raises(FileNotFoundError):
        checked_selection(tmp_path, tmp_path)
    (tmp_path / "frozen_selection.json").write_text("{}")
    (tmp_path / "development_complete.json").write_text(json.dumps(dict(frozen_selection_sha256="tampered")))
    with pytest.raises(ValueError, match="selection changed"):
        checked_selection(tmp_path, tmp_path)


def test_archived_track_check_preserves_labels_and_boundaries():
    track = [(0, .5, "C:maj"), (.5, 1, "N")]
    assert compare_intervals(track, [(0, .5+1e-12, "C:maj"), (.5, 1, "N")])
    assert not compare_intervals(track, [(0, .5, "C:min"), (.5, 1, "N")])
    assert not compare_intervals(track, [(0, .51, "C:maj"), (.51, 1, "N")])


def test_cache_reuses_verified_arrays_and_rejects_modified_bytes(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture input")
    calls = []

    def extract(path, config, required):
        calls.append(path)
        return dict(long=np.ones((12, 2)), times=np.array([0., .5]), rms=np.ones(2),
                    duration=1., tuning=0.)

    monkeypatch.setattr("chordrec.calibrate.extract_features", extract)
    cache = tmp_path / "cache"
    first, _ = cached_features(audio, "long", {}, cache, {"source": "original"})
    second, _ = cached_features(audio, "long", {}, cache, {"source": "original"})
    assert len(calls) == 1
    np.testing.assert_array_equal(first["chroma"], second["chroma"])
    cached_features(audio, "long", {}, cache, {"source": "changed"})
    assert len(calls) == 2
    for archive in cache.glob("*/features.npz"):
        archive.write_bytes(b"altered")
    with pytest.raises(ValueError, match="bytes changed"):
        cached_features(audio, "long", {}, cache, {"source": "original"})
