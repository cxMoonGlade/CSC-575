import numpy as np
import pytest

from chordrec.seventh_guitar import check_frozen, load_projection, predict, quality_metrics
from chordrec.model import decode


def test_cached_runner_never_extracts_missing_audio_features(tmp_path, monkeypatch):
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"audio")
    monkeypatch.setattr("chordrec.seventh_guitar.cached_features",
                        lambda *args: pytest.fail("Missing cache must not trigger extraction"))
    with pytest.raises(FileNotFoundError, match="cache required"):
        load_projection(audio, {}, tmp_path / "cache", {})


def test_real_runner_preserves_triad_decoder_and_silence():
    features = dict(chroma=np.eye(12), rms=np.r_[0., np.ones(11)], times=np.arange(12) * .1, duration=1.2)
    config = dict(silence_db=-45, switch_penalty=4)
    for penalty in (None, 0., 4.):
        actual, intervals, seconds = predict(features, config, "triad", penalty)
        expected = decode(features["chroma"], features["rms"],
                          dict(config, switch_penalty=4 if penalty is None else penalty),
                          smooth=penalty is not None)
        np.testing.assert_array_equal(actual, expected)
        assert intervals[0][2] == "N"
        assert seconds >= 0


def test_quality_metrics_keep_distinct_denominators():
    metrics = quality_metrics(dict(chord_scoreable_seconds=10., root_correct_seconds=8.,
                                   chord_correct_seconds=6., same_root_wrong_quality_seconds=2.))
    assert metrics == dict(same_root_wrong_quality_rate=.2, quality_accuracy_given_correct_root=.75)


def test_idmt_cannot_start_without_completed_development(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_frozen(tmp_path, tmp_path)
