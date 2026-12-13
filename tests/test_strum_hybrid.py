"""Check component equivalence and the weighted sequence objective."""
import itertools

import numpy as np

from chordrec.model import chord_templates
from chordrec.strum_hybrid import event_prediction, learned_onsets, viterbi
from chordrec.strum_study import segment_prediction

CONFIG = {"sample_rate": 22050, "hop_length": 512, "silence_db": -45}


def test_event_argmax_reproduces_the_simple_segment_baseline():
    times = np.arange(10) / 10
    chroma = np.column_stack([chord_templates()[i] for i in (0, 0, 0, 0, 7, 7, 7, 7, 7, 7)])
    features = {"times": times, "chroma": chroma, "rms": np.ones(10), "duration": 1.0}
    onsets = [0.07, 0.19, 0.43, 0.61, 0.83]
    assert event_prediction(features, onsets, CONFIG, 0) == segment_prediction(times, chroma, np.ones(10), onsets, 1.0)


def test_viterbi_objective_matches_exhaustive_search():
    scores = np.array([[1.2, 0.1, 0.8, 1.4], [0.2, 1.4, 1.7, 0.6]])
    for penalty in (0, 0.5, 2):
        def objective(path):
            return sum(scores[label, i] for i, label in enumerate(path)) - penalty * sum(a != b for a, b in zip(path, path[1:]))
        best = max(objective(path) for path in itertools.product(range(2), repeat=4))
        assert abs(objective(viterbi(scores, penalty)) - best) < 1e-12


def test_forced_silence_survives_large_switching_penalty():
    scores = np.array([[1.0, -np.inf, 1.0], [-np.inf, 0.0, -np.inf]])
    assert viterbi(scores, 100).tolist() == [0, 1, 0]


def test_external_labels_cannot_affect_onset_selection(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("time,action,label,index\n0.2,D,invalid,20\n0.7,U,anything,70\n")
    assert learned_onsets(path).tolist() == [0.2, 0.7]
