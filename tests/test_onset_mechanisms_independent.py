"""Independent checks of the boundary and segment-evidence contrasts."""
import numpy as np
import pytest

from chordrec.onset_mechanisms import (
    choose,
    move_boundaries,
    predict_segments,
    segment_evidence,
)


CONFIG = {'sample_rate': 10, 'hop_length': 1, 'silence_db': -45.0}


def features(chroma, *, times=None, duration=None, rms=None):
    chroma = np.asarray(chroma, dtype=float)
    count = chroma.shape[1]
    return {'chroma': chroma,
            'times': np.arange(count, dtype=float) if times is None else np.asarray(times, dtype=float),
            'duration': float(count) - .5 if duration is None else duration,
            'rms': np.ones(count) if rms is None else np.asarray(rms, dtype=float)}


def triad(root, minor=False):
    vector = np.zeros(12)
    vector[[(root + interval) % 12 for interval in (0, 3 if minor else 4, 7)]] = 1 / np.sqrt(3)
    return vector


def expected_scores(vector, duration):
    values = []
    for third in (4, 3):
        for root in range(12):
            values.append(sum(vector[(root + interval) % 12]
                              for interval in (0, third, 7)) / np.sqrt(3) * duration * 10)
    return np.array(values)


def test_snap_has_exact_expected_times_and_preserves_labels():
    original = [(0, 1, 'C:maj'), (1, 2, 'G:maj'), (2, 3, 'A:min')]
    moved, records = move_boundaries(original, onsets=[.75, 1.25, 1.5, 2.25], radius=.25)
    assert moved == [(0, .75, 'C:maj'), (.75, 2.25, 'G:maj'), (2.25, 3, 'A:min')]
    assert [row['boundary_id'] for row in records] == [1, 2]
    assert [row['original_time'] for row in records] == [1, 2]
    assert [row['shift_seconds'] for row in records] == [-.25, .25]


def test_onset_on_shared_cell_edge_is_used_by_neither_boundary():
    original = [(0, 1, 'C:maj'), (1, 2, 'G:maj'), (2, 3, 'A:min')]
    moved, records = move_boundaries(original, onsets=[.5, 1.5, 2.5], radius=1)
    assert moved == original
    assert all(row['shift_seconds'] == 0 for row in records)


def test_shift_clips_inside_cell_and_keeps_no_chord_transitions_fixed():
    original = [(0, .5, 'N'), (.5, 1.5, 'C:maj'), (1.5, 2, 'G:maj'), (2, 3, 'N')]
    moved, records = move_boundaries(original, shift=.3)
    assert [row[2] for row in moved] == [row[2] for row in original]
    assert moved[0] == original[0]
    assert moved[-1] == original[-1]
    assert moved[1][1] == np.nextafter(1.75, 1.0)
    assert moved[2][0] == moved[1][1]
    assert [row['shift_seconds'] for row in records if 'N' in (row['before'], row['after'])] == [0, 0]
    assert all(end > start for start, end, _ in moved)


def test_zero_correction_is_identity():
    original = [(0, .8, 'C:maj'), (.8, 1.3, 'G:maj'), (1.3, 2, 'A:min')]
    assert move_boundaries(original, shift=0)[0] == original
    assert move_boundaries(original, onsets=[.8, .9, 1.4], radius=0)[0] == original


def test_nonfinite_later_start_is_rejected():
    with pytest.raises(ValueError):
        move_boundaries([(0, 1, 'C:maj'), (float('nan'), 2, 'G:maj')], shift=0)


def test_fractional_frame_overlaps_have_independent_expected_scores():
    chroma = np.zeros((12, 4))
    chroma[[0, 4, 7, 11], np.arange(4)] = 1
    evidence = segment_evidence(features(chroma, duration=3.5), [.25, 1.25, 2.75], CONFIG)
    means = np.zeros((12, 3))
    means[[0, 4], 0] = [.25, .75]
    means[[4, 7, 11], 1] = [1/6, 2/3, 1/6]
    means[11, 2] = 1
    durations = [1, 1.5, .75]
    np.testing.assert_allclose(evidence['mean_norms'], np.linalg.norm(means, axis=0), atol=1e-14)
    for index, duration in enumerate(durations):
        np.testing.assert_allclose(evidence['emissions']['mean'][:24, index],
                                   expected_scores(means[:, index], duration), atol=1e-14)
        norm = np.linalg.norm(means[:, index])
        np.testing.assert_allclose(evidence['emissions']['normalized'][:24, index] * norm,
                                   evidence['emissions']['mean'][:24, index], atol=1e-14)
    assert np.isneginf(evidence['emissions']['mean'][24]).all()


def test_pooling_can_change_raw_label_on_the_same_partition():
    # Two C-major frames outweigh a shorter G-major frame at the midpoint.
    chroma = np.column_stack([triad(0), triad(7), triad(0)])
    evidence = segment_evidence(features(chroma, times=[0, .1, .2], duration=.25), [0], CONFIG)
    assert predict_segments(evidence, 'midpoint', 0) == [(0, .25, 'G:maj')]
    assert predict_segments(evidence, 'mean', 0) == [(0, .25, 'C:maj')]
    assert predict_segments(evidence, 'normalized', 0) == [(0, .25, 'C:maj')]
    assert predict_segments(evidence, 'quarter', 0) == [(0, .25, 'G:maj')]
    assert predict_segments(evidence, 'three_quarter', 0) == [(0, .25, 'C:maj')]


def test_segment_gate_is_shared_even_when_midpoint_rms_is_loud():
    chroma = np.column_stack([triad(0)] * 3)
    config = dict(CONFIG, silence_db=20*np.log10(.8))
    evidence = segment_evidence(features(chroma, duration=2.5, rms=[0, 1, 0]), [0, 1.5], config)
    assert evidence['silence'].tolist() == [True, True]
    for scores in evidence['emissions'].values():
        assert np.isneginf(scores[:24]).all()
        assert np.array_equal(scores[24], np.zeros(2))


def test_segment_gate_is_shared_even_when_midpoint_rms_is_quiet():
    chroma = np.column_stack([triad(0)] * 3)
    config = dict(CONFIG, silence_db=20*np.log10(.5))
    evidence = segment_evidence(features(chroma, duration=2.5, rms=[1, 0, 1]), [0], config)
    assert evidence['silence'].tolist() == [False]
    for scores in evidence['emissions'].values():
        assert np.isfinite(scores[:24]).all()
        assert np.isneginf(scores[24]).all()


def test_constant_chroma_scores_scale_with_segment_duration():
    chroma = np.column_stack([triad(0)] * 4)
    evidence = segment_evidence(features(chroma, duration=3.5), [0, .25], CONFIG)
    for scores in evidence['emissions'].values():
        np.testing.assert_allclose(scores[0], [2.5, 32.5], atol=1e-13)
    assert predict_segments(evidence, 'mean', 0) == [(0, 3.5, 'C:maj')]


def test_empty_onsets_and_leading_interval_are_explicit():
    chroma = np.column_stack([triad(0)] * 3)
    no_events = segment_evidence(features(chroma, duration=2.5), [], CONFIG)
    assert predict_segments(no_events, 'mean', 8) == [(0, 2.5, 'N')]
    delayed = segment_evidence(features(chroma, duration=2.5), [.5], CONFIG)
    assert predict_segments(delayed, 'mean', 0) == [(0, .5, 'N'), (.5, 2.5, 'C:maj')]


@pytest.mark.parametrize('duration', [float('nan'), float('inf')])
def test_nonfinite_duration_is_rejected(duration):
    with pytest.raises(ValueError):
        segment_evidence(features(np.column_stack([triad(0)] * 3), duration=duration), [0], CONFIG)


def test_nonmonotone_frame_times_are_rejected_even_if_cell_edges_increase():
    with pytest.raises(ValueError):
        segment_evidence(features(np.column_stack([triad(0)] * 4), times=[0, 2, 1, 3], duration=4), [0], CONFIG)


def test_development_selection_uses_predeclared_tie_rules():
    rows = [{'duration_accuracy': .9, 'value': .1},
            {'duration_accuracy': .9+5e-13, 'value': .2}]
    assert choose(rows, 'value', float) == .1
    shifts = [{'duration_accuracy': .9, 'value': x} for x in [-.2, -.1, .1, .2]]
    assert choose(shifts, 'value', lambda value: (abs(value), value)) == -.1
