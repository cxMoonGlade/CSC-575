"""Check pooled emissions, the fixed decoder, and ideal pitch-class ambiguity."""

from itertools import product

import numpy as np
import pytest

from chordrec.audio import normalize_chroma
from chordrec.model import LABELS, chord_templates, decode as triad_decode
from chordrec.seventh_templates import _decode_scores, decode, expanded_templates, pooled_scores


def test_template_order_weights_and_norms():
    templates = expanded_templates()
    assert templates.shape == (48, 12)
    np.testing.assert_array_equal(templates[:24], chord_templates())
    np.testing.assert_allclose(np.linalg.norm(templates, axis=1), 1)
    for quality, third in enumerate((4, 3)):
        for root in range(12):
            expected = np.zeros(12)
            expected[[(root + interval) % 12 for interval in (0, third, 7, 10)]] = 0.5
            np.testing.assert_array_equal(templates[24 + quality * 12 + root], expected)


def test_pooling_matches_each_labels_triad_and_seventh_cosines():
    chroma = np.random.default_rng(220).uniform(size=(12, 17))
    chroma[:, 0] = 0
    scores = expanded_templates() @ normalize_chroma(chroma)
    np.testing.assert_array_equal(pooled_scores(chroma), np.maximum(scores[:24], scores[24:]))
    np.testing.assert_allclose(pooled_scores(chroma * 7), pooled_scores(chroma))


def test_each_template_maps_to_existing_major_minor_labels():
    templates = expanded_templates()
    expected = np.tile(np.arange(24), 2)
    np.testing.assert_array_equal(decode(templates.T, np.ones(48), {}, smooth=False), expected)
    assert LABELS[-1] == "N"
    assert len(LABELS) == 25


def test_alternating_triad_and_seventh_has_no_latent_switch_penalty():
    chroma = expanded_templates()[[0, 24, 0, 24]].T
    scores = expanded_templates() @ normalize_chroma(chroma)
    np.testing.assert_array_equal(np.argmax(scores[[0, 24]], axis=0), [0, 1, 0, 1])
    np.testing.assert_allclose(pooled_scores(chroma)[0], 1)
    np.testing.assert_array_equal(decode(chroma, np.ones(4), {"switch_penalty": 100}), [0] * 4)


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("penalty", [0, 0.1, 4, 100])
def test_triad_mode_matches_original_decoder(smooth, penalty):
    chroma = np.random.default_rng(271).uniform(size=(12, 67))
    chroma[:, 15:18] = 0
    rms = np.linspace(0.01, 1, chroma.shape[1])
    rms[[0, 8, 32]] = 0
    rms[9:12] = [0.099, 0.1, 0.101]
    config = {"switch_penalty": penalty, "silence_db": -20}
    np.testing.assert_array_equal(
        decode(chroma, rms, config, smooth=smooth, mode="triad"),
        triad_decode(chroma, rms, config, smooth=smooth),
    )


@pytest.mark.parametrize("penalty", [0, 0.2, 100])
@pytest.mark.parametrize("silent", [(), (0,), (1,), (2,), (0, 1, 2)])
def test_decoder_objective_matches_brute_force_with_silence(penalty, silent):
    scores = np.random.default_rng(25).uniform(size=(24, 3))
    rms = np.ones(3)
    rms[list(silent)] = 0
    prediction = _decode_scores(scores, rms, {"switch_penalty": penalty})
    allowed = [(24,) if frame in silent else range(24) for frame in range(3)]

    def objective(path):
        emission_sum = sum(scores[state, frame] for frame, state in enumerate(path) if state != 24)
        return emission_sum - penalty * np.count_nonzero(np.diff(path))

    optimum = max(objective(path) for path in product(*allowed))
    assert objective(prediction) == pytest.approx(optimum, abs=1e-12)
    assert all(state in choices for state, choices in zip(prediction, allowed))


def test_rms_gate_uses_relative_threshold_and_forces_n_with_large_penalty():
    chroma = np.repeat(chord_templates()[0, :, None], 5, axis=1)
    rms = np.array([1, 0.1, 0.100001, 0, 1e-12])
    for smooth in (False, True):
        np.testing.assert_array_equal(
            decode(chroma, rms, {"silence_db": -20, "switch_penalty": 1000}, smooth=smooth),
            [0, 24, 0, 24, 24],
        )


def test_ideal_144_cases_remove_minor_seventh_template_ties(record_property):
    cases = list(product(range(12), range(2), (1, 0.5, 0.25), (0, 1)))
    chroma = np.zeros((12, len(cases)))
    for frame, (root, quality, alpha, beta) in enumerate(cases):
        third = (4, 3)[quality]
        chroma[[(root + interval) % 12 for interval in (0, third, 7, 10)], frame] = [1, alpha, 1, beta]
    expected = np.array([quality * 12 + root for root, quality, _, _ in cases])
    triad = pooled_scores(chroma, mode="triad")
    pooled = pooled_scores(chroma)
    triad_maximizers = np.abs(triad - triad.max(axis=0)) <= 1e-12
    pooled_maximizers = np.abs(pooled - pooled.max(axis=0)) <= 1e-12
    triad_ties = np.count_nonzero(triad_maximizers.sum(axis=0) > 1)
    pooled_ties = np.count_nonzero(pooled_maximizers.sum(axis=0) > 1)
    triad_prediction = np.argmax(triad, axis=0)
    pooled_prediction = decode(chroma, np.ones(len(cases)), {}, smooth=False)
    record_property("ideal_cases", len(cases))
    record_property("triad_tied_cases_at_1e-12", int(triad_ties))
    record_property("pooled_tied_cases_at_1e-12", int(pooled_ties))
    record_property("triad_reference_in_maximizers", int(triad_maximizers[expected, np.arange(len(cases))].sum()))
    record_property("pooled_reference_in_maximizers", int(pooled_maximizers[expected, np.arange(len(cases))].sum()))
    record_property("triad_deterministic_errors", int(np.count_nonzero(triad_prediction != expected)))
    record_property("pooled_deterministic_errors", int(np.count_nonzero(pooled_prediction != expected)))
    assert len(cases) == 144
    assert triad_ties == 36
    assert pooled_ties == 0
    assert np.all(triad_maximizers[expected, np.arange(len(cases))])
    np.testing.assert_array_equal(pooled_prediction, expected)
    assert np.count_nonzero(pooled_prediction % 12 != expected % 12) < np.count_nonzero(
        triad_prediction % 12 != expected % 12
    )
    for frame, (root, quality, _, beta) in enumerate(cases):
        expected_maximizers = [expected[frame]]
        if quality == 1 and beta == 1:
            expected_maximizers.append((root + 3) % 12)
        assert set(np.flatnonzero(triad_maximizers[:, frame])) == set(expected_maximizers)


def test_cm7_and_e_flat_six_share_chroma_but_require_different_roots():
    c_minor_seven = np.zeros(12)
    c_minor_seven[[0, 3, 7, 10]] = 1
    e_flat_six = np.zeros(12)
    e_flat_six[[(3 + interval) % 12 for interval in (0, 4, 7, 9)]] = 1
    np.testing.assert_array_equal(c_minor_seven, e_flat_six)
    observed = np.column_stack([c_minor_seven, e_flat_six])
    np.testing.assert_array_equal(pooled_scores(observed)[:, 0], pooled_scores(observed)[:, 1])
    predictions = decode(observed, np.ones(2), {}, smooth=False)
    targets = np.array([LABELS.index("C:min"), LABELS.index("D#:maj")])
    assert predictions[0] == predictions[1] == LABELS.index("C:min")
    # Identical pitch-class inputs give one output, so these two targets cannot both be recovered.
    assert np.count_nonzero(predictions != targets) == 1


@pytest.mark.parametrize("mode", ["triad", "pooled"])
def test_empty_input_preserves_integer_shape(mode):
    result = decode(np.empty((12, 0)), np.empty(0), {}, mode=mode)
    assert result.shape == (0,)
    assert result.dtype == np.int64


@pytest.mark.parametrize("chroma", [np.zeros(12), np.zeros((11, 2)), np.full((12, 2), np.nan), np.full((12, 2), np.inf)])
def test_invalid_chroma_rejected(chroma):
    with pytest.raises(ValueError):
        pooled_scores(chroma)


@pytest.mark.parametrize("rms", [np.zeros((1, 2)), np.zeros(3), np.array([1, -1]), np.array([1, np.nan])])
def test_invalid_rms_rejected(rms):
    with pytest.raises(ValueError):
        decode(np.ones((12, 2)), rms, {})


@pytest.mark.parametrize("penalty", [-0.1, np.nan, np.inf])
def test_invalid_smoothing_penalty_rejected(penalty):
    with pytest.raises(ValueError, match="Switch penalty"):
        decode(np.ones((12, 2)), np.ones(2), {"switch_penalty": penalty})


def test_unknown_template_mode_rejected():
    with pytest.raises(ValueError, match="Template mode"):
        pooled_scores(np.ones((12, 2)), mode="seventh")
