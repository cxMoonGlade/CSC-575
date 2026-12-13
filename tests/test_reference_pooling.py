"""Synthetic reference-assisted pooling semantics; no real inputs are executed."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reference_pooling", ROOT / "docs/research/whole_change_2026-12-08/reference_pooling.py")
p = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p)


def branch(logits):
    logits = np.asarray(logits, float)
    return {"path": np.argmax(logits, axis=1), "log_probabilities": logits - logsumexp(logits, axis=1, keepdims=True)}


def same_branches(logits):
    return {method: branch(logits) for method in p.METHODS}


def test_exact_adjacency_only_and_every_positive_gap_retained():
    spans, gaps = p.reference_spans([(0., 1., "C:maj"), (1., 2., "C:maj"),
        (2. + 1e-14, 3., "C:maj"), (3., 4., "D:maj")], 5.)
    assert spans == [(0., 2., "C:maj"), (2. + 1e-14, 3., "C:maj"), (3., 4., "D:maj")]
    assert gaps == [[2., 2. + 1e-14], [4., 5.]]
    with pytest.raises(ValueError):
        p.reference_spans([(0., 2., "C:maj"), (1., 3., "C:maj")], 3.)


def test_overlap_weighted_mean_not_event_count_and_log_normalizer_invariance():
    logits = np.zeros((2, 24)); logits[0, 0] = 2.; logits[1, 1] = 3.
    saved = branch(logits)
    result = p.pool_span(np.array([0., .8]), np.array([.8, 1.]), saved["log_probabilities"], 0., 1.)
    assert result["state"] == 0
    expected = np.average(logits, axis=0, weights=[.8, .2])
    actual = result["mean_log_scores"]
    np.testing.assert_allclose(actual - actual[0], expected - expected[0], atol=1e-15, rtol=0)
    # The returned vector is explicitly an average of log scores, not a posterior.
    assert not np.isclose(np.exp(actual).sum(), 1.)


def test_mixed_original_cell_contributes_to_both_spans_without_prefix_credit():
    logits = np.zeros((1, 24)); logits[0, 0] = 2.
    result = p.analyze_record([.25], same_branches(logits), [(0., 1., "C:maj"), (1., 2., "D:maj")], 2.)
    a, b = result["spans"]
    assert a["contributing_cell_indices"].tolist() == b["contributing_cell_indices"].tolist() == [0]
    assert a["overlap_seconds"].tolist() == [.75] and b["overlap_seconds"].tolist() == [1.]
    assert a["prefix_support_seconds"] == .25
    assert a["combination"] == "111" and b["combination"] == "000"
    assert result["totals"]["methods"]["E_plus_P"]["pooled_correct_seconds"] == .75
    result.update(id="synthetic", evaluation_group="group")
    summary = p.aggregate([result])
    assert summary["methods"]["E_plus_P"]["pooled_duration_accuracy"] == .375
    assert summary["combinations"]["111"]["reference_seconds"] == 1.
    assert summary["combinations"]["111"]["event_covered_seconds"] == .75


def test_prefix_only_empty_events_and_zero_support_records_remain_undefined():
    branches = same_branches(np.empty((0, 24)))
    result = p.analyze_record([], branches, [(0., 1., "C:maj")], 2.)
    span = result["spans"][0]
    assert span["combination"] == "undefined" and span["event_covered_seconds"] == 0
    assert span["methods"]["E_plus_P"]["pooled_label"] is None
    assert span["methods"]["E_plus_P"]["pooled_correct_seconds"] == 0
    assert result["unsupported_gaps_unchanged"] == [[1., 2.]]
    no_reference = p.analyze_record([], branches, [], 2.)
    no_reference.update(id="zero", evaluation_group="group")
    summary = p.aggregate([no_reference])
    assert summary["records"] == summary["zero_reference_records"] == 1
    assert summary["reference_spans"] == 0 and summary["unsupported_seconds"] == 2
    assert summary["methods"]["E_plus_P"]["pooled_duration_accuracy"] is None
    assert summary["methods"]["E_plus_P"]["undefined_groups"] == 1


def test_common_argmax_invariant_for_nonnegative_overlaps_and_exact_ties():
    rng = np.random.default_rng(12)
    for c in range(24):
        logits = rng.normal(size=(5, 24)); logits[:, c] = logits.max(axis=1) + .1
        times = np.array([.1, .2, .5, .9, 1.2]); ends = np.r_[times[1:], 2.]
        scores = branch(logits)["log_probabilities"]
        for a, b in ((0., .15), (.15, .7), (.7, 2.), (.65, .65 + 1e-12)):
            assert p.pool_span(times, ends, scores, a, b)["state"] == c
    tied = np.zeros((2, 24)); tied[:, [2, 4]] = 3.
    result = p.pool_span(np.array([0., .5]), np.array([.5, 1.]), branch(tied)["log_probabilities"], 0., 1.)
    assert result["state"] == 2 and result["exact_top_count"] == 2


def test_pooling_is_not_a_correctness_upper_bound():
    logits = np.full((2, 24), -10.)
    logits[0, [0, 1]] = [.1, 0.]
    logits[1, [0, 1]] = [0., 10.]
    result = p.analyze_record([0., .9], same_branches(logits), [(0., 1., "C:maj")], 1.)
    row = result["spans"][0]["methods"]["E_plus_P"]
    assert row["original_correct_seconds"] == .9 and row["pooled_correct_seconds"] == 0
    assert row["correct_seconds_delta"] == -.9


def test_all_eight_combinations_are_preserved_without_oracle_selection():
    logits = np.zeros((1, 24))
    good = logits.copy(); good[0, 0] = 1.
    bad = logits.copy(); bad[0, 1] = 1.
    records = []
    for pattern in p.PATTERNS[:-1]:
        branches = {m: branch(good if bit == "1" else bad) for m, bit in zip(p.METHODS, pattern)}
        record = p.analyze_record([0.], branches, [(0., 1., "C:maj")], 1.)
        assert record["spans"][0]["combination"] == pattern
        record.update(id=pattern, evaluation_group=pattern)
        records.append(record)
    summary = p.aggregate(records)
    assert all(summary["combinations"][v]["spans"] == 1 for v in p.PATTERNS[:-1])
    assert summary["combinations"]["undefined"]["spans"] == 0
    assert all(summary["methods"][m]["correct_poolable_spans"] == 4 for m in p.METHODS)
