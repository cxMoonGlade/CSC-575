"""Checks for the post-presentation comparison on fixed network outputs."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/standard_chroma"))
from error_analysis import run_types, selective_path


def scores(labels, gaps):
    network = np.zeros((len(labels), 24))
    network[np.arange(len(labels)), labels] = gaps
    return network


@pytest.mark.parametrize("labels, gaps, replacement, expected", [
    ([0, 1, 0], [.7, .1, .6], 0, 0),
    ([0, 1, 2], [.7, .1, .6], 2, 2),
    ([0, 1, 2], [.7, .1, .6], 3, 1),
    ([0, 1, 2], [.7, .6, .6], 2, 1),
    ([0, 1, 1], [.7, .1, .6], 0, 1),
    ([0, 1, 0], [.7, .6, .4], 0, 1),
])
def test_only_weak_isolated_strums_with_neighbor_support(labels, gaps, replacement, expected):
    result = selective_path(scores(labels, gaps), [5, replacement, 5])
    assert list(result) == [labels[0], expected, labels[-1]]


def test_use_the_score_gap_and_keep_original_neighbors():
    network = scores([0, 1, 2, 3], [.6, .9, .8, .7])
    network[1, 4] = .89
    assert list(selective_path(network, [5, 2, 3, 4])) == [0, 2, 2, 3]


@pytest.mark.parametrize("labels", [[], [1], [1, 2]])
def test_no_interior_event(labels):
    assert list(selective_path(scores(labels, [.4] * len(labels)), [5] * len(labels))) == labels


def test_run_lengths_separate_single_endpoints():
    actual = run_types([.2, 1, 2, 3, 4], [0, 1, 1, 2, 3], 5)
    assert [v[2] for v in actual] == ["endpoint", "repeated", "repeated", "isolated", "endpoint"]
    assert actual[0][0] == .2 and actual[-1][1] == 5
