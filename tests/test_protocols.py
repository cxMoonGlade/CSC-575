"""Verify the frozen study inputs that ship with the report."""

import json

from chordrec import controlled, seventh_study
from chordrec.run import ROOT


def test_synthetic_protocols_match_sources_and_designs():
    controlled.verify(ROOT / "results/controlled_study")
    seventh_study.verify(ROOT / "results/seventh_extension")


def test_neural_protocol_matches_sources_and_selections():
    freeze = json.loads((ROOT / "results/strumming_comparison/confirmation_freeze.json").read_text())
    for path, expected in freeze["sources"].items():
        # The data loader builds the manifest when the dataset is installed.
        if path != "docs/datasets/klangio_gst/manifest.json":
            assert controlled.sha256(ROOT / path) == expected, path
