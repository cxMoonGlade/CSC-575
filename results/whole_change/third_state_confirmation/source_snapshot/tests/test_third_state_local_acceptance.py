"""Preserve original receipt evidence when adding recovery provenance."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/third_state_local_acceptance.py"
SPEC = importlib.util.spec_from_file_location("local_acceptance", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_recovery_metadata_preserves_source_records_and_original_inputs():
    receipt = {"input_sha256": {"original": "a"}, "records": [{"id": "fixed", "source": "original"}],
               "selection_sha256": "frozen", "network_requests": [], "costs": {"payload_bytes": 0},
               "process_time_path": "previous_attempt"}
    before = deepcopy(receipt)
    result = MODULE.publication_metadata(receipt, {"network_policy": "deny"},
                                         {"original": "a", "recovery": "b"},
                                         MODULE.DATA / "local_acceptance_process_time.txt")
    assert receipt == before
    assert result["records"] == before["records"]
    assert result["selection_sha256"] == before["selection_sha256"]
    assert result["costs"] == before["costs"]
    assert result["input_sha256"] == {"original": "a", "recovery": "b"}
    assert result["process_time_path"].endswith("/local_acceptance_process_time.txt")


def test_recovery_cannot_replace_a_previously_frozen_input():
    with pytest.raises(ValueError, match="cannot replace"):
        MODULE.publication_metadata({"input_sha256": {"original": "a"}}, {},
                                    {"original": "different"}, MODULE.DATA / "local_acceptance_process_time.txt")
