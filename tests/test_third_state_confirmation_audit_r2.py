"""Verify the added cost-chain requirement without reading prospective outputs."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("confirmation_audit_r2_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_confirmation_audit_r2.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_confirmation_requires_the_verified_range_cost_chain(tmp_path, monkeypatch):
    folder, recovery_folder = tmp_path / "acquisition", tmp_path / "recovery"
    folder.mkdir()
    recovery_folder.mkdir()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ("run.json", "input_hashes.json"):
        (recovery_folder / name).write_text("{}")
    receipt, acceptance_path = tmp_path / "receipt.json", tmp_path / "acceptance.json"
    receipt.write_text("{}")
    acceptance_path.write_text("{}")
    base_costs = {"all_attempt_network": {"requests": 2, "retries": 0, "payload_bytes": 100, "retry_wait_seconds": 0},
                  "all_attempt_process_wall_seconds": 3., "measured_process_wall_seconds": 3.,
                  "measured_user_seconds": 1., "measured_system_seconds": .2, "max_rss_kbytes_across_attempts": 100.}
    recovery = {"status": "passed", "eligible_to_local_accept": True, "selected_idmt_records": 128, "costs": copy.deepcopy(base_costs)}
    costs = {**base_costs, **audit.combine_costs(base_costs, recovery),
             "independent_range_recovery_audit": {"path": str(recovery_folder), "run_sha256": digest(recovery_folder / "run.json"),
                                                  "input_hashes_sha256": digest(recovery_folder / "input_hashes.json")},
             "local_acceptance_run": {"path": str(acceptance_path), "sha256": digest(acceptance_path)}}
    document = {"schema": "third_state_acquisition_audit_r2_v1", "selection_sha256": "selected",
                "selection_freeze_sha256": "frozen", "costs": costs}
    (folder / "run.json").write_text(json.dumps(document))
    original_result = {"inputs": {}, "costs": {}, "audit": {}, "source_provenance": {"acquisition_receipt_path": str(receipt)}}
    monkeypatch.setattr(audit.original, "audit", lambda *args: copy.deepcopy(original_result))
    monkeypatch.setattr(audit, "verify_recovery_link", lambda *args: recovery)
    calls = []
    monkeypatch.setattr(audit, "validate_acceptance_link", lambda *args: calls.append(args))
    result = audit.audit(tmp_path / "study", True, {}, folder)
    assert result["audit"]["range_recovery_and_local_acceptance_cost_chain_verified"] and len(calls) == 1
    bad = copy.deepcopy(document)
    bad["costs"]["all_acquisition_network_including_recovery"]["payload_bytes"] = 0
    (folder / "run.json").write_text(json.dumps(bad))
    with pytest.raises(AssertionError):
        audit.audit(tmp_path / "study", True, {}, folder)
    bad = {**document, "schema": "original_acquisition_audit"}
    (folder / "run.json").write_text(json.dumps(bad))
    with pytest.raises(AssertionError, match="requires the range-recovery acquisition audit"):
        audit.audit(tmp_path / "study", True, {}, folder)
