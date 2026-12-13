"""Keep local acceptance and range transfer costs distinct in synthetic summaries."""
import copy
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("acquisition_audit_r2_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_acquisition_audit_r2.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def costs(wall, requests, payload):
    return {"all_attempt_network": {"requests": requests, "retries": 0, "payload_bytes": payload, "retry_wait_seconds": 0},
            "all_attempt_process_wall_seconds": wall, "measured_process_wall_seconds": wall,
            "measured_user_seconds": 1., "measured_system_seconds": .2, "max_rss_kbytes_across_attempts": 100.}


def test_idmt_source_branch_crc_helper_checks_bytes_without_network():
    source = {"size": 9, "crc32": "cbf43926"}
    audit.verify_member_bytes(b"123456789", source)
    for raw in (b"123456788", b"1234567890"):
        with pytest.raises(AssertionError, match="IDMT bytes"):
            audit.verify_member_bytes(raw, source)


def test_range_costs_are_added_to_failed_attempts_not_replaced_by_zero_receipt():
    base = costs(8., 5, 123)
    recovery = {"status": "passed", "eligible_to_local_accept": True, "selected_idmt_records": 128, "costs": costs(4., 1, 1000)}
    result = audit.combine_costs(base, recovery)
    assert result["all_acquisition_network_including_recovery"]["requests"] == 6
    assert result["all_acquisition_network_including_recovery"]["payload_bytes"] == 1123
    assert result["all_acquisition_attempt_process_wall_seconds_including_recovery"] == 12
    assert result["range_cache_slices_count_as_network_requests"] is False


def test_unknown_prior_cost_remains_unknown_and_partial_recovery_is_rejected():
    base = costs(8., 5, 123)
    base["all_attempt_process_wall_seconds"] = None
    recovery = {"status": "passed", "eligible_to_local_accept": True, "selected_idmt_records": 128, "costs": costs(4., 1, 1000)}
    result = audit.combine_costs(base, recovery)
    assert result["all_acquisition_attempt_process_wall_seconds_including_recovery"] is None
    assert result["measured_acquisition_process_wall_seconds_including_recovery"] == 12
    for field, value in (("status", "partial"), ("eligible_to_local_accept", False), ("selected_idmt_records", 127)):
        wrong = copy.deepcopy(recovery)
        wrong[field] = value
        with pytest.raises(AssertionError):
            audit.combine_costs(base, wrong)


def test_attempt_costs_ignore_mutable_root_aliases_but_keep_archived_failures(tmp_path):
    data = tmp_path / "data"
    failed, success = data / "attempts/failed", data / "attempts/success"
    failed.mkdir(parents=True)
    success.mkdir()
    (failed / "events.jsonl").write_text("")
    (failed / "failure.json").write_text(json.dumps({"network_events": []}))
    complete = {"event": "record_complete", "record_id": "A", "record_wall_seconds": 1.}
    (success / "events.jsonl").write_text(json.dumps(complete) + "\n")
    timing = "wall_seconds=3\nuser_seconds=1\nsystem_seconds=0.2\nmaximum_rss_kb=100\nexit_status={}\n"
    (failed / "acquisition_process_time.txt").write_text(timing.format(1))
    (data / "local_acceptance_process_time.txt").write_text(timing.format(0))
    (data / "acquisition_process_time.txt").write_text("stale mutable alias, not an attempt")
    receipt = {"attempt_log": "data/attempts/success/events.jsonl", "process_time_path": "data/local_acceptance_process_time.txt",
               "network_requests": [], "costs": {"payload_bytes": 0, "requests": 0, "retries": 0, "retry_wait_seconds": 0},
               "records": [{"id": "A", "acquisition": {"reused": True, "payload_bytes": 0, "requests": 0, "retries": 0}}]}
    inputs = audit.Inputs(tmp_path)
    result = audit.attempt_costs_archived(inputs, data, receipt)
    assert result["all_attempt_process_wall_seconds"] == 6 and not result["warnings"]
    assert "data/acquisition_process_time.txt" not in inputs.hashes


def test_recovery_link_rejects_later_attempts_and_misattributed_process_logs(tmp_path):
    recovery, folder = tmp_path / "recovery", tmp_path / "audit"
    attempt = recovery / "attempts/range_1"
    attempt.mkdir(parents=True)
    folder.mkdir()
    freeze, timer = recovery / "freeze.json", attempt / "process_time.txt"
    freeze.write_text("{}")
    timer.write_text("wall_seconds=3\nuser_seconds=1\nsystem_seconds=0.2\nmaximum_rss_kb=100\nexit_status=0\n")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    run = {"status": "passed", "eligible_to_local_accept": True, "selected_idmt_records": 128,
           "selection_sha256": "selected", "selection_freeze_sha256": "frozen",
           "recovery_freeze_path": str(freeze), "recovery_freeze_sha256": digest(freeze),
           "costs": {"attempts": [{"id": "range_1", "status": "complete", "process_time_path": str(timer),
                                   "process_time_sha256": digest(timer), "process_time": audit.parse_gnu_time(timer.read_text())}]}}
    (folder / "input_hashes.json").write_text(json.dumps({str(freeze): digest(freeze), str(timer): digest(timer)}))
    (folder / "run.json").write_text(json.dumps(run))
    audit.verify_recovery_link(audit.Inputs(tmp_path), folder, "selected", "frozen")
    wrong = copy.deepcopy(run)
    wrong["costs"]["attempts"][0]["process_time_path"] = str(recovery / "process_time.txt")
    (folder / "run.json").write_text(json.dumps(wrong))
    with pytest.raises(AssertionError, match="own attempt"):
        audit.verify_recovery_link(audit.Inputs(tmp_path), folder, "selected", "frozen")
    (folder / "run.json").write_text(json.dumps(run))
    (recovery / "attempts/later_failed_attempt").mkdir()
    with pytest.raises(AssertionError, match="omits or duplicates"):
        audit.verify_recovery_link(audit.Inputs(tmp_path), folder, "selected", "frozen")


def test_local_acceptance_must_bind_audit_receipt_frozen_wrapper_and_zero_network(tmp_path):
    folder = tmp_path / "range_audit"
    folder.mkdir()
    (folder / "run.json").write_text("{}")
    (folder / "input_hashes.json").write_text("{}")
    program = tmp_path / "accept.py"
    program.write_text("# synthetic frozen wrapper\n")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    frozen = tmp_path / "freeze.json"
    frozen.write_text(json.dumps({"sources": {str(program): digest(program)}}))
    event = tmp_path / "events.jsonl"
    event.write_text("")
    timer = tmp_path / "time.txt"
    timer.write_text("wall_seconds=3\nuser_seconds=1\nsystem_seconds=0.2\nmaximum_rss_kb=100\nexit_status=0\n")
    binding = {"range_audit": str(folder), "range_audit_run_sha256": digest(folder / "run.json"),
               "range_audit_inputs_sha256": digest(folder / "input_hashes.json"), "recovery_freeze": str(frozen),
               "recovery_freeze_sha256": digest(frozen), "local_acceptance_program": str(program),
               "local_acceptance_program_sha256": digest(program)}
    common = {"selection_sha256": "selected", "selection_freeze_sha256": "frozen", "attempt_log": str(event),
              "attempt_log_sha256": digest(event), "process_time_path": str(timer), "transport_recovery": binding}
    receipt = {**common, "network_requests": [], "costs": {"requests": 0, "payload_bytes": 0, "retries": 0},
               "records": [{"acquisition": {"reused": True}} for _ in range(210)], "input_sha256": {}}
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    acceptance = {**common, "status": "complete", "records": 210, "reused_records": 210, "network_denied": True,
                  "network_requests": 0, "payload_bytes": 0, "receipt": str(path), "receipt_sha256": digest(path)}
    audit.validate_acceptance_link(acceptance, receipt, folder, audit.Inputs(tmp_path))
    for field, value in (("network_denied", False), ("reused_records", 209), ("network_requests", 1)):
        with pytest.raises(AssertionError):
            audit.validate_acceptance_link({**acceptance, field: value}, receipt, folder, audit.Inputs(tmp_path))
