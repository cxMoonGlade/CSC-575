"""Independent acquisition-audit semantics using local synthetic material."""
import importlib.util
import io
import json
from pathlib import Path
import wave
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("acquisition_independent_audit_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_acquisition_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def gnu_time(wall="0:02.00", status=1):
    return (f"Command being timed: test\nUser time (seconds): 0.10\nSystem time (seconds): 0.02\n"
            f"Elapsed (wall clock) time (h:mm:ss or m:ss): {wall}\n"
            f"Maximum resident set size (kbytes): 1024\nExit status: {status}\n")


def test_gnu_time_preserves_whole_minutes_and_rejects_missing_or_combined_runs():
    assert audit.parse_gnu_time(gnu_time("1:02:03.50"))["wall_seconds"] == 3723.5
    assert audit.parse_gnu_time(gnu_time("12:03.50"))["wall_seconds"] == 723.5
    with pytest.raises(ValueError):
        audit.parse_gnu_time(gnu_time().replace("Exit status: 1\n", ""))
    with pytest.raises(ValueError):
        audit.parse_gnu_time(gnu_time() + gnu_time())


def test_independent_wave_header_does_not_read_samples():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 44100, 4410, "NONE", "none"))
        output.writeframes(b"\x01\x00" * 4410)
    header = audit.wav_header(buffer.getvalue())
    assert header["frames"] == 4410 and header["duration_seconds"] == .1


def test_direct_zip_directory_parser_and_cache_hash(tmp_path):
    import hashlib
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.writestr("synthetic/test.wav", b"test bytes")
    raw = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        offset = archive.start_dir
        item = archive.getinfo("synthetic/test.wav")
    central = raw[offset:raw.rfind(b"PK\x05\x06")]
    (tmp_path / "tail.bin").write_bytes(raw)
    (tmp_path / "central.bin").write_bytes(central)
    source = {"archive_bytes": len(raw), "directory_members_verified": 1, "directory_cache": {
        "zip_tail": {"path": "tail.bin", "bytes": len(raw), "offset": 0, "sha256": hashlib.sha256(raw).hexdigest()},
        "zip_central": {"path": "central.bin", "bytes": len(central), "offset": offset, "sha256": hashlib.sha256(central).hexdigest()}}}
    members = audit.zip_directory(audit.Inputs(tmp_path), source)
    assert members[item.filename]["size"] == 10
    assert members[item.filename]["crc32"] == f"{item.CRC:08x}"
    (tmp_path / "central.bin").write_bytes(central + b"changed")
    with pytest.raises(AssertionError, match="Hash mismatch"):
        audit.zip_directory(audit.Inputs(tmp_path), source)


def attempt_fixture(tmp_path):
    data = tmp_path / "data"
    attempts = data / "attempts"
    request = {"attempt": 1, "retry": False, "payload_bytes": 100, "record_id": "A"}
    complete = {"event": "record_complete", "record_id": "A", "record_wall_seconds": 1.0}
    for name in ("failed_1", "failed_2", "success"):
        folder = attempts / name
        folder.mkdir(parents=True)
        events = [complete] if name == "success" else [request, complete]
        (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        if name != "success":
            (folder / "failure.json").write_text(json.dumps({"network_events": events}))
            (folder / "process_time.txt").write_text(gnu_time())
    # Same-attempt copy is not another run; the two failed attempts still count twice.
    (attempts / "failed_1" / "process_time_copy.txt").write_text(gnu_time())
    (data / "acquisition_process_time.txt").write_text(gnu_time("0:03.00", 0))
    receipt = {"attempt_log": "data/attempts/success/events.jsonl", "process_time_path": "data/acquisition_process_time.txt",
               "network_requests": [], "costs": {"payload_bytes": 0, "requests": 0, "retries": 0, "retry_wait_seconds": 0},
               "records": [{"id": "A", "acquisition": {"reused": True, "payload_bytes": 0, "requests": 0, "retries": 0}}]}
    return data, receipt


def test_failed_attempts_and_identical_separate_logs_are_not_discarded(tmp_path):
    data, receipt = attempt_fixture(tmp_path)
    costs = audit.attempt_costs(audit.Inputs(tmp_path), data, receipt)
    assert len(costs["attempts"]) == 3
    assert costs["all_attempt_network"]["payload_bytes"] == 200
    assert costs["all_attempt_network"]["requests"] == 2
    assert costs["all_attempt_process_wall_seconds"] == 7
    assert not costs["warnings"]


def test_missing_failed_time_is_explicitly_unknown_not_zero(tmp_path):
    data, receipt = attempt_fixture(tmp_path)
    (data / "attempts/failed_2/process_time.txt").unlink()
    costs = audit.attempt_costs(audit.Inputs(tmp_path), data, receipt)
    assert costs["all_attempt_process_wall_seconds"] is None
    assert costs["measured_process_wall_seconds"] == 5
    assert any("failed_2" in warning for warning in costs["warnings"])
    assert costs["all_attempt_network"]["payload_bytes"] == 200


def test_partial_costs_need_no_success_receipt_and_keep_inflight_unknown(tmp_path):
    data = tmp_path / "data"
    folder = data / "attempts" / "only_attempt"
    folder.mkdir(parents=True)
    events = [{"attempt": 1, "retry": False, "payload_bytes": 17, "record_id": "A"}]
    (folder / "events.jsonl").write_text(json.dumps(events[0]) + "\n")
    costs = audit.attempt_costs(audit.Inputs(tmp_path), data)
    assert costs["attempts"][0]["status"] == "unterminated"
    assert costs["all_attempt_process_wall_seconds"] is None
    assert costs["all_attempt_network"]["payload_bytes"] == 17
    (folder / "failure.json").write_text(json.dumps({"network_events": events}))
    (data / "acquisition_process_time.txt").write_text(gnu_time("0:03.00", 1))
    (folder / "acquisition_process_time.txt").write_text(gnu_time("0:03.00", 1))
    costs = audit.attempt_costs(audit.Inputs(tmp_path), data)
    assert costs["attempts"][0]["status"] == "failed"
    assert costs["all_attempt_process_wall_seconds"] == 3
    assert not costs["warnings"]


def test_saved_directory_preflight_reads_only_existing_metadata():
    selection = json.loads((ROOT / "docs/datasets/whole_change_confirmation/selection.json").read_text())
    members = audit.zip_directory(audit.Inputs(), selection["sources"]["idmt"])
    assert len(members) == 4292
    for row in selection["records"]:
        if row["dataset"] == "idmt":
            assert members[row["source"]["archive_path"]]["crc32"] == row["source"]["crc32"]
