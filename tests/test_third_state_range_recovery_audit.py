"""Exercise saved-range integrity checks using synthetic ZIP bytes only."""
import copy
import importlib.util
import io
from pathlib import Path
import struct
import wave
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("range_recovery_independent_audit_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_range_recovery_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, 44100, 4410, "NONE", "none"))
        stream.writeframes(b"\0\0" * 4410)
    return buffer.getvalue()


def fixture(extra_name="set/annotation/notes.csv"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("set/audio/a.wav", wav_bytes())
        stream.writestr("set/annotation/", b"")
        stream.writestr(extra_name, b"source metadata")
        stream.writestr("set/audio/b.wav", wav_bytes())
    raw = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as stream:
        entries = [{"name": row.filename, "header_offset": row.header_offset, "compress_type": row.compress_type,
                    "compressed_size": row.compress_size, "size": row.file_size, "crc32": f"{row.CRC:08x}"}
                   for row in stream.infolist()]
        end = stream.start_dir
    selected = [{"id": str(i), "audio": f"{i}.wav", "source": {**row, "archive_path": row["name"]}}
                for i, row in enumerate(entries) if row["name"] in ("set/audio/a.wav", "set/audio/b.wav")]
    return raw[:end], entries, selected


def test_complete_range_and_member_integrity_without_model_or_sample_analysis():
    raw, entries, selected = fixture()
    rows, outputs = audit.unpack_range(raw, 0, entries, selected)
    assert len(rows) == 4 and len(outputs) == 2
    assert rows[-1]["end_exclusive"] == len(raw)
    assert outputs["0"]["header"]["frames"] == 4410


def test_unselected_audio_is_rejected_even_inside_annotation_directory():
    raw, entries, selected = fixture("set/annotation/hidden.wav")
    with pytest.raises(AssertionError, match="Unselected content"):
        audit.unpack_range(raw, 0, entries, selected)


def test_range_headers_crc_and_exact_partition_are_checked():
    raw, entries, selected = fixture()
    for broken in (raw[:-1], raw + b"extra", b"XX" + raw[2:]):
        with pytest.raises((AssertionError, ValueError)):
            audit.unpack_range(broken, 0, entries, selected)
    wrong = copy.deepcopy(entries)
    wrong[1]["header_offset"] += 1
    with pytest.raises(AssertionError, match="partition"):
        audit.unpack_range(raw, 0, wrong, selected)
    broken = bytearray(raw)
    struct.pack_into("<H", broken, 6, 8)
    with pytest.raises(AssertionError, match="flags"):
        audit.unpack_range(broken, 0, entries, selected)
    wrong = copy.deepcopy(entries)
    wrong[0]["crc32"] = "00000000"
    with pytest.raises(AssertionError, match="central"):
        audit.unpack_range(raw, 0, wrong, selected)


def test_network_costs_count_failed_retry_bytes_and_reject_new_source_or_range():
    spec = {"url": "same-source", "start": 100, "end_inclusive": 199, "bytes": 100, "archive_bytes": 500}
    fail = {"url": "same-source", "start": 100, "expected_bytes": 100, "attempt": 1, "retry": False,
            "payload_bytes": 17, "success": False, "retry_wait_seconds": 1.2}
    success = {**fail, "attempt": 2, "retry": True, "payload_bytes": 100, "success": True,
               "status": 206, "content_range": "bytes 100-199/500", "retry_wait_seconds": 0}
    costs = audit.network_costs([fail, success], spec)
    assert costs == {"requests": 2, "retries": 1, "payload_bytes": 117, "retry_wait_seconds": 1.2}
    assert audit.network_costs([], spec)["payload_bytes"] == 0
    for key, value in (("url", "new-source"), ("start", 101), ("content_range", "bytes 100-199/501")):
        wrong = {**success, key: value}
        with pytest.raises(AssertionError):
            audit.network_costs([fail, wrong], spec)
