"""Acquisition integrity and accounting, using temporary bytes and fake HTTP only."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import urllib.error
import wave
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("third_state_acquire_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_acquire.py")
acquire = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acquire)


def wav_bytes(rate=44100):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, rate, rate // 4, "NONE", "not compressed"))
        output.writeframes(b"\0\0" * (rate // 4))
    return stream.getvalue()


class Response(io.BytesIO):
    def __init__(self, data, *, status=200, headers=None):
        super().__init__(data)
        self.status, self.headers = status, headers or {}

    def geturl(self):
        return "https://example.invalid/checked-bytes"


def zip_fixture(tmp_path, data):
    stream = io.BytesIO()
    name = "dataset/test.wav"
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, data)
    raw = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        item = archive.getinfo(name)
        offset = archive.start_dir
    cache = tmp_path / "directory.bin"
    cache.write_bytes(raw[offset:])
    source = {"kind": "zip_member", "archive_path": name, "size": item.file_size,
              "compressed_size": item.compress_size, "crc32": f"{item.CRC:08x}",
              "header_offset": item.header_offset, "compress_type": item.compress_type}
    metadata = {"url": "https://example.invalid/zip", "archive_bytes": len(raw),
                "directory_members_verified": 1, "published_full_archive_md5": "unverified",
                "directory_cache": {"zip_tail": {"path": str(cache), "offset": offset,
                    "bytes": len(raw) - offset, "sha256": acquire.sha256(cache)}}}
    return raw, source, metadata


def fake_open_for(raw, wav=None):
    def opener(request, timeout):
        if request.get_header("Range"):
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
            return Response(raw[start:end + 1], status=206,
                            headers={"Content-Range": f"bytes {start}-{end}/{len(raw)}"})
        return Response(wav)
    return opener


def test_atomic_publication_preserves_existing_files_and_rejects_escape(tmp_path):
    data_root = tmp_path / "new"
    target = data_root / "audio" / "a.wav"
    assert acquire.atomic_new(target, b"first", data_root, tmp_path)
    assert not acquire.atomic_new(target, b"first", data_root, tmp_path)
    with pytest.raises(FileExistsError):
        acquire.atomic_new(target, b"different", data_root, tmp_path)
    assert target.read_bytes() == b"first"
    with pytest.raises(ValueError, match="outside"):
        acquire.atomic_new(tmp_path / "old", b"x", data_root, tmp_path)
    (data_root / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        acquire.atomic_new(data_root / "link" / "old", b"x", data_root, tmp_path)
    assert not list(data_root.rglob("*.partial"))


@pytest.mark.parametrize("response", [
    lambda: Response(b"abcd", status=200),
    lambda: Response(b"abcd", status=206, headers={"Content-Range": "bytes 0-3/20"}),
    lambda: Response(b"abc", status=206, headers={"Content-Range": "bytes 2-5/20"}),
])
def test_bad_range_or_truncation_stops_without_integrity_retry(tmp_path, response):
    transfer = acquire.Transfer(tmp_path / "log.jsonl", opener=lambda *a, **k: response())
    with pytest.raises(ValueError):
        transfer.get("https://example.invalid", "test", start=2, length=4, total=20)
    assert len(transfer.events) == 1
    assert transfer.events[0]["success"] is False


def test_transport_retry_and_payload_accounting(tmp_path, monkeypatch):
    attempts = []
    waits = []
    monkeypatch.setattr(acquire.time, "sleep", waits.append)
    def opener(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.URLError("temporary failure")
        return Response(b"okay")
    transfer = acquire.Transfer(tmp_path / "log.jsonl", opener=opener)
    assert transfer.get("https://example.invalid", "test", length=4) == b"okay"
    assert [e["payload_bytes"] for e in transfer.events] == [0, 4]
    assert [e["retry"] for e in transfer.events] == [False, True]
    assert waits == [1.0]


def test_retry_after_is_respected_or_stops_without_a_fast_retry(tmp_path, monkeypatch):
    waits, attempts = [], []
    monkeypatch.setattr(acquire.time, "sleep", waits.append)
    def opener(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.HTTPError("https://example.invalid", 429, "busy", {"Retry-After": "3"}, None)
        return Response(b"okay")
    transfer = acquire.Transfer(tmp_path / "log.jsonl", opener=opener)
    assert transfer.get("https://example.invalid", "test", length=4) == b"okay"
    assert waits == [3.0]
    def long_wait(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.invalid", 503, "busy", {"Retry-After": "120"}, None)
    transfer = acquire.Transfer(tmp_path / "long.jsonl", opener=long_wait)
    with pytest.raises(urllib.error.HTTPError):
        transfer.get("https://example.invalid", "test", length=4)
    assert len(transfer.events) == 1 and transfer.events[0]["retry_wait_requested_seconds"] == 120
    assert waits == [3.0]


def test_member_local_header_crc_and_directory_validation(tmp_path):
    data = wav_bytes()
    raw, source, metadata = zip_fixture(tmp_path, data)
    checked = acquire.validate_archive(metadata, [{"dataset": "idmt", "id": "test", "source": source}], tmp_path)
    assert checked["directory_members"] == 1 and not checked["full_archive_md5_verified"]
    transfer = acquire.Transfer(tmp_path / "log.jsonl", opener=fake_open_for(raw))
    assert acquire.fetch_member(source, metadata, transfer, "test") == data
    assert len(transfer.events) == 2
    assert sum(e["payload_bytes"] for e in transfer.events) == 30 + len(source["archive_path"]) + source["compressed_size"]
    changed = dict(source, crc32="00000000")
    with pytest.raises(ValueError, match="member differs"):
        acquire.validate_archive(metadata, [{"dataset": "idmt", "id": "test", "source": changed}], tmp_path)
    with pytest.raises(ValueError, match="CRC32"):
        acquire.verify_source(data[:-1] + b"x", source)
    Path(metadata["directory_cache"]["zip_tail"]["path"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="cache differs"):
        acquire.validate_archive(metadata, [], tmp_path)


def test_git_header_and_reference_checks_do_not_decode_audio(tmp_path, monkeypatch):
    import soundfile as sf
    from chordrec.strum_data import git_blob_sha
    data = wav_bytes()
    source = {"kind": "git_blob", "bytes": len(data), "git_blob": git_blob_sha(data)}
    assert acquire.verify_source(data, source)["git_blob_verified"]
    with pytest.raises(ValueError, match="Git blob"):
        acquire.verify_source(data[:-1], source)
    monkeypatch.setattr(sf, "read", lambda *a, **k: pytest.fail("Waveform decoding is forbidden during acquisition"))
    assert acquire.inspect_header(data)["frames"] == 11025
    with pytest.raises(ValueError, match="header"):
        acquire.inspect_header(wav_bytes(22050))
    annotation = tmp_path / "unsupported.csv"
    annotation.write_text("0.1,1.1:C79\n0.2,1.2\n1,1\n1,1\n4,4\n")
    row = {"dataset": "idmt", "annotation": str(annotation), "annotation_sha256": acquire.sha256(annotation)}
    assert acquire.inspect_reference(row, .25)[0] == [[.1, .2, "X"]]
    with pytest.raises(ValueError, match="outside"):
        acquire.inspect_reference(row, .15)


def synthetic_selection(tmp_path):
    from chordrec.strum_data import git_blob_sha
    data_root = tmp_path / "new"
    data_root.mkdir()
    data = wav_bytes()
    raw, member, archive = zip_fixture(tmp_path, data)
    strums = tmp_path / "reference.strums"
    strums.write_text("0.1 D C-major\n0.2 U C-major\n")
    csv = tmp_path / "reference.csv"
    csv.write_text("0.1,1.1:C79\n0.2,1.2\n1,1\n1,1\n4,4\n")
    git = {"kind": "git_blob", "url": "https://example.invalid/wav", "bytes": len(data), "git_blob": git_blob_sha(data)}
    rows = []
    for index in range(41):
        group = f"recording_{index}"
        for channel in ("phone", "line"):
            name = f"{group}_{channel}"
            rows.append(dict(id=name, dataset="klangio", group_id=group, recording=group, channel=channel,
                             cohort="klangio_primary" if index < 40 else "klangio_constant_control",
                             piece_id=None, tempo=None, source=git, annotation=strums.name,
                             annotation_sha256=acquire.sha256(strums), audio=f"new/audio/{name}.wav",
                             duration_seconds=None, audio_sha256=None, sample_rate=None))
    for index in range(64):
        group = f"piece_{index}"
        for tempo in ("slow", "fast"):
            name = f"idmt_{tempo}_{group}"
            rows.append(dict(id=name, dataset="idmt", group_id=group, recording=name, channel="ibanez",
                             cohort="idmt_ibanez", piece_id=group, tempo=tempo, source=member,
                             annotation=csv.name, annotation_sha256=acquire.sha256(csv),
                             audio=f"new/audio/{name}.wav", duration_seconds=None, audio_sha256=None, sample_rate=None))
    protocol = tmp_path / "protocol.md"
    protocol.write_text("Synthetic test protocol\n")
    method = tmp_path / "method.py"
    method.write_text("# synthetic source hash\n")
    inputs = {p.name: acquire.sha256(p) for p in (strums, csv, tmp_path / "directory.bin")}
    selection = {"schema": "third_state_confirmation_selection_v1", "records": rows,
                 "input_sha256": inputs, "sources": {"idmt": archive}}
    selection_path = data_root / "selection.json"
    selection_path.write_bytes(acquire.json_bytes(selection))
    freeze = {"selection_path": "new/selection.json", "selection_sha256": acquire.sha256(selection_path),
              "protocol_path": "protocol.md", "protocol_sha256": acquire.sha256(protocol),
              "sources": {"method.py": acquire.sha256(method)}, "input_sha256": inputs}
    freeze_path = data_root / "selection_freeze.json"
    freeze_path.write_bytes(acquire.json_bytes(freeze))
    return data_root, selection_path, freeze_path, selection, data, raw


def test_full_210_fake_acquisition_retains_zero_support_and_exact_pairs(tmp_path, monkeypatch):
    data_root, selection_path, freeze_path, selection, data, raw = synthetic_selection(tmp_path)
    monkeypatch.setattr(acquire.urllib.request, "urlopen", fake_open_for(raw, data))
    receipt = acquire.acquire(selection_path, freeze_path, root=tmp_path, data_root=data_root)
    assert len(receipt["records"]) == 210
    assert all(r["reference_intervals"] == [[.1, .2, "X"]] for r in receipt["records"] if r["dataset"] == "idmt")
    assert receipt["costs"]["requests"] == 82 + 2 * 128
    assert receipt["costs"]["payload_bytes"] == sum(e["payload_bytes"] for e in receipt["network_requests"])
    assert not receipt["archive_validation"]["full_archive_md5_verified"]
    assert json.loads(selection_path.read_text()) == selection
    receipt_path = data_root / "acquisition_receipt.json"
    with pytest.raises(FileNotFoundError):
        acquire.validate_receipt(selection_path, freeze_path, receipt_path, root=tmp_path, data_root=data_root)
    (data_root / "acquisition_process_time.txt").write_text("Elapsed (wall clock) time: 0:00.10\nExit status: 0\n")
    assert len(acquire.validate_receipt(selection_path, freeze_path, receipt_path, root=tmp_path, data_root=data_root)["records"]) == 210
    target = tmp_path / receipt["records"][0]["audio"]
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="audio hash"):
        acquire.validate_receipt(selection_path, freeze_path, receipt_path, root=tmp_path, data_root=data_root)


def test_failure_leaves_log_and_does_not_replace_a_mismatching_file(tmp_path, monkeypatch):
    data_root, selection_path, freeze_path, selection, data, raw = synthetic_selection(tmp_path)
    target = tmp_path / selection["records"][0]["audio"]
    target.parent.mkdir()
    target.write_bytes(b"old different file")
    monkeypatch.setattr(acquire.urllib.request, "urlopen", lambda *a, **k: pytest.fail("Existing mismatch must not trigger replacement"))
    with pytest.raises(ValueError, match="Git blob"):
        acquire.acquire(selection_path, freeze_path, workers=1, root=tmp_path, data_root=data_root)
    assert target.read_bytes() == b"old different file"
    assert not (data_root / "acquisition_receipt.json").exists()
    failures = list((data_root / "attempts").glob("*/failure.json"))
    assert len(failures) == 1
    failure = json.loads(failures[0].read_text())
    assert failure["status"] == "failed" and failure["network_events"][0]["event"] == "record_failed"


def test_pair_and_freeze_changes_are_rejected_before_http(tmp_path):
    data_root, selection_path, freeze_path, selection, _, _ = synthetic_selection(tmp_path)
    acquire.check_selection_freeze(selection_path, freeze_path, tmp_path, data_root)
    changed = copy.deepcopy(selection["records"])
    changed[0]["header"] = {"frames": 10, "sample_rate": 44100}
    changed[1]["header"] = {"frames": 11, "sample_rate": 44100}
    with pytest.raises(ValueError, match="Channel header"):
        acquire.validate_pairs(changed)
    with pytest.raises(ValueError, match="cohort sizes"):
        acquire.validate_pairs(changed[:-1])
    (tmp_path / "method.py").write_text("changed\n")
    with pytest.raises(ValueError, match="Hash mismatch"):
        acquire.check_selection_freeze(selection_path, freeze_path, tmp_path, data_root)


def test_real_selection_preflight_is_metadata_only():
    selection = json.loads((ROOT / "docs/datasets/whole_change_confirmation/selection.json").read_text())
    acquire.validate_pairs(selection["records"])
    checked = acquire.validate_archive(selection["sources"]["idmt"], selection["records"])
    assert checked["directory_members"] == 4292
    assert sum(r["bytes"] for r in checked["cache_ranges"]) == 803155
