"""Fixed-range recovery with synthetic ZIP/WAV bytes and a fake HTTP response."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import wave
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("range_recovery_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_range_recovery.py")
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


def synthetic(tmp_path, count=2):
    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((1, 2, 44100, 11025, "NONE", "none"))
        stream.writeframes(b"\0\0" * 11025)
    wave_bytes = wav.getvalue()
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index in range(count):
            archive.writestr(f"fixed/selected_{index}.wav", wave_bytes)
    entire = zipped.getvalue()
    with zipfile.ZipFile(io.BytesIO(entire)) as archive:
        entries = archive.infolist()
        boundary = archive.start_dir
    raw = entire[:boundary]
    interval = {"url": "https://example.invalid/fixed.zip", "start": 0, "end_inclusive": len(raw) - 1,
                "bytes": len(raw), "archive_bytes": len(entire)}
    members, rows = [], []
    annotation = tmp_path / "chords.csv"
    annotation.write_text("0.1,1.1:C79\n0.2,1.2\n1,1\n1,1\n4,4\n")
    for index, entry in enumerate(entries):
        source = {"kind": "zip_member", "archive_path": entry.filename, "header_offset": entry.header_offset,
                  "compressed_size": entry.compress_size, "size": entry.file_size,
                  "compress_type": entry.compress_type, "crc32": f"{entry.CRC:08x}"}
        members.append({**source, "name": entry.filename, "filename_bytes": len(entry.filename.encode()), "flags": 0,
                        "selected": True, "next_header_offset": entries[index + 1].header_offset if index + 1 < count else boundary})
        group = f"piece_{index // 2}"
        tempo = "slow" if index % 2 == 0 else "fast"
        name = f"idmt_{tempo}_{group}"
        rows.append({"id": name, "dataset": "idmt", "cohort": "idmt_ibanez", "group_id": group, "piece_id": group,
                     "recording": name, "tempo": tempo, "channel": "ibanez", "source": source,
                     "audio": f"data/audio/{name}.wav", "annotation": str(annotation),
                     "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
                     "duration_seconds": None, "audio_sha256": None, "sample_rate": None})
    return raw, interval, members, rows, wave_bytes


def test_cached_member_uses_original_crc_checks_and_cannot_fetch_outside(tmp_path, monkeypatch):
    raw, interval, members, rows, _ = synthetic(tmp_path)
    monkeypatch.setattr(recovery.original.urllib.request, "urlopen", lambda *a, **k: pytest.fail("Cache must never use network"))
    cache = recovery.CachedTransfer(raw, interval, tmp_path / "cache.jsonl")
    result = recovery.original.fetch_member(rows[0]["source"], {"url": interval["url"], "archive_bytes": interval["archive_bytes"]}, cache, "test")
    assert len(result) == rows[0]["source"]["size"]
    assert len(cache.events) == 2 and all(e["network_payload_bytes"] == 0 for e in cache.events)
    with pytest.raises(ValueError, match="no network fallback"):
        cache.get(interval["url"], "test", start=interval["end_inclusive"], length=2, total=interval["archive_bytes"])
    with pytest.raises(AssertionError):
        cache.get("https://another.invalid", "test", start=0, length=1, total=interval["archive_bytes"])


@pytest.mark.parametrize("mutation", ("extra", "crc", "filename", "trailing"))
def test_every_local_header_and_the_full_range_partition_are_checked(tmp_path, mutation):
    raw, interval, members, _, _ = synthetic(tmp_path)
    assert recovery.validate_local_headers(raw, interval, members)["local_records"] == 2
    changed = bytearray(raw)
    if mutation == "extra":
        struct.pack_into("<H", changed, 28, 36)
    elif mutation == "crc":
        changed[14] ^= 1
    elif mutation == "filename":
        changed[30] ^= 1
    else:
        changed += b"x"
    with pytest.raises(AssertionError):
        recovery.validate_local_headers(bytes(changed), interval, members)


class Response(io.BytesIO):
    status = 206
    def __init__(self, raw, interval):
        super().__init__(raw)
        self.headers = {"Content-Range": f"bytes {interval['start']}-{interval['end_inclusive']}/{interval['archive_bytes']}",
                        "Content-Length": str(len(raw))}
    def geturl(self):
        return "https://example.invalid/fixed.zip"


def run_setup(tmp_path, monkeypatch):
    raw, interval, members, rows, wav = synthetic(tmp_path, 128)
    data = tmp_path / "data"
    output = data / "range_recovery"
    output.mkdir(parents=True)
    frozen = {"range": interval, "cache_path": "data/range_recovery/cache/ibanez_range.bin", "inventory": members,
              "selected_records": rows, "archive": {"url": interval["url"], "archive_bytes": interval["archive_bytes"]}}
    (output / "freeze.json").write_text(json.dumps(frozen))
    monkeypatch.setattr(recovery, "ROOT", tmp_path)
    monkeypatch.setattr(recovery, "DATA", data)
    monkeypatch.setattr(recovery, "check", lambda *a: frozen)
    calls = []
    def opener(request, timeout):
        calls.append(request.get_header("Range"))
        return Response(raw, interval)
    monkeypatch.setattr(recovery.original.urllib.request, "urlopen", opener)
    return output, frozen, calls, wav


def test_one_fake_network_range_materializes_all128_including_existing_and_zero_support(tmp_path, monkeypatch):
    output, frozen, calls, wav = run_setup(tmp_path, monkeypatch)
    existing = tmp_path / frozen["selected_records"][0]["audio"]
    existing.parent.mkdir(parents=True)
    existing.write_bytes(wav)
    before = existing.stat().st_mtime_ns
    result = recovery.run("synthetic_run", output)
    assert len(calls) == result["network_summary"]["requests"] == 1
    assert result["network_summary"]["payload_bytes"] == frozen["range"]["bytes"]
    assert result["cache_summary"]["slice_requests"] == 256
    assert result["cache_summary"]["network_payload_bytes"] == 0
    assert len(result["records"]) == 128
    assert all(r["reference_summary"]["zero_support"] for r in result["records"])
    assert result["records"][0]["acquisition"]["reused"]
    assert existing.stat().st_mtime_ns == before
    assert not (tmp_path / "data/acquisition_receipt.json").exists()
    with pytest.raises(FileExistsError):
        recovery.run("synthetic_run", output)


def test_existing_conflict_leaves_failure_ledger_without_overwriting(tmp_path, monkeypatch):
    output, frozen, calls, _ = run_setup(tmp_path, monkeypatch)
    existing = tmp_path / frozen["selected_records"][0]["audio"]
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing different data")
    with pytest.raises(ValueError, match="Existing WAV differs"):
        recovery.run("synthetic_failure", output)
    assert existing.read_bytes() == b"existing different data"
    failure = json.loads((output / "attempts/synthetic_failure/failure.json").read_text())
    assert failure["status"] == "failed" and failure["network_summary"]["requests"] == 1
    assert failure["completed_ids"] == []
    assert not (output / "attempts/synthetic_failure/run.json").exists()


def test_fixed_inventory_reads_only_existing_metadata():
    plan, members = recovery.inventory()
    assert len(members) == 950 and sum(r["selected"] for r in members) == 128
    assert plan["range_bytes"] == 205597800
    assert all(r["selected"] or r["name"].endswith("/") or "/annotation/" in r["name"] for r in members)
