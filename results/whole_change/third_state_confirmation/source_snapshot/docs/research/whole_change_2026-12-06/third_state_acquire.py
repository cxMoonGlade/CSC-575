"""Acquire the frozen prospective list; verify bytes, headers and references only."""
from __future__ import annotations

import time

MODULE_STARTED = time.perf_counter()

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter, defaultdict
import ctypes
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import traceback
import urllib.error
import urllib.request
import uuid
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "docs/datasets/whole_change_confirmation"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def input_path(path, root=ROOT):
    path = Path(path)
    return path if path.is_absolute() else root / path


def output_path(path, data_root=DATA_ROOT, root=ROOT):
    """Reject escapes and symlinks before any write in the new data directory."""
    path = input_path(path, root)
    if ".." in path.parts:
        raise ValueError(f"Output path contains parent traversal: {path}")
    data_root = data_root.absolute()
    if not path.absolute().is_relative_to(data_root):
        raise ValueError(f"Output is outside the new data root: {path}")
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError(f"Symlink in output path: {parent}")
    return path


def atomic_new(path, data, data_root=DATA_ROOT, root=ROOT):
    """Publish by Linux rename-without-replacement; retain differing old files."""
    path = output_path(path, data_root, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Existing file differs: {path}")
        return False
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(temporary), -100, os.fsencode(path), 1):
            error = ctypes.get_errno()
            if error == 17 and path.read_bytes() == data:
                Path(temporary).unlink()
                return False
            raise OSError(error, os.strerror(error), str(path))
        return True
    except BaseException:
        # A failed publication remains identifiable for inspection.
        raise


def verify_hashes(mapping, root=ROOT):
    for name, expected in mapping.items():
        if sha256(input_path(name, root)) != expected:
            raise ValueError(f"Hash mismatch: {name}")


def validate_pairs(records, *, require_full=True):
    if len({r["id"] for r in records}) != len(records) or len({r["audio"] for r in records}) != len(records):
        raise ValueError("Duplicate recording IDs or output paths")
    counts = Counter(r["cohort"] for r in records)
    if require_full and counts != {"klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 128}:
        raise ValueError(f"Unexpected prospective cohort sizes: {counts}")
    groups = defaultdict(list)
    for row in records:
        groups[(row["dataset"], row["group_id"])].append(row)
    for (dataset, group), rows in groups.items():
        if len(rows) != 2:
            raise ValueError(f"Incomplete pair: {dataset}/{group}")
        if dataset == "klangio":
            if {r["channel"] for r in rows} != {"phone", "line"}:
                raise ValueError(f"Unexpected channels: {group}")
            if len({(r["recording"], r["annotation_sha256"], r["cohort"]) for r in rows}) != 1:
                raise ValueError(f"Channel reference mismatch: {group}")
            if all("header" in r for r in rows):
                if len({(r["header"]["frames"], r["header"]["sample_rate"]) for r in rows}) != 1:
                    raise ValueError(f"Channel header mismatch: {group}")
        elif dataset == "idmt":
            if {r["tempo"] for r in rows} != {"slow", "fast"} or len({r["piece_id"] for r in rows}) != 1:
                raise ValueError(f"Piece/tempo mismatch: {group}")
        else:
            raise ValueError(f"Unknown dataset: {dataset}")


def check_selection_freeze(selection_path, freeze_path, root=ROOT, data_root=DATA_ROOT):
    selection_path, freeze_path = input_path(selection_path, root), input_path(freeze_path, root)
    frozen = json.loads(freeze_path.read_text())
    if input_path(frozen["selection_path"], root).resolve() != selection_path.resolve():
        raise ValueError("Selection path differs from freeze")
    if sha256(selection_path) != frozen["selection_sha256"]:
        raise ValueError("Selection hash differs from freeze")
    if sha256(input_path(frozen["protocol_path"], root)) != frozen["protocol_sha256"]:
        raise ValueError("Protocol hash differs from freeze")
    if not frozen["sources"] or not frozen["input_sha256"]:
        raise ValueError("Freeze must cover method/acquisition sources and selection inputs")
    for key in ("sources", "input_sha256", "external_input_sha256"):
        verify_hashes(frozen.get(key, {}), root)
    selection = json.loads(selection_path.read_text())
    if selection["schema"] != "third_state_confirmation_selection_v1":
        raise ValueError("Unexpected selection schema")
    verify_hashes(selection["input_sha256"], root)
    verify_hashes(selection.get("external_input_sha256", {}), root)
    validate_pairs(selection["records"])
    for row in selection["records"]:
        output_path(row["audio"], data_root, root)
        if sha256(input_path(row["annotation"], root)) != row["annotation_sha256"]:
            raise ValueError(f"Annotation mismatch: {row['id']}")
    return selection, frozen


class CacheOnlyZip(io.RawIOBase):
    """Seekable view of the hash-verified directory and tail; never fetch bytes."""
    def __init__(self, size, ranges):
        self.size, self.ranges, self.position = size, ranges, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError("Negative ZIP position")
        self.position = position
        return position

    def read(self, length=-1):
        length = self.size - self.position if length < 0 else min(length, self.size - self.position)
        if length <= 0:
            return b""
        start, end = self.position, self.position + length
        for offset, data in reversed(self.ranges):
            if offset <= start and end <= offset + len(data):
                self.position = end
                return data[start - offset:end - offset]
        raise ValueError(f"ZIP directory read outside verified cache: {start}:{end}")


def validate_archive(source, records, root=ROOT):
    size = source["archive_bytes"]
    ranges, checked = [], []
    for name, item in source["directory_cache"].items():
        data = input_path(item["path"], root).read_bytes()
        if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"ZIP directory cache differs: {name}")
        if not 0 <= item["offset"] < item["offset"] + len(data) <= size:
            raise ValueError("ZIP cache outside archive bounds")
        ranges.append((item["offset"], data))
        checked.append({k: item[k] for k in ("path", "offset", "bytes", "sha256")})
    with zipfile.ZipFile(CacheOnlyZip(size, ranges)) as archive:
        entries = archive.infolist()
        members = {item.filename: item for item in entries}
        if len(members) != len(entries):
            raise ValueError("Duplicate ZIP member names")
        if len(entries) != source["directory_members_verified"]:
            raise ValueError("ZIP member count differs from saved inventory")
        for row in records:
            if row["dataset"] != "idmt":
                continue
            expected = row["source"]
            item = members[expected["archive_path"]]
            actual = dict(size=item.file_size, compressed_size=item.compress_size,
                          crc32=f"{item.CRC:08x}", header_offset=item.header_offset,
                          compress_type=item.compress_type)
            if any(expected[key] != value for key, value in actual.items()):
                raise ValueError(f"ZIP member differs from frozen selection: {row['id']}")
    return {"archive_bytes": size, "directory_members": len(entries), "cache_ranges": checked,
            "published_full_archive_md5": source["published_full_archive_md5"],
            "full_archive_md5_verified": False,
            "scope": "Verified cached directory/tail hashes and selected member metadata; full ZIP bytes and published MD5 were not verified."}


class Transfer:
    def __init__(self, log_path, *, opener=None):
        self.opener = opener or urllib.request.urlopen
        self.log_path, self.lock, self.events = log_path, threading.Lock(), []

    def log(self, event):
        with self.lock:
            self.events.append(event)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, sort_keys=True) + "\n")
                stream.flush()

    def get(self, url, record_id, *, start=None, length, total=None):
        """Retry transport failures twice; never retry an integrity mismatch."""
        for attempt in range(3):
            tick, received = time.perf_counter(), 0
            event = {"record_id": record_id, "url": url, "start": start, "expected_bytes": length,
                     "attempt": attempt + 1, "retry": attempt > 0}
            headers = {"User-Agent": "CSC475-fixed-prospective-acquisition", "Accept-Encoding": "identity"}
            if start is not None:
                headers["Range"] = f"bytes={start}-{start + length - 1}"
            try:
                request = urllib.request.Request(url, headers=headers)
                with self.opener(request, timeout=90) as response:
                    event.update(status=response.status, final_url=response.geturl())
                    expected_status = 206 if start is not None else 200
                    if response.status != expected_status:
                        raise ValueError(f"Unexpected HTTP status: {response.status}")
                    if start is not None:
                        content_range = response.headers.get("Content-Range")
                        event["content_range"] = content_range
                        if content_range != f"bytes {start}-{start + length - 1}/{total}":
                            raise ValueError(f"Unexpected Content-Range: {content_range}")
                    if response.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Encoded HTTP payload is not the selected byte range")
                    declared = response.headers.get("Content-Length")
                    if declared is not None and int(declared) != length:
                        raise ValueError("Unexpected Content-Length")
                    chunks = []
                    while True:
                        chunk = response.read(min(1024 * 1024, length + 1 - received))
                        received += len(chunk)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        if received > length:
                            raise ValueError("HTTP payload exceeds selected size")
                    if received != length:
                        raise ValueError("Truncated HTTP payload")
                    data = b"".join(chunks)
                event["success"] = True
                return data
            except BaseException as error:
                event.update(success=False, error=f"{type(error).__name__}: {error}")
                transport = isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))
                if isinstance(error, urllib.error.HTTPError):
                    transport = error.code == 429 or 500 <= error.code < 600
                    event["status"] = error.code
                if not transport or attempt == 2:
                    raise
                delay = float(attempt + 1)
                retry_after = (error.headers or {}).get("Retry-After") if isinstance(error, urllib.error.HTTPError) else None
                if retry_after:
                    try:
                        requested = float(retry_after)
                    except ValueError:
                        try:
                            requested = parsedate_to_datetime(retry_after).timestamp() - datetime.now(timezone.utc).timestamp()
                        except (TypeError, ValueError, OverflowError):
                            requested = 0.0
                    if math.isfinite(requested):
                        delay = max(delay, requested)
                event["retry_wait_requested_seconds"] = delay
                if delay > 60:
                    event["retry_stopped"] = "Server requested more than 60 seconds; preserve failure for a later attempt."
                    raise
                wait_start = time.perf_counter()
                time.sleep(delay)
                event["retry_wait_seconds"] = time.perf_counter() - wait_start
            finally:
                event.update(payload_bytes=received, wall_seconds=time.perf_counter() - tick)
                self.log(event)
        raise AssertionError("Unreachable retry state")


def fetch_member(source, archive, transfer, record_id):
    header = transfer.get(archive["url"], record_id, start=source["header_offset"], length=30,
                          total=archive["archive_bytes"])
    signature, version, flags, method, _, _, crc, compressed, size, name_size, extra_size = struct.unpack("<4s5H3I2H", header)
    if signature != b"PK\x03\x04" or flags & 1 or method != source["compress_type"] or method not in (0, 8):
        raise ValueError("Unexpected ZIP local header/compression")
    expected_crc = int(source["crc32"], 16)
    for actual, expected in ((crc, expected_crc), (compressed, source["compressed_size"]), (size, source["size"])):
        if actual != expected and not (flags & 8 and actual == 0):
            raise ValueError("ZIP local and central sizes/CRC disagree")
    length = name_size + extra_size + source["compressed_size"]
    start = source["header_offset"] + 30
    if start + length > archive["archive_bytes"]:
        raise ValueError("ZIP member exceeds archive bounds")
    body = transfer.get(archive["url"], record_id, start=start, length=length, total=archive["archive_bytes"])
    name = body[:name_size].decode("utf-8" if flags & 0x800 else "cp437")
    if name != source["archive_path"]:
        raise ValueError("ZIP local filename differs from selected member")
    compressed_data = body[name_size + extra_size:]
    if method == 0:
        data = compressed_data
    else:
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(compressed_data, source["size"] + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Incomplete or overlong deflated member")
    verify_source(data, source)
    return data


def verify_source(data, source):
    if source["kind"] == "git_blob":
        from chordrec.strum_data import git_blob_sha
        if len(data) != source["bytes"] or git_blob_sha(data) != source["git_blob"]:
            raise ValueError("Audio differs from pinned Git blob/size")
        return {"git_blob_verified": True, "bytes_verified": len(data)}
    if source["kind"] == "zip_member":
        if len(data) != source["size"] or f"{zlib.crc32(data):08x}" != source["crc32"]:
            raise ValueError("Audio differs from ZIP member CRC32/size")
        return {"member_crc32_verified": True, "bytes_verified": len(data), "full_archive_md5_verified": False}
    raise ValueError("Unknown source kind")


def inspect_header(data):
    import soundfile as sf
    info = sf.info(io.BytesIO(data))
    if (info.format, info.subtype, info.samplerate, info.channels) != ("WAV", "PCM_16", 44100, 1) or info.frames <= 0:
        raise ValueError(f"Unexpected WAV header: {info}")
    return {"frames": info.frames, "sample_rate": info.samplerate, "channels": info.channels,
            "format": info.format, "subtype": info.subtype, "duration_seconds": info.frames / info.samplerate}


def inspect_reference(row, duration, root=ROOT):
    path = input_path(row["annotation"], root)
    if sha256(path) != row["annotation_sha256"]:
        raise ValueError("Annotation hash differs")
    if row["dataset"] == "klangio":
        from chordrec.strum_data import read_strums, reference_intervals
        events = read_strums(path)
        bounds = (events[0].time, events[-1].time)
        intervals = reference_intervals(events, duration, max_gap=2.0)
    elif row["dataset"] == "idmt":
        from chordrec.idmt import load_chords
        intervals, _ = load_chords(path)
        if not intervals:
            raise ValueError("Empty IDMT beat annotation")
        bounds = (intervals[0][0], intervals[-1][1])
    else:
        raise ValueError("Unknown reference dataset")
    if not 0 <= bounds[0] < bounds[1] <= duration:
        raise ValueError(f"Annotation span {bounds} is outside audio duration {duration}")
    return [list(item) for item in intervals], {"first_annotation_seconds": bounds[0], "last_annotation_seconds": bounds[1]}


def reference_summary(reference, duration):
    from chordrec.strum_metrics import _chord_reference
    supported = _chord_reference(reference, duration)
    seconds = sum(end - start for start, end, _ in supported)
    return {"scoreable_seconds": seconds, "coverage": seconds / duration,
            "zero_support": seconds == 0, "loaded_labels": sorted({row[2] for row in reference}),
            "scoreable_labels": sorted({row[2] for row in supported})}


def acquire_record(row, archive, transfer, *, root=ROOT, data_root=DATA_ROOT):
    tick, times = time.perf_counter(), {}
    path = output_path(row["audio"], data_root, root)
    reused = path.exists()
    try:
        stage_name, stage = "read_or_download_seconds", time.perf_counter()
        if reused:
            data = path.read_bytes()
        elif row["source"]["kind"] == "git_blob":
            data = transfer.get(row["source"]["url"], row["id"], length=row["source"]["bytes"])
        else:
            data = fetch_member(row["source"], archive, transfer, row["id"])
        times["read_or_download_seconds"] = time.perf_counter() - stage
        stage_name, stage = "source_hash_seconds", time.perf_counter()
        checks = verify_source(data, row["source"])
        digest = hashlib.sha256(data).hexdigest()
        times["source_hash_seconds"] = time.perf_counter() - stage
        stage_name, stage = "header_seconds", time.perf_counter()
        header = inspect_header(data)
        times["header_seconds"] = time.perf_counter() - stage
        stage_name, stage = "reference_loader_seconds", time.perf_counter()
        reference, bounds = inspect_reference(row, header["duration_seconds"], root)
        summary = reference_summary(reference, header["duration_seconds"])
        times["reference_loader_seconds"] = time.perf_counter() - stage
        stage_name, stage = "write_seconds", time.perf_counter()
        if not reused:
            atomic_new(path, data, data_root, root)
        times["write_seconds"] = time.perf_counter() - stage
        result = dict(row, audio_sha256=digest, duration_seconds=header["duration_seconds"],
                      sample_rate=header["sample_rate"], header=header, reference_intervals=reference,
                      annotation_bounds=bounds, reference_summary=summary, audio_bytes=len(data))
        result["acquisition"] = {"reused": reused, "source_checks": checks, "step_wall_seconds": times,
                                 "record_wall_seconds": time.perf_counter() - tick}
        transfer.log({"event": "record_complete", "record_id": row["id"], "audio_sha256": digest,
                      "record_wall_seconds": result["acquisition"]["record_wall_seconds"]})
        return result
    except BaseException as error:
        transfer.log({"event": "record_failed", "record_id": row["id"], "reused": reused,
                      "step_wall_seconds": times, "record_wall_seconds": time.perf_counter() - tick,
                      "failed_stage": stage_name, "failed_stage_seconds": time.perf_counter() - stage,
                      "error": f"{type(error).__name__}: {error}"})
        raise


def acquire(selection_path, freeze_path, *, workers=4, root=ROOT, data_root=DATA_ROOT):
    if not 1 <= workers <= 4:
        raise ValueError("Use between one and four workers")
    start = time.perf_counter()
    attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    attempt = output_path(data_root / "attempts" / attempt_id, data_root, root)
    attempt.mkdir(parents=True, exist_ok=False)
    transfer = Transfer(attempt / "events.jsonl")
    receipt_path = data_root / "acquisition_receipt.json"
    completed, costs = [], {}
    try:
        if receipt_path.exists():
            raise FileExistsError("A completed acquisition receipt already exists; use check")
        stage = time.perf_counter()
        selection, frozen = check_selection_freeze(selection_path, freeze_path, root, data_root)
        archive = selection["sources"]["idmt"]
        archive_validation = validate_archive(archive, selection["records"], root)
        costs["prevalidation_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        pending_rows = iter(selection["records"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(acquire_record, row, archive, transfer, root=root, data_root=data_root): row["id"]
                       for row in [next(pending_rows) for _ in range(workers)]}
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                # Do not submit replacements until every just-finished task passed.
                for future in done:
                    completed.append(future.result())
                    del futures[future]
                groups = defaultdict(list)
                for row in completed:
                    groups[(row["dataset"], row["group_id"])].append(row)
                for rows in groups.values():
                    if len(rows) == 2:
                        validate_pairs(rows, require_full=False)
                for _ in done:
                    row = next(pending_rows, None)
                    if row is not None:
                        futures[pool.submit(acquire_record, row, archive, transfer, root=root, data_root=data_root)] = row["id"]
        costs["parallel_acquisition_wall_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        index = {r["id"]: r for r in completed}
        records = [index[r["id"]] for r in selection["records"]]
        validate_pairs(records)
        check_selection_freeze(selection_path, freeze_path, root, data_root)
        costs["postvalidation_seconds"] = time.perf_counter() - stage
        requests = [e for e in transfer.events if "attempt" in e]
        for row in records:
            events = [e for e in requests if e["record_id"] == row["id"]]
            row["acquisition"].update(payload_bytes=sum(e["payload_bytes"] for e in events),
                                      requests=len(events), retries=sum(e["retry"] for e in events))
        costs.update(payload_bytes=sum(e["payload_bytes"] for e in requests), requests=len(requests),
                     retries=sum(e["retry"] for e in requests), workers=workers,
                     retry_wait_seconds=sum(e.get("retry_wait_seconds", 0) for e in requests),
                     command_internal_seconds_before_receipt_write=time.perf_counter() - MODULE_STARTED,
                     acquire_function_seconds_before_receipt_write=time.perf_counter() - start,
                     scope="Stage walls include retry waits but exclude Python startup and final receipt write; parallel per-record and request walls overlap and must not be summed as serial time. Payload bytes count response-body bytes read, excluding HTTP/TLS overhead.")
        receipt = {"schema": "third_state_acquisition_receipt_v1", "status": "complete",
                   "selection_path": str(input_path(selection_path, root).relative_to(root)),
                   "selection_sha256": sha256(input_path(selection_path, root)),
                   "selection_freeze_path": str(input_path(freeze_path, root).relative_to(root)),
                   "selection_freeze_sha256": sha256(input_path(freeze_path, root)),
                   "records": records, "archive_validation": archive_validation, "costs": costs,
                   "network_requests": requests, "attempt_log": str(transfer.log_path.relative_to(root)),
                   "attempt_log_sha256": sha256(transfer.log_path),
                   "process_time_path": str((data_root / "acquisition_process_time.txt").relative_to(root)),
                   "process_time_scope": "External /usr/bin/time records whole process wall, CPU and RSS, including startup and final receipt writing; it is completed after this receipt.",
                   "input_sha256": frozen["input_sha256"],
                   "outputs": {r["audio"]: r["audio_sha256"] for r in records}}
        atomic_new(receipt_path, json_bytes(receipt), data_root, root)
        return receipt
    except BaseException as error:
        failure = {"status": "failed", "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                   "returned_completed_ids": [r["id"] for r in completed],
                   "scope": "See record_complete events for in-flight tasks that finished after a peer failed. No replacement samples were selected.",
                   "command_internal_seconds_before_failure_write": time.perf_counter() - MODULE_STARTED,
                   "costs_completed_stages": costs, "network_events": transfer.events}
        atomic_new(attempt / "failure.json", json_bytes(failure), data_root, root)
        raise


def validate_receipt(selection_path, freeze_path, receipt_path, *, root=ROOT, data_root=DATA_ROOT):
    selection, _ = check_selection_freeze(selection_path, freeze_path, root, data_root)
    receipt = json.loads(input_path(receipt_path, root).read_text())
    if receipt.get("schema") != "third_state_acquisition_receipt_v1" or receipt.get("status") != "complete":
        raise ValueError("No completed acquisition receipt")
    if receipt["selection_sha256"] != sha256(input_path(selection_path, root)) or receipt["selection_freeze_sha256"] != sha256(input_path(freeze_path, root)):
        raise ValueError("Receipt selection provenance differs")
    if [r["id"] for r in receipt["records"]] != [r["id"] for r in selection["records"]]:
        raise ValueError("Receipt omitted, reordered or added records")
    archive_validation = validate_archive(selection["sources"]["idmt"], selection["records"], root)
    if receipt["archive_validation"] != archive_validation:
        raise ValueError("Receipt archive verification differs")
    validate_pairs(receipt["records"])
    for original, row in zip(selection["records"], receipt["records"]):
        for key, value in original.items():
            if key not in {"duration_seconds", "audio_sha256", "sample_rate"} and row[key] != value:
                raise ValueError(f"Receipt changed selection field: {row['id']}/{key}")
        path = output_path(row["audio"], data_root, root)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["audio_sha256"]:
            raise ValueError(f"Acquired audio hash differs: {row['id']}")
        if verify_source(data, row["source"]) != row["acquisition"]["source_checks"]:
            raise ValueError("Receipt source verification differs")
        header = inspect_header(data)
        reference, bounds = inspect_reference(row, header["duration_seconds"], root)
        if header != row["header"] or reference != row["reference_intervals"] or bounds != row["annotation_bounds"]:
            raise ValueError(f"Header/reference differs: {row['id']}")
        if row["duration_seconds"] != header["duration_seconds"] or row["sample_rate"] != header["sample_rate"]:
            raise ValueError("Receipt duration/sample-rate disagrees with header")
        if row["audio_bytes"] != len(data) or row["reference_summary"] != reference_summary(reference, header["duration_seconds"]):
            raise ValueError("Receipt byte count or reference coverage differs")
    if sha256(input_path(receipt["attempt_log"], root)) != receipt["attempt_log_sha256"]:
        raise ValueError("Acquisition attempt log differs")
    if receipt["outputs"] != {r["audio"]: r["audio_sha256"] for r in receipt["records"]}:
        raise ValueError("Receipt output hash inventory differs")
    process_time = input_path(receipt["process_time_path"], root).read_text()
    if re.search(r"^\s*Exit status: 0\s*$", process_time, re.MULTILINE) is None:
        raise ValueError("External /usr/bin/time -v record is incomplete or unsuccessful")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("acquire", "check"))
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "acquire":
        receipt = acquire(args.selection, args.freeze, workers=args.workers)
    else:
        receipt = validate_receipt(args.selection, args.freeze, DATA_ROOT / "acquisition_receipt.json")
    print(json.dumps({"status": receipt["status"], "records": len(receipt["records"]), "costs": receipt["costs"]}, indent=2))


if __name__ == "__main__":
    main()
