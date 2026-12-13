"""Audit acquired bytes and every acquisition attempt without acoustic analysis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import time
import wave
import zlib

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs/datasets/whole_change_confirmation"
OUTPUT = ROOT / "results/whole_change/third_state_acquisition_audit"
sys.path.insert(0, str(ROOT))


class Inputs:
    def __init__(self, root=ROOT):
        self.root, self.hashes = root, {}

    def path(self, name):
        path = Path(name)
        return path if path.is_absolute() else self.root / path

    def name(self, path):
        path = self.path(path)
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def read(self, name, expected=None):
        path = self.path(name)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected is not None and digest != expected:
            raise AssertionError(f"Hash mismatch: {name}")
        key = self.name(path)
        if key in self.hashes and self.hashes[key] != digest:
            raise AssertionError(f"Input changed during audit: {name}")
        self.hashes[key] = digest
        return raw

    def json(self, name, expected=None):
        return json.loads(self.read(name, expected))


def git_blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def zip_directory(inputs, source):
    """Parse the ordinary ZIP end record and central entries directly."""
    cached = source["directory_cache"]
    tail = inputs.read(cached["zip_tail"]["path"], cached["zip_tail"]["sha256"])
    central = inputs.read(cached["zip_central"]["path"], cached["zip_central"]["sha256"])
    assert len(tail) == cached["zip_tail"]["bytes"]
    assert len(central) == cached["zip_central"]["bytes"]
    end = tail.rfind(b"PK\x05\x06")
    if end < 0 or end + 22 > len(tail):
        raise AssertionError("Missing ZIP end record")
    _, disk, directory_disk, disk_count, count, size, offset, comment = struct.unpack_from("<4s4H2IH", tail, end)
    assert disk == directory_disk == 0 and disk_count == count
    assert end + 22 + comment == len(tail)
    assert cached["zip_tail"]["offset"] + len(tail) == source["archive_bytes"]
    assert offset == cached["zip_central"]["offset"] and size == len(central)
    assert offset + size == cached["zip_tail"]["offset"] + end
    overlap_start = max(offset, cached["zip_tail"]["offset"])
    assert central[overlap_start - offset:] == tail[overlap_start - cached["zip_tail"]["offset"]:end]
    members, position = {}, 0
    while position < len(central):
        fields = struct.unpack_from("<4s6H3I5H2I", central, position)
        signature, _, _, flags, method, _, _, crc, compressed, length, n_name, n_extra, n_comment, disk, _, _, local = fields
        assert signature == b"PK\x01\x02" and disk == 0 and not flags & 1
        start = position + 46
        name = central[start:start + n_name].decode("utf-8" if flags & 0x800 else "cp437")
        if name in members:
            raise AssertionError(f"Duplicate ZIP member: {name}")
        members[name] = {"size": length, "compressed_size": compressed, "crc32": f"{crc:08x}",
                         "header_offset": local, "compress_type": method}
        position = start + n_name + n_extra + n_comment
    assert position == len(central) and len(members) == count == source["directory_members_verified"]
    return members


def wav_header(raw):
    """Read the RIFF header using wave, independently of acquisition's libsndfile."""
    with wave.open(io.BytesIO(raw), "rb") as stream:
        assert stream.getcomptype() == "NONE"
        frames, rate, channels, width = stream.getnframes(), stream.getframerate(), stream.getnchannels(), stream.getsampwidth()
    assert rate == 44100 and channels == 1 and width == 2 and frames > 0
    return {"frames": frames, "sample_rate": rate, "channels": channels, "format": "WAV", "subtype": "PCM_16",
            "duration_seconds": frames / rate}


def reference(row, raw_annotation, duration, inputs, check_saved=True):
    from chordrec.idmt import load_chords
    from chordrec.strum_data import read_strums, reference_intervals
    from chordrec.strum_metrics import _chord_reference
    path = inputs.path(row["annotation"])
    lines = [line.strip() for line in raw_annotation.decode("utf-8-sig").splitlines() if line.strip()]
    if row["dataset"] == "klangio":
        raw_times = [float(line.split()[0]) for line in lines]
        intervals = reference_intervals(read_strums(path), duration, max_gap=2.0)
    else:
        raw_times = [float(line.split(",", 1)[0]) for line in lines[:-3]]
        intervals, _ = load_chords(path)
    assert len(raw_times) >= 2 and all(0 <= a < b <= duration for a, b in zip(raw_times, raw_times[1:]))
    bounds = {"first_annotation_seconds": raw_times[0], "last_annotation_seconds": raw_times[-1]}
    intervals = [list(item) for item in intervals]
    supported = _chord_reference(intervals, duration)
    seconds = sum(b - a for a, b, _ in supported)
    summary = {"scoreable_seconds": seconds, "coverage": seconds / duration, "zero_support": seconds == 0,
               "loaded_labels": sorted({r[2] for r in intervals}), "scoreable_labels": sorted({r[2] for r in supported})}
    if check_saved:
        assert intervals == row["reference_intervals"] and bounds == row["annotation_bounds"]
        assert summary == row["reference_summary"]
    return summary


def audit_pairs(rows, check_headers=True):
    assert len(rows) == len({r["id"] for r in rows}) == len({r["audio"] for r in rows}) == 210
    assert Counter(r["cohort"] for r in rows) == {"klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 128}
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["group_id"])].append(row)
    assert len(groups) == 41 + 64
    for (dataset, name), pair in groups.items():
        assert len(pair) == 2, name
        if dataset == "klangio":
            assert {r["channel"] for r in pair} == {"phone", "line"}
            assert len({r["cohort"] for r in pair}) == 1
            assert len({r["annotation_sha256"] for r in pair}) == 1
            if check_headers:
                assert pair[0]["header"] == pair[1]["header"], name
        else:
            assert {r["tempo"] for r in pair} == {"slow", "fast"}
            assert {r["piece_id"] for r in pair} == {name}


def parse_gnu_time(text):
    """Require one complete GNU time -v report; keep failures as measured runs."""
    result, exits = {}, 0
    keys = {"User time (seconds)": "user_seconds", "System time (seconds)": "system_seconds",
            "Maximum resident set size (kbytes)": "max_rss_kbytes", "Exit status": "exit_status"}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Elapsed (wall clock) time"):
            value = line.rsplit(": ", 1)[1]
            parts = [float(part) for part in value.split(":")]
            assert 1 <= len(parts) <= 3 and all(part >= 0 for part in parts)
            result["wall_seconds"] = sum(part * 60 ** power for power, part in enumerate(reversed(parts)))
        for prefix, name in keys.items():
            if line.startswith(prefix + ":"):
                result[name] = float(line.split(":", 1)[1]) if name.endswith("seconds") else int(line.split(":", 1)[1])
                exits += name == "exit_status"
    if exits != 1 or set(result) != {"wall_seconds", *keys.values()}:
        raise ValueError("Missing, incomplete or combined GNU time reports")
    return result


def request_totals(events):
    requests = [event for event in events if "attempt" in event]
    assert all(event["attempt"] in (1, 2, 3) and event["retry"] == (event["attempt"] > 1) for event in requests)
    return {"payload_bytes": sum(e["payload_bytes"] for e in requests), "requests": len(requests),
            "retries": sum(e["retry"] for e in requests),
            "retry_wait_seconds": sum(e.get("retry_wait_seconds", 0) for e in requests)}


def attempt_costs(inputs, data, receipt=None, explicit_process_logs=()):
    """Never offset a failed attempt's work with reused files in a later attempt."""
    attempts, all_requests, warnings = {}, [], []
    success_dir = inputs.path(receipt["attempt_log"]).parent if receipt else None
    for directory in sorted((data / "attempts").iterdir()):
        if not directory.is_dir():
            continue
        events_path = directory / "events.jsonl"
        events = [json.loads(line) for line in inputs.read(events_path).decode().splitlines()] if events_path.exists() else []
        failure_path = directory / "failure.json"
        failure = inputs.json(failure_path) if failure_path.exists() else None
        success = directory == success_dir
        if success:
            assert failure is None
            requests = [e for e in events if "attempt" in e]
            assert requests == receipt["network_requests"]
            assert {e["record_id"] for e in events if e.get("event") == "record_complete"} == {r["id"] for r in receipt["records"]}
            assert not any(e.get("event") == "record_failed" for e in events)
            totals = request_totals(events)
            assert all(receipt["costs"][key] == value for key, value in totals.items())
            for row in receipt["records"]:
                own = [e for e in requests if e["record_id"] == row["id"]]
                own_totals = request_totals(own)
                assert all(row["acquisition"][key] == own_totals[key] for key in ("payload_bytes", "requests", "retries"))
                if row["acquisition"]["reused"]:
                    assert not own
        elif failure:
            assert failure["network_events"] == events
        else:
            warnings.append(f"Attempt {directory.name} lacks a terminal receipt/failure; preserve its observed costs.")
        attempts[directory.name] = {"id": directory.name, "status": "complete" if success else "failed" if failure else "unterminated",
                                    "network": request_totals(events),
                                    "completed_records": [e["record_id"] for e in events if e.get("event") == "record_complete"],
                                    "failed_records": [e["record_id"] for e in events if e.get("event") == "record_failed"],
                                    "record_wall_seconds_sum_overlapping": sum(e["record_wall_seconds"] for e in events if e.get("event") in ("record_complete", "record_failed")),
                                    "recorded_internal_costs": receipt["costs"] if success else failure,
                                    "process_logs": [], "process_time": None}
        all_requests.extend(e for e in events if "attempt" in e)
    if success_dir:
        assert success_dir.name in attempts
    assignments = {}
    for specification in explicit_process_logs:
        attempt_id, name = specification.split("=", 1)
        assert attempt_id in attempts
        assignments[inputs.path(name).resolve()] = attempt_id
    candidates = set(data.glob("*time*.txt")) | set((data / "attempts").rglob("*time*.txt")) | set(assignments)
    default = inputs.path(receipt["process_time_path"]) if receipt else data / "acquisition_process_time.txt"
    candidates.add(default)
    unassigned = []
    for path in sorted(candidates):
        if not path.exists():
            warnings.append(f"Missing process-time file: {inputs.name(path)}")
            continue
        raw = inputs.read(path)
        try:
            measured = parse_gnu_time(raw.decode())
        except ValueError as error:
            warnings.append(f"{inputs.name(path)}: {error}")
            continue
        attempt_id = assignments.get(path.resolve())
        if attempt_id is None and path == default:
            attempt_id = success_dir.name if success_dir else next(iter(attempts)) if len(attempts) == 1 else None
        if attempt_id is None:
            matches = [name for name in attempts if name in path.parts or name in path.name]
            if len(matches) == 1:
                attempt_id = matches[0]
        record = {"path": inputs.name(path), "sha256": hashlib.sha256(raw).hexdigest(), **measured}
        if attempt_id is None:
            unassigned.append(record)
            warnings.append(f"Unassigned process-time file: {inputs.name(path)}; supply --process-log ATTEMPT=PATH.")
            continue
        entry = attempts[attempt_id]
        entry["process_logs"].append(record)
        if entry["process_time"] is None:
            entry["process_time"] = measured
        elif entry["process_time"] != measured or len({r["sha256"] for r in entry["process_logs"]}) != 1:
            raise AssertionError(f"Different process reports assigned to one attempt: {attempt_id}")
    for entry in attempts.values():
        if entry["process_time"] is None:
            warnings.append(f"Whole-process time unknown for attempt {entry['id']}.")
        elif entry["status"] == "complete":
            assert entry["process_time"]["exit_status"] == 0
        elif entry["status"] == "failed":
            assert entry["process_time"]["exit_status"] != 0
    known = [entry["process_time"] for entry in attempts.values() if entry["process_time"] is not None]
    total_wall = sum(entry["wall_seconds"] for entry in known)
    return {"attempts": list(attempts.values()), "unassigned_process_logs": unassigned, "warnings": warnings,
            "all_attempt_network": request_totals(all_requests),
            "measured_process_wall_seconds": total_wall,
            "all_attempt_process_wall_seconds": total_wall if not warnings else None,
            "measured_user_seconds": sum(entry["user_seconds"] for entry in known),
            "measured_system_seconds": sum(entry["system_seconds"] for entry in known),
            "max_rss_kbytes_across_attempts": max((entry["max_rss_kbytes"] for entry in known), default=None),
            "scope": "One whole-process wall per distinct attempt, including failed attempts. Identical copies are deduplicated only within the same assigned attempt; distinct attempts are retained even when their logs are byte-identical. Request/record walls overlap. Python startup and final output writes are in the external process time; command gaps and earlier historical source retrieval are not measured."}


def audit(data=DATA, output=OUTPUT, explicit_process_logs=(), partial=False):
    started, inputs = time.perf_counter(), Inputs()
    inputs.read(Path(__file__))
    selection_path, freeze_path, receipt_path = (data / name for name in ("selection.json", "selection_freeze.json", "acquisition_receipt.json"))
    frozen = inputs.json(freeze_path)
    selection = inputs.json(selection_path, frozen["selection_sha256"])
    receipt = inputs.json(receipt_path) if receipt_path.exists() else None
    if not partial and receipt is None:
        raise FileNotFoundError("No acquisition receipt; use --partial to audit an incomplete acquisition")
    assert frozen["selection_path"] == inputs.name(selection_path)
    inputs.read(frozen["protocol_path"], frozen["protocol_sha256"])
    for key in ("sources", "input_sha256", "external_input_sha256"):
        for name, expected in frozen[key].items():
            inputs.read(name, expected)
    for name, expected in frozen["sources"].items():
        inputs.read(inputs.path(frozen["source_snapshot"]) / name, expected)
    for name, expected in selection["input_sha256"].items():
        inputs.read(name, expected)
    required = {"chordrec/whole_relabel.py", "chordrec/whole_decode.py", "chordrec/strum_data.py", "chordrec/idmt.py",
                "chordrec/data.py", "chordrec/evaluate.py", "chordrec/strum_metrics.py", "chordrec/regions.py",
                "docs/research/whole_change_2026-12-06/third_state_acquire.py", "tests/test_third_state_acquire.py"}
    assert required <= set(frozen["sources"])
    assert frozen["method"] == "full_state_relabel" and frozen["fixed_control"] == "third_state_veto"
    if receipt:
        assert receipt["status"] == "complete" and receipt["schema"] == "third_state_acquisition_receipt_v1"
        assert receipt["selection_sha256"] == inputs.hashes[inputs.name(selection_path)]
        assert receipt["selection_freeze_sha256"] == inputs.hashes[inputs.name(freeze_path)]
        assert [r["id"] for r in receipt["records"]] == [r["id"] for r in selection["records"]]
        assert receipt["outputs"] == {r["audio"]: r["audio_sha256"] for r in receipt["records"]}
    audit_pairs(selection["records"], check_headers=False)
    members = zip_directory(inputs, selection["sources"]["idmt"])
    klangio = selection["sources"]["klangio"]
    tree = inputs.json(klangio["tree"], klangio["tree_sha256"])
    assert tree["sha"] == klangio["commit"] and tree["truncated"] is False
    blobs = {row["path"]: row for row in tree["tree"]}
    records, missing, headers = [], [], {}
    for chosen, row in zip(selection["records"], receipt["records"] if receipt else selection["records"]):
        for key, value in chosen.items():
            if key not in {"audio_sha256", "duration_seconds", "sample_rate"}:
                assert row[key] == value, (row["id"], key)
        path = inputs.path(row["audio"])
        assert path.resolve().is_relative_to((data / "audio").resolve()) and not path.is_symlink()
        if not path.exists():
            assert partial, f"Selected audio is missing: {row['id']}"
            missing.append(row["id"])
            continue
        raw = inputs.read(path, row["audio_sha256"])
        annotation = inputs.read(row["annotation"], row["annotation_sha256"])
        source = row["source"]
        if row["dataset"] == "klangio":
            assert source["kind"] == "git_blob" and source["commit"] == klangio["commit"]
            blob = blobs[source["source_path"]]
            assert len(raw) == source["bytes"] == blob["size"]
            assert git_blob(raw) == source["git_blob"] == blob["sha"]
            annotation_source = str(Path(source["source_path"]).parent / f"{row['recording']}.strums")
            assert git_blob(annotation) == row["annotation_git_blob"] == blobs[annotation_source]["sha"]
        else:
            assert source["kind"] == "zip_member"
            for item in (source, row["annotation_source"]):
                assert all(item[key] == value for key, value in members[item["archive_path"]].items())
            assert len(raw) == source["size"]
            assert f"{zlib.crc32(raw):08x}" == source["crc32"]
            assert len(annotation) == row["annotation_source"]["size"]
            assert f"{zlib.crc32(annotation):08x}" == row["annotation_source"]["crc32"]
        header = wav_header(raw)
        headers[row["id"]] = header
        if receipt:
            assert len(raw) == row["audio_bytes"]
            assert header == row["header"] and row["duration_seconds"] == header["duration_seconds"] and row["sample_rate"] == header["sample_rate"]
        summary = reference(row, annotation, header["duration_seconds"], inputs, check_saved=receipt is not None)
        records.append({"id": row["id"], "cohort": row["cohort"], "group_id": row["group_id"], "channel": row["channel"], "tempo": row["tempo"],
                        "audio_sha256": inputs.hashes[inputs.name(path)], "audio_bytes": len(raw), **header, **summary})
    pair_groups, incomplete_pairs = defaultdict(list), []
    for row in selection["records"]:
        pair_groups[(row["dataset"], row["group_id"])].append(row)
    for (dataset, name), pair in pair_groups.items():
        present = [row["id"] for row in pair if row["id"] in headers]
        if len(present) < 2:
            incomplete_pairs.append({"dataset": dataset, "group_id": name, "present_ids": present,
                                     "missing_ids": [row["id"] for row in pair if row["id"] not in headers]})
        elif dataset == "klangio":
            assert headers[present[0]] == headers[present[1]], name
    if not partial:
        audit_pairs(receipt["records"])
    if receipt:
        inputs.read(receipt["attempt_log"], receipt["attempt_log_sha256"])
    costs = attempt_costs(inputs, data, receipt, explicit_process_logs)
    costs["console_logs"] = []
    for path in sorted(data.glob("acquisition_console*")):
        if path.is_file():
            inputs.read(path)
            costs["console_logs"].append(inputs.name(path))
    chosen_audio = {inputs.path(row["audio"]) for row in selection["records"]}
    costs["retained_unpublished_files"] = []
    for path in sorted((data / "audio").glob("*")):
        if path.is_file() and path not in chosen_audio:
            assert path.suffix == ".partial", f"Unexpected unselected audio file: {path}"
            raw = inputs.read(path)
            costs["retained_unpublished_files"].append({"path": inputs.name(path), "bytes": len(raw),
                                                      "sha256": inputs.hashes[inputs.name(path)]})
    if receipt:
        assert receipt["archive_validation"]["full_archive_md5_verified"] is False
        assert receipt["archive_validation"]["published_full_archive_md5"] == selection["sources"]["idmt"]["published_full_archive_md5"]
        assert receipt["archive_validation"]["archive_bytes"] == selection["sources"]["idmt"]["archive_bytes"]
    preparation = selection["sources"]["idmt"]["directory_cache_preparation"]
    costs["directory_cache_preparation"] = inputs.json(preparation["path"], preparation["sha256"])
    costs["metadata_freeze_wall_before_write_seconds"] = frozen["metadata_freeze_wall_before_write_seconds"]
    costs["transport_diagnostics"] = []
    diagnostic_root = Path(__file__).parent / "source_evidence"
    for folder in sorted(diagnostic_root.glob("third_state_transport_head_*")):
        if (folder / "run.json").exists():
            diagnostic = inputs.json(folder / "run.json")
            for name, expected in inputs.json(folder / "artifact_hashes.json").items():
                inputs.read(name, expected)
            measured = parse_gnu_time(inputs.read(folder / "process_time.txt").decode())
            costs["transport_diagnostics"].append({"path": inputs.name(folder), "process_time": measured,
                                                   "requests": diagnostic["requests"], "retries": diagnostic["retries"],
                                                   "application_body_bytes_read": diagnostic["application_body_bytes_read"],
                                                   "scope": "Separate HEAD-only diagnostic process; may overlap acquisition in calendar time and is not added to its serial wall."})
    groups = []
    for cohort in sorted({r["cohort"] for r in records}):
        rows = [r for r in records if r["cohort"] == cohort]
        groups.append({"cohort": cohort, "files": len(rows), "groups": len({r["group_id"] for r in rows}),
                       "duration_seconds": sum(r["duration_seconds"] for r in rows), "scoreable_seconds": sum(r["scoreable_seconds"] for r in rows),
                       "zero_support_ids": [r["id"] for r in rows if r["zero_support"]], "audio_bytes": sum(r["audio_bytes"] for r in rows)})
    result = {"status": "incomplete" if partial else "passed" if not costs["warnings"] else "integrity_passed_cost_incomplete",
              "audit_mode": "partial" if partial else "complete", "expected_records": 210,
              "records": len(records), "verified_present_ids": [r["id"] for r in records], "missing_ids": missing,
              "incomplete_pairs": incomplete_pairs, "eligible_to_infer": not partial and not costs["warnings"], "cohorts": groups,
              "selection_sha256": inputs.hashes[inputs.name(selection_path)], "selection_freeze_sha256": inputs.hashes[inputs.name(freeze_path)],
              "acquisition_receipt_sha256": inputs.hashes.get(inputs.name(receipt_path)), "verified_input_hashes": len(inputs.hashes),
              "source_scope": "Pinned Klangio Git blobs and selected IDMT member CRC32/size verified; full IDMT archive MD5 remains unverified.",
              "inspection_scope": "Source bytes, RIFF headers and original reference loaders only; no waveform decoding, listening, feature extraction or predictions.",
              "costs": costs, "audit_wall_seconds_before_output": time.perf_counter() - started}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("run.json", result), ("records.json", records), ("input_hashes.json", inputs.hashes)):
        with (output / name).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--partial", action="store_true", help="Audit present files only; result is always incomplete and cannot authorize inference")
    parser.add_argument("--process-log", action="append", default=[], metavar="ATTEMPT=PATH")
    args = parser.parse_args()
    output = args.output or OUTPUT.with_name(OUTPUT.name + "_partial") if args.partial else args.output or OUTPUT
    result = audit(args.data.resolve(), output.resolve(), args.process_log, args.partial)
    print(json.dumps({key: result[key] for key in ("status", "records", "verified_input_hashes", "cohorts")}, indent=2))


if __name__ == "__main__":
    main()
