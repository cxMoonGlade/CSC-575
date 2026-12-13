"""Freeze and acquire one exact ZIP range, then reuse the original member checks."""
from __future__ import annotations

import time
STARTED = time.perf_counter()

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "docs/datasets/whole_change_confirmation"
OUTPUT = DATA / "range_recovery"
SELECTION = DATA / "selection.json"
SELECTION_FREEZE = DATA / "selection_freeze.json"
PLAN = ROOT / "results/whole_change/third_state_range_feasibility"
PRIOR_ATTEMPTS = ("20261206T095126_dd336040", "20261206T100108_e6f20ae3")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import third_state_acquire as original
from third_state_acquisition_audit import Inputs, parse_gnu_time, request_totals, zip_directory


def relative(path):
    return str(Path(path).relative_to(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text())


def publish(path, raw):
    return original.atomic_new(path, raw, data_root=DATA, root=ROOT)


def inventory(plan_path=PLAN):
    plan = read_json(plan_path / "run.json")
    with (plan_path / "members.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    numeric = ("size", "compressed_size", "header_offset", "compress_type", "flags", "filename_bytes",
               "central_extra_bytes", "next_header_offset", "minimum_local_payload_end_exclusive", "extra_descriptor_padding_budget_bytes")
    for row in rows:
        for key in numeric:
            row[key] = int(row[key])
        assert row["selected"] in ("True", "False")
        row["selected"] = row["selected"] == "True"
    assert len(rows) == 950 and sum(row["selected"] for row in rows) == 128
    assert rows[0]["header_offset"] == plan["range_start"] == 1123267656
    assert rows[-1]["next_header_offset"] == plan["range_end_inclusive"] + 1 == 1328865456
    assert plan["range_bytes"] == 205597800
    for row in rows:
        assert row["flags"] == 0 and row["extra_descriptor_padding_budget_bytes"] == 0
        assert row["next_header_offset"] == row["header_offset"] + 30 + row["filename_bytes"] + row["compressed_size"]
        if not row["selected"]:
            assert row["name"].endswith("/") or "/annotation/" in row["name"]
            assert Path(row["name"]).suffix.lower() not in {".wav", ".flac", ".mp3", ".aif", ".aiff", ".ogg"}
    assert all(a["next_header_offset"] == b["header_offset"] for a, b in zip(rows, rows[1:]))
    return plan, rows


def freeze(output=OUTPUT):
    started = time.perf_counter()
    target = output / "freeze.json"
    if target.exists():
        raise FileExistsError(target)
    if (output / "cache/ibanez_range.bin").exists():
        raise FileExistsError("Freeze must precede acquisition of the range")
    selection, source_freeze = original.check_selection_freeze(SELECTION, SELECTION_FREEZE)
    plan, members = inventory()
    for name, expected in plan["input_sha256"].items():
        assert original.sha256(ROOT / name) == expected, name
    chosen = [row for row in selection["records"] if row["dataset"] == "idmt"]
    assert {row["source"]["archive_path"] for row in chosen} == {row["name"] for row in members if row["selected"]}
    directory = zip_directory(Inputs(), selection["sources"]["idmt"])
    for row in members:
        assert all(row[key] == value for key, value in directory[row["name"]].items())
    assert selection["sources"]["idmt"]["url"] == plan["archive_url"]
    prior_paths, prior_costs = [], []
    actual_attempts = sorted(p.name for p in (DATA / "attempts").iterdir() if p.is_dir())
    assert actual_attempts == list(PRIOR_ATTEMPTS), "Unexpected prior attempt inventory"
    for name in PRIOR_ATTEMPTS:
        folder = DATA / "attempts" / name
        failure = read_json(folder / "failure.json")
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        assert failure["status"] == "failed" and failure["network_events"] == events
        measured = parse_gnu_time((folder / "acquisition_process_time.txt").read_text())
        assert measured["exit_status"] != 0
        assert (folder / "acquisition_console.log").is_file()
        prior_paths.extend(sorted(p for p in folder.iterdir() if p.is_file()))
        prior_costs.append({"attempt_id": name, "network": request_totals(events), "process_time": measured})
    diagnostic = HERE / "source_evidence/third_state_transport_head_20261206"
    head = read_json(diagnostic / "run.json")
    head_time = parse_gnu_time((diagnostic / "process_time.txt").read_text())
    assert head_time["exit_status"] == 0 and head["application_body_bytes_read"] == 0
    for name, expected in read_json(diagnostic / "artifact_hashes.json").items():
        assert original.sha256(ROOT / name) == expected
    sources = [Path(__file__), HERE / "third_state_local_acceptance.py", HERE / "third_state_acquisition_audit.py",
               HERE / "third_state_range_feasibility.py", ROOT / "tests/test_third_state_range_recovery.py",
               ROOT / "tests/test_third_state_local_acceptance.py", HERE / "third_state_acquire.py"]
    source_hashes = {relative(path): original.sha256(path) for path in sources}
    input_paths = [SELECTION, SELECTION_FREEZE, PLAN / "run.json", PLAN / "members.csv", *prior_paths,
                   *sorted(path for path in diagnostic.iterdir() if path.is_file())]
    inputs = {relative(path): original.sha256(path) for path in input_paths}
    inputs.update(read_json(diagnostic / "artifact_hashes.json"))
    inputs.update(source_freeze["input_sha256"])
    inputs.update({relative(ROOT / path): value for path, value in source_freeze["sources"].items()})
    for path, expected in inputs.items():
        assert original.sha256(ROOT / path) == expected
    snapshot = output / "source_snapshot"
    for path in sources:
        publish(snapshot / relative(path), path.read_bytes())
    document = {"schema": "third_state_range_recovery_freeze_v1", "selection_path": relative(SELECTION),
                "selection_sha256": original.sha256(SELECTION), "selection_freeze_path": relative(SELECTION_FREEZE),
                "selection_freeze_sha256": original.sha256(SELECTION_FREEZE), "sources": source_hashes, "input_sha256": inputs,
                "source_snapshot": relative(snapshot), "selected_records": chosen, "inventory": members,
                "archive": selection["sources"]["idmt"],
                "range": {"url": plan["archive_url"], "start": plan["range_start"], "end_inclusive": plan["range_end_inclusive"],
                          "bytes": plan["range_bytes"], "archive_bytes": plan["archive_bytes"]},
                "prior_attempts": prior_costs, "head_diagnostic": {"requests": head["requests"], "process_time": head_time},
                "cache_path": relative(output / "cache/ibanez_range.bin"),
                "freeze_wall_seconds_before_write": time.perf_counter() - started,
                "scope": "Transport recovery only. Original source list, source bytes, method, reference policy and original acquisition code remain unchanged. One fixed interval contains no unselected audio. Local acceptance is a separate network-denied process after independent recovery audit."}
    publish(target, original.json_bytes(document))
    check(output)
    return document


def check(output=OUTPUT):
    path = output / "freeze.json"
    frozen = read_json(path)
    assert frozen["schema"] == "third_state_range_recovery_freeze_v1"
    original.check_selection_freeze(ROOT / frozen["selection_path"], ROOT / frozen["selection_freeze_path"])
    assert original.sha256(ROOT / frozen["selection_path"]) == frozen["selection_sha256"]
    assert original.sha256(ROOT / frozen["selection_freeze_path"]) == frozen["selection_freeze_sha256"]
    for mapping in (frozen["sources"], frozen["input_sha256"]):
        original.verify_hashes(mapping)
    for name, expected in frozen["sources"].items():
        assert original.sha256(ROOT / frozen["source_snapshot"] / name) == expected
    assert len(frozen["selected_records"]) == 128 and len(frozen["inventory"]) == 950
    assert frozen["range"]["url"] == frozen["archive"]["url"]
    assert frozen["range"]["end_inclusive"] - frozen["range"]["start"] + 1 == frozen["range"]["bytes"] == 205597800
    return frozen


def validate_local_headers(raw, interval, members):
    assert len(raw) == interval["bytes"]
    cursor = 0
    for item in members:
        offset = item["header_offset"] - interval["start"]
        assert offset == cursor and offset + 30 <= len(raw)
        fields = struct.unpack_from("<4s5H3I2H", raw, offset)
        signature, _, flags, method, _, _, crc, compressed, size, name_length, extra_length = fields
        assert signature == b"PK\x03\x04" and flags == item["flags"] == 0
        assert method == item["compress_type"] and compressed == item["compressed_size"] and size == item["size"]
        assert f"{crc:08x}" == item["crc32"]
        assert name_length == item["filename_bytes"] and extra_length == 0
        assert raw[offset + 30:offset + 30 + name_length].decode("cp437") == item["name"]
        cursor = offset + 30 + name_length + extra_length + compressed
        assert cursor == item["next_header_offset"] - interval["start"]
    assert cursor == len(raw)
    return {"local_records": len(members), "selected_audio_members": sum(row["selected"] for row in members),
            "all_local_headers_match_central": True, "local_extra_bytes": 0,
            "unselected_metadata_payload_crc_scope": "Unselected metadata payloads are not decompressed here; selected WAV payloads receive the original CRC/size checks during materialization."}


class CachedTransfer:
    def __init__(self, raw, interval, log_path):
        assert len(raw) == interval["bytes"]
        self.raw, self.interval, self.log_path, self.events = raw, interval, log_path, []
        self.log_path.touch(exist_ok=False)

    def log(self, event):
        self.events.append(event)
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")

    def get(self, url, record_id, *, start=None, length, total=None):
        tick = time.perf_counter()
        assert url == self.interval["url"] and total == self.interval["archive_bytes"]
        if start is None or length <= 0 or not self.interval["start"] <= start < start + length <= self.interval["end_inclusive"] + 1:
            raise ValueError("Requested member bytes are outside the frozen cache; no network fallback")
        data = self.raw[start - self.interval["start"]:start - self.interval["start"] + length]
        assert len(data) == length
        self.log({"event": "cache_slice", "record_id": record_id, "start": start, "length": length,
                  "network_payload_bytes": 0, "cache_bytes_read": length, "slice_wall_seconds_before_log": time.perf_counter() - tick})
        return data


def run(attempt_id, output=OUTPUT):
    assert re.fullmatch(r"[A-Za-z0-9_-]+", attempt_id), "Unsafe attempt ID"
    attempt = output / "attempts" / attempt_id
    original.output_path(attempt, data_root=DATA, root=ROOT)
    attempt.mkdir(parents=True, exist_ok=True)
    if any(path.name not in {"process_time.txt", "console.log"} for path in attempt.iterdir()):
        raise FileExistsError("Recovery attempt already contains artifacts")
    network = original.Transfer(attempt / "network.jsonl")
    network.log_path.touch(exist_ok=False)
    cached, records, phases = None, [], {}
    try:
        stage = time.perf_counter()
        frozen = check(output)
        input_hashes = {**frozen.get("input_sha256", {}), **frozen.get("sources", {}),
                        relative(output / "freeze.json"): original.sha256(output / "freeze.json")}
        for row in frozen["selected_records"]:
            existing = original.output_path(row["audio"], data_root=DATA, root=ROOT)
            if existing.exists():
                input_hashes[row["audio"]] = original.sha256(existing)
        publish(attempt / "input_hashes.json", original.json_bytes(input_hashes))
        phases["prevalidation_seconds"] = time.perf_counter() - stage
        interval = frozen["range"]
        cache_path = ROOT / frozen["cache_path"]
        stage = time.perf_counter()
        reused_cache = cache_path.exists()
        if reused_cache:
            raw = cache_path.read_bytes()
        else:
            raw = network.get(interval["url"], "fixed_ibanez_range", start=interval["start"],
                              length=interval["bytes"], total=interval["archive_bytes"])
        phases["download_or_existing_cache_read_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        header_validation = validate_local_headers(raw, interval, frozen["inventory"])
        phases["local_header_validation_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        digest = hashlib.sha256(raw).hexdigest()
        publish(cache_path, raw)
        phases["cache_hash_and_publication_seconds"] = time.perf_counter() - stage
        cached = CachedTransfer(raw, interval, attempt / "cache_events.jsonl")
        stage = time.perf_counter()
        for row in frozen["selected_records"]:
            before = len(cached.events)
            existing_path = original.output_path(row["audio"], data_root=DATA, root=ROOT)
            existing_check_seconds = 0.0
            if existing_path.exists():
                verify_started = time.perf_counter()
                member = original.fetch_member(row["source"], frozen["archive"], cached, row["id"])
                if existing_path.read_bytes() != member:
                    raise ValueError(f"Existing WAV differs from the frozen cache member: {row['id']}")
                existing_check_seconds = time.perf_counter() - verify_started
            result = original.acquire_record(row, frozen["archive"], cached, root=ROOT, data_root=DATA)
            slices = [event for event in cached.events[before:] if event.get("event") == "cache_slice"]
            result["cache_access"] = {"slice_requests": len(slices), "cache_bytes_read": sum(e["length"] for e in slices),
                                      "network_requests": 0, "network_payload_bytes": 0,
                                      "existing_member_cache_agreement_seconds": existing_check_seconds,
                                      "selected_cache_member_crc_verified": True}
            records.append(result)
        phases["member_materialization_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        original.validate_pairs(records, require_full=False)
        assert len(records) == 128 and [r["id"] for r in records] == [r["id"] for r in frozen["selected_records"]]
        check(output)
        phases["postvalidation_seconds"] = time.perf_counter() - stage
        artifacts = {relative(cache_path): digest, **{row["audio"]: row["audio_sha256"] for row in records}}
        for path in (network.log_path, cached.log_path):
            if path.exists():
                artifacts[relative(path)] = original.sha256(path)
        artifacts[relative(attempt / "input_hashes.json")] = original.sha256(attempt / "input_hashes.json")
        publish(attempt / "artifact_hashes.json", original.json_bytes(artifacts))
        artifacts[relative(attempt / "artifact_hashes.json")] = original.sha256(attempt / "artifact_hashes.json")
        document = {"schema": "third_state_range_recovery_run_v1", "status": "complete", "attempt_id": attempt_id,
                    "freeze_path": relative(output / "freeze.json"), "freeze_sha256": original.sha256(output / "freeze.json"),
                    "input_hashes_path": relative(attempt / "input_hashes.json"),
                    "range": interval, "cache": {"path": relative(cache_path), "sha256": digest, "bytes": len(raw), "reused": reused_cache},
                    "header_validation": header_validation, "records": records, "network_events": network.events,
                    "network_summary": request_totals(network.events), "cache_events": cached.events,
                    "cache_summary": {"slice_requests": sum(e.get("event") == "cache_slice" for e in cached.events),
                                      "cache_bytes_read": sum(e.get("cache_bytes_read", 0) for e in cached.events), "network_payload_bytes": 0},
                    "stage_wall_seconds": phases, "command_internal_seconds_before_run_write": time.perf_counter() - STARTED,
                    "process_time_path": relative(attempt / "process_time.txt"), "artifact_sha256": artifacts,
                    "cost_scope": "One new process includes fixed-range transfer, local-header validation and selected-member decompression/CRC/header/reference/write work. Per-record read_or_download_seconds includes cached member parsing, decompression, CRC and cache logging; source_hash_seconds is the additional original source/SHA check. Cache reads are not network bytes. External GNU time includes startup and final run writing. Later network-denied acceptance is a separate process; it cannot erase this transfer cost. Full archive MD5 remains unverified."}
        publish(attempt / "run.json", original.json_bytes(document))
        return document
    except BaseException as error:
        failure = {"schema": "third_state_range_recovery_failure_v1", "status": "failed", "attempt_id": attempt_id,
                   "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                   "network_events": network.events, "network_summary": request_totals(network.events),
                   "cache_events": cached.events if cached else [], "completed_ids": [row["id"] for row in records],
                   "stage_wall_seconds": phases, "command_internal_seconds_before_failure_write": time.perf_counter() - STARTED,
                   "process_time_path": relative(attempt / "process_time.txt")}
        publish(attempt / "failure.json", original.json_bytes(failure))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check", "run"))
    parser.add_argument("--attempt-id")
    args = parser.parse_args()
    if args.stage == "freeze":
        result = freeze()
        print(json.dumps({"status": "frozen", "selected": len(result["selected_records"]), "range": result["range"]}, indent=2))
    elif args.stage == "check":
        check()
        print("Frozen range, source list and prior costs match")
    else:
        if not args.attempt_id:
            parser.error("run requires --attempt-id")
        result = run(args.attempt_id)
        print(json.dumps({key: result[key] for key in ("status", "attempt_id", "network_summary", "stage_wall_seconds")}, indent=2))


if __name__ == "__main__":
    main()
