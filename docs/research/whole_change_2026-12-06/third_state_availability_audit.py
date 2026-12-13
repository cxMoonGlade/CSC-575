"""Recount immutable acquisition logs and present files; no network or inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import zlib

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs/datasets/whole_change_confirmation"
OUTPUT = ROOT / "results/whole_change/source_availability_2026-12-06"


def main():
    started, hashes = time.perf_counter(), {}

    def read(path, expected=None):
        path = Path(path)
        path = path if path.is_absolute() else ROOT / path
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert expected is None or digest == expected, str(path)
        name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        assert name not in hashes or hashes[name] == digest
        hashes[name] = digest
        return raw

    def document(path, expected=None):
        return json.loads(read(path, expected))

    def process_time(path):
        text = read(path).decode()
        result = {}
        labels = {"User time (seconds)": "user_seconds", "System time (seconds)": "system_seconds",
                  "Maximum resident set size (kbytes)": "max_rss_kbytes", "Exit status": "exit_status"}
        for label, key in labels.items():
            match = re.findall(r"^\s*" + re.escape(label) + r":\s*([\d.]+)\s*$", text, re.MULTILINE)
            assert len(match) == 1
            result[key] = float(match[0]) if key.endswith("seconds") else int(match[0])
        elapsed = [line.strip().rsplit(": ", 1)[1] for line in text.splitlines() if line.strip().startswith("Elapsed (wall clock) time")]
        assert len(elapsed) == 1
        result["wall_seconds"] = sum(float(part) * 60 ** power for power, part in enumerate(reversed(elapsed[0].split(":"))))
        return result

    read(Path(__file__))
    selection_freeze = document(DATA / "selection_freeze.json", "e4cc3d846ff857f11c456d906f6211d4548a0b1984ef34a98a8643193d8c5285")
    range_freeze = document(DATA / "range_recovery/freeze.json", "b1021b8df6aa9bdf514e67624d3e39771a4171c3c701f5d07f998ac3d27aefcf")
    for frozen in (selection_freeze, range_freeze):
        for key in ("sources", "input_sha256", "external_input_sha256"):
            for path, digest in frozen.get(key, {}).items():
                read(path, digest)
        for path, digest in frozen["sources"].items():
            read(ROOT / frozen["source_snapshot"] / path, digest)
    selection = document(DATA / "selection.json", selection_freeze["selection_sha256"])
    previous = document(ROOT / "results/whole_change/third_state_acquisition_audit_partial/records.json")
    previous = {row["id"]: row for row in previous}
    present, missing = [], []
    for row in selection["records"]:
        path = ROOT / row["audio"]
        if not path.exists():
            missing.append(row["id"])
            continue
        assert row["id"] in previous, "Unexpected new audio since the independent partial audit"
        raw = read(path, previous[row["id"]]["audio_sha256"])
        source = row["source"]
        if source["kind"] == "git_blob":
            assert len(raw) == source["bytes"]
            assert hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == source["git_blob"]
        else:
            assert len(raw) == source["size"] and f"{zlib.crc32(raw):08x}" == source["crc32"]
        present.append({"id": row["id"], "cohort": row["cohort"], "audio_sha256": previous[row["id"]]["audio_sha256"], "audio_bytes": len(raw)})
    assert len(present) == 83 and len(missing) == 127 and len(selection["records"]) == 210
    assert Counter(row["cohort"] for row in present) == {"klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 1}
    assert not (DATA / "range_recovery/cache/ibanez_range.bin").exists()
    assert not (DATA / "acquisition_receipt.json").exists()
    assert not (DATA / "range_recovery/attempts/range_01/run.json").exists()

    definitions = [
        ("member_attempt_1", DATA / "attempts/20261206T095126_dd336040", "events.jsonl", "acquisition_process_time.txt", "acquisition_console.log"),
        ("member_attempt_2", DATA / "attempts/20261206T100108_e6f20ae3", "events.jsonl", "acquisition_process_time.txt", "acquisition_console.log"),
        ("fixed_range_attempt_1", DATA / "range_recovery/attempts/range_01", "network.jsonl", "process_time.txt", "console.log"),
    ]
    stages = []
    for name, folder, event_file, timing_file, console_file in definitions:
        failure = document(folder / "failure.json")
        events = [json.loads(line) for line in read(folder / event_file).decode().splitlines()]
        assert failure["status"] == "failed" and failure["network_events"] == events
        measured = process_time(folder / timing_file)
        assert measured["exit_status"] == 1
        read(folder / console_file)
        if (folder / "archived_aliases.json").exists():
            document(folder / "archived_aliases.json")
        requests = [event for event in events if "attempt" in event]
        row = {"stage": name, "directory": str(folder.relative_to(ROOT)), "status": "failed", "process_time": measured,
               "requests": len(requests), "failed_requests": sum(not e["success"] for e in requests),
               "retries": sum(e["retry"] for e in requests), "payload_bytes": sum(e["payload_bytes"] for e in requests),
               "retry_wait_seconds": sum(e.get("retry_wait_seconds", 0) for e in requests),
               "http_status_counts": dict(Counter(str(e.get("status", "unreported")) for e in requests)),
               "completed_record_events": sum(e.get("event") == "record_complete" for e in events),
               "prevalidation_seconds": failure.get("stage_wall_seconds", failure.get("costs_completed_stages"))["prevalidation_seconds"],
               "internal_wall_before_failure_write_seconds": failure["command_internal_seconds_before_failure_write"]}
        if name == "fixed_range_attempt_1":
            assert row["requests"] == row["failed_requests"] == 3 and row["payload_bytes"] == 0
            assert row["http_status_counts"] == {"504": 3}
            assert failure["cache_events"] == [] and failure["completed_ids"] == []
            assert all(e["url"] == range_freeze["range"]["url"] and e["start"] == range_freeze["range"]["start"]
                       and e["expected_bytes"] == range_freeze["range"]["bytes"] for e in requests)
            document(folder / "input_hashes.json")
        stages.append(row)
    head_path = ROOT / "docs/research/whole_change_2026-12-06/source_evidence/third_state_transport_head_20261206"
    head = document(head_path / "run.json")
    head_events = [json.loads(line) for line in read(head_path / "head_events.jsonl").decode().splitlines()]
    assert head["routes"] == head_events and head["application_body_bytes_read"] == 0 and len(head_events) == 3
    assert all(e["method"] == "HEAD" and e["application_body_bytes_read"] == 0 for e in head_events)
    head_cost = process_time(head_path / "process_time.txt")
    assert head_cost["exit_status"] == 0
    for path, digest in document(head_path / "artifact_hashes.json").items():
        read(path, digest)
    sums = {key: sum(row[key] for row in stages) for key in ("requests", "failed_requests", "retries", "payload_bytes", "retry_wait_seconds")}
    sums["acquisition_process_wall_sum_seconds"] = sum(row["process_time"]["wall_seconds"] for row in stages)
    sums["all_process_wall_sum_including_head_seconds"] = sums["acquisition_process_wall_sum_seconds"] + head_cost["wall_seconds"]
    sums["all_requests_including_head"] = sums["requests"] + head["requests"]
    sums["user_seconds_including_head"] = sum(row["process_time"]["user_seconds"] for row in stages) + head_cost["user_seconds"]
    sums["system_seconds_including_head"] = sum(row["process_time"]["system_seconds"] for row in stages) + head_cost["system_seconds"]
    sums["maximum_rss_kbytes_across_processes"] = max(row["process_time"]["max_rss_kbytes"] for row in stages)
    result = {"status": "incomplete_source_unavailable", "scientific_goal_complete": False, "confirmation_inference_run": False,
              "expected_files": 210, "verified_present": present, "missing_ids": missing, "range_cache_exists": False,
              "original_selection_freeze_unchanged": True, "range_freeze_and_sources_unchanged": True,
              "acquisition_stages": stages, "head_diagnostic": {"requests": head["requests"], "body_bytes_read": 0, "process_time": head_cost,
                  "outcome": "All three HEAD routes timed out within the 35-second limit."}, "totals": sums,
              "cost_scope": "Archived attempt logs are counted once; mutable root aliases are not read. Process-wall sums measure cumulative process occupancy, not calendar elapsed time: HEAD overlapped the first acquisition. Retry waits and prevalidation are already inside those walls. Earlier historical metadata retrieval and command gaps are unmeasured. Payload bytes exclude HTTP/TLS overhead.",
              "interpretation": "The bounded recovery did not obtain a response body. Access failure supplies no new scientific comparison; the fixed 210-file study remains incomplete. Three HTTP retries belong to one process attempt and are not three goal turns.",
              "verified_input_hashes": len(hashes), "audit_wall_seconds_before_output": time.perf_counter() - started}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name, value in (("run.json", result), ("input_hashes.json", hashes)):
        with (OUTPUT / name).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"verified_files": len(present), "missing_files": len(missing), "status": result["status"], "totals": sums}, indent=2))


if __name__ == "__main__":
    main()
