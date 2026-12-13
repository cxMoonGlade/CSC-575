"""Independently verify a saved ZIP range and its acquisition costs; no network."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from third_state_acquisition_audit import Inputs, reference, wav_header, zip_directory
from third_state_confirmation_audit import parse_process_time


def unpack_range(raw, start, inventory, selected):
    """Check each local member against central metadata, then inflate and CRC it."""
    selected = {row["source"]["archive_path"]: row for row in selected}
    entries = sorted(inventory, key=lambda row: row["header_offset"])
    if len({row["name"] for row in entries}) != len(entries):
        raise AssertionError("Repeated member in range inventory")
    position, result, outputs = 0, [], {}
    for entry in entries:
        if start + position != entry["header_offset"] or position + 30 > len(raw):
            raise AssertionError("Local records do not exactly partition the fixed byte range")
        signature, version, flags, method, _, _, crc, compressed, size, name_length, extra_length = struct.unpack_from("<4s5H3I2H", raw, position)
        if signature != b"PK\x03\x04" or flags != 0 or extra_length != 0 or method not in (0, 8):
            raise AssertionError("Unexpected local ZIP header, flags, extra field or compression")
        end_name = position + 30 + name_length
        end = end_name + compressed
        if end > len(raw):
            raise AssertionError("Truncated ZIP member")
        name = raw[position + 30:end_name].decode("cp437")
        expected = (entry["name"], entry["compress_type"], entry["compressed_size"], entry["size"], int(entry["crc32"], 16))
        if (name, method, compressed, size, crc) != expected:
            raise AssertionError("Local ZIP header differs from the frozen central directory")
        if name not in selected and (Path(name).suffix.lower() in {".wav", ".mp3", ".flac", ".aif", ".aiff", ".ogg"}
                                     or not (name.endswith("/") or "/annotation/" in name)):
            raise AssertionError("Unselected content is not permitted metadata")
        payload = raw[end_name:end]
        if method == 8:
            decoder = zlib.decompressobj(-15)
            payload = decoder.decompress(payload, size + 1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise AssertionError("Invalid or overlong deflated member")
        if len(payload) != size or zlib.crc32(payload) != crc:
            raise AssertionError("Inflated member size or CRC differs from the source")
        row = {"name": name, "header_offset": start + position, "end_exclusive": start + end,
               "bytes": size, "compressed_bytes": compressed, "crc32": f"{crc:08x}",
               "sha256": hashlib.sha256(payload).hexdigest(), "selected": name in selected}
        if name in selected:
            source = selected[name]["source"]
            if any(source[key] != entry[key] for key in ("header_offset", "compress_type", "compressed_size", "size", "crc32")):
                raise AssertionError("Selected source metadata differs from the range inventory")
            row.update(id=selected[name]["id"], audio=selected[name]["audio"], header=wav_header(payload))
            outputs[row["id"]] = {key: row[key] for key in ("sha256", "bytes", "header", "audio")}
        result.append(row)
        position = end
    if position != len(raw) or {r["name"] for r in result if r["selected"]} != set(selected):
        raise AssertionError("Range does not cover precisely the fixed selected members")
    return result, outputs


def network_costs(events, specification):
    """Retain retry bytes; cached slices are not HTTP transfers."""
    for index, row in enumerate(events, 1):
        if (row["url"] != specification["url"] or row["start"] != specification["start"]
                or row["expected_bytes"] != specification["bytes"] or row["attempt"] != index
                or row["retry"] != (index > 1) or not 0 <= row["payload_bytes"] <= specification["bytes"]):
            raise AssertionError("A recovery request differs from the fixed source/range/retry policy")
        if row["success"] and (row["status"] != 206 or row["payload_bytes"] != specification["bytes"]
                or row["content_range"] != f"bytes {specification['start']}-{specification['end_inclusive']}/{specification['archive_bytes']}"):
            raise AssertionError("Successful recovery response is not the selected range")
    if len(events) > 3 or any(row["success"] for row in events[:-1]):
        raise AssertionError("More than one successful request or excess retries")
    return {"requests": len(events), "retries": sum(row["retry"] for row in events),
            "payload_bytes": sum(row["payload_bytes"] for row in events),
            "retry_wait_seconds": sum(row.get("retry_wait_seconds", 0) for row in events)}


def jsonl(inputs, path):
    return [json.loads(line) for line in inputs.read(path).decode().splitlines()] if path.exists() else []


def saved_process(inputs, path):
    value = parse_process_time(inputs.read(path).decode(), require_success=False)
    value["max_rss_kbytes"] = value.pop("maximum_rss_kb")
    return value


def audit(recovery, output):
    started, inputs = time.perf_counter(), Inputs()
    if output.exists():
        raise FileExistsError(output)
    inputs.read(Path(__file__))
    inputs.read(HERE / "third_state_acquisition_audit.py")
    inputs.read(HERE / "third_state_confirmation_audit.py")
    frozen = inputs.json(recovery / "freeze.json")
    assert frozen["schema"] == "third_state_range_recovery_freeze_v1"
    selection = inputs.json(frozen["selection_path"], frozen["selection_sha256"])
    selection_freeze = inputs.json(frozen["selection_freeze_path"], frozen["selection_freeze_sha256"])
    assert selection_freeze["selection_sha256"] == frozen["selection_sha256"]
    for mapping in (frozen["sources"], frozen["input_sha256"], selection_freeze["sources"],
                    selection_freeze["input_sha256"], selection_freeze["external_input_sha256"]):
        for name, expected in mapping.items():
            inputs.read(name, expected)
    for name, expected in frozen["sources"].items():
        inputs.read(inputs.path(frozen["source_snapshot"]) / name, expected)
    chosen = [row for row in selection["records"] if row["dataset"] == "idmt"]
    assert frozen["selected_records"] == chosen and len(chosen) == 128
    assert frozen["archive"] == selection["sources"]["idmt"]
    interval = frozen["range"]
    assert interval == {"url": frozen["archive"]["url"], "start": 1123267656, "end_inclusive": 1328865455,
                        "bytes": 205597800, "archive_bytes": frozen["archive"]["archive_bytes"]}
    directory = zip_directory(inputs, frozen["archive"])
    expected_names = {name for name, row in directory.items() if interval["start"] <= row["header_offset"] <= interval["end_inclusive"]}
    assert len(frozen["inventory"]) == 950 and {r["name"] for r in frozen["inventory"]} == expected_names
    for row in frozen["inventory"]:
        assert all(row[key] == value for key, value in directory[row["name"]].items())
    cache = inputs.read(frozen["cache_path"])
    assert len(cache) == interval["bytes"]
    members, decoded = unpack_range(cache, interval["start"], frozen["inventory"], chosen)
    cache_sha256 = hashlib.sha256(cache).hexdigest()
    del cache
    attempts, complete = [], []
    for folder in sorted((recovery / "attempts").iterdir()):
        if not folder.is_dir():
            continue
        terminals = [folder / name for name in ("run.json", "failure.json") if (folder / name).is_file()]
        if len(terminals) != 1:
            raise AssertionError("A recovery attempt lacks one terminal record")
        run = inputs.json(terminals[0])
        assert run["attempt_id"] == folder.name and run["status"] in ("complete", "failed")
        network, cached = jsonl(inputs, folder / "network.jsonl"), jsonl(inputs, folder / "cache_events.jsonl")
        assert run["network_events"] == network and run["cache_events"] == cached
        network_summary = network_costs(network, interval)
        assert run["network_summary"] == network_summary
        process = saved_process(inputs, folder / "process_time.txt")
        assert inputs.path(run["process_time_path"]).resolve() == (folder / "process_time.txt").resolve()
        assert (process["exit_status"] == 0) == (run["status"] == "complete")
        for path in folder.iterdir():
            if path.is_file():
                inputs.read(path)
        slices = [row for row in cached if row.get("event") == "cache_slice"]
        for row in slices:
            assert row["record_id"] in decoded and row["network_payload_bytes"] == 0 and row["length"] == row["cache_bytes_read"]
            assert interval["start"] <= row["start"] < row["start"] + row["length"] <= interval["end_inclusive"] + 1
        if run["status"] == "complete":
            assert run["schema"] == "third_state_range_recovery_run_v1" and run["range"] == interval
            assert run["freeze_sha256"] == inputs.hashes[inputs.name(recovery / "freeze.json")]
            assert inputs.path(run["freeze_path"]).resolve() == (recovery / "freeze.json").resolve()
            assert run["cache"]["path"] == frozen["cache_path"] and run["cache"]["sha256"] == cache_sha256 and run["cache"]["bytes"] == interval["bytes"]
            assert bool(network) != run["cache"]["reused"]
            assert [r["id"] for r in run["records"]] == [r["id"] for r in chosen]
            assert run["cache_summary"] == {"slice_requests": len(slices), "cache_bytes_read": sum(r["length"] for r in slices), "network_payload_bytes": 0}
            assert [r["record_id"] for r in cached if r.get("event") == "record_complete"] == [r["id"] for r in chosen]
            assert not any(r.get("event") == "record_failed" for r in cached)
            for name, expected in run["artifact_sha256"].items():
                inputs.read(name, expected)
            for original, row in zip(chosen, run["records"]):
                assert all(row[key] == value for key, value in original.items() if key not in {"audio_sha256", "duration_seconds", "sample_rate"})
                decoded_row = decoded[row["id"]]
                raw = inputs.read(row["audio"], decoded_row["sha256"])
                assert row["audio_sha256"] == decoded_row["sha256"] and row["audio_bytes"] == len(raw) == decoded_row["bytes"]
                assert wav_header(raw) == row["header"] == decoded_row["header"]
                assert row["duration_seconds"] == row["header"]["duration_seconds"] and row["sample_rate"] == row["header"]["sample_rate"]
                reference(row, inputs.read(row["annotation"], row["annotation_sha256"]), row["duration_seconds"], inputs)
                own = [r for r in slices if r["record_id"] == row["id"]]
                expected_slices = [(row["source"]["header_offset"], 30),
                    (row["source"]["header_offset"] + 30, len(row["source"]["archive_path"].encode("cp437")) + row["source"]["compressed_size"])]
                assert [(r["start"], r["length"]) for r in own] == expected_slices
                expected_access = {"slice_requests": len(own), "cache_bytes_read": sum(r["length"] for r in own),
                                   "network_requests": 0, "network_payload_bytes": 0, "selected_cache_member_crc_verified": True}
                assert all(row["cache_access"][key] == value for key, value in expected_access.items())
                assert row["cache_access"]["existing_member_cache_agreement_seconds"] >= 0
            complete.append(run)
        attempts.append({"id": folder.name, "status": run["status"], "network": network_summary, "process_time": process,
                         "process_time_path": inputs.name(folder / "process_time.txt"),
                         "process_time_sha256": inputs.hashes[inputs.name(folder / "process_time.txt")],
                         "cache_slice_requests": len(slices), "cache_bytes_read": sum(r["length"] for r in slices),
                         "stage_wall_seconds": run["stage_wall_seconds"]})
    assert len(complete) == 1 and attempts
    network = {key: sum(row["network"][key] for row in attempts) for key in ("requests", "retries", "payload_bytes", "retry_wait_seconds")}
    process_wall = sum(row["process_time"]["wall_seconds"] for row in attempts)
    costs = {"attempts": attempts, "all_attempt_network": network, "measured_process_wall_seconds": process_wall,
             "all_attempt_process_wall_seconds": process_wall,
             "measured_user_seconds": sum(row["process_time"]["user_seconds"] for row in attempts),
             "measured_system_seconds": sum(row["process_time"]["system_seconds"] for row in attempts),
             "max_rss_kbytes_across_attempts": max(row["process_time"]["max_rss_kbytes"] for row in attempts),
             "cache_slice_requests": sum(row["cache_slice_requests"] for row in attempts),
             "cache_bytes_read": sum(row["cache_bytes_read"] for row in attempts),
             "freeze_wall_seconds_before_write": frozen["freeze_wall_seconds_before_write"],
             "scope": "Recovery attempts only, including failed transfers and cache reuse; original acquisition attempts and later local acceptance remain separate. Cache slices are memory reads, not network requests. Nested stages are not added to process wall."}
    result = {"schema": "third_state_range_recovery_audit_v1", "status": "passed", "eligible_to_local_accept": True,
              "selected_idmt_records": 128, "all_range_members": len(members), "nonselected_metadata_members": len(members) - 128,
              "selection_sha256": frozen["selection_sha256"], "selection_freeze_sha256": frozen["selection_freeze_sha256"],
              "recovery_freeze_path": inputs.name(recovery / "freeze.json"),
              "recovery_freeze_sha256": inputs.hashes[inputs.name(recovery / "freeze.json")],
              "cache_sha256": cache_sha256, "costs": costs, "verified_input_hashes": len(inputs.hashes),
              "full_archive_md5_verified": False, "acoustic_analysis_performed": False,
              "audit_wall_seconds_before_output": time.perf_counter() - started}
    output.mkdir(parents=True)
    for name, value in (("run.json", result), ("members.json", members), ("records.json", complete[0]["records"]), ("input_hashes.json", inputs.hashes)):
        with (output / name).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", type=Path, default=ROOT / "docs/datasets/whole_change_confirmation/range_recovery")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.recovery.resolve(), args.output.resolve())
    print(json.dumps({key: result[key] for key in ("status", "eligible_to_local_accept", "selected_idmt_records", "costs")}))


if __name__ == "__main__":
    main()
