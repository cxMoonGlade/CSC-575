"""Add separately audited range-recovery costs to the original acquisition audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import third_state_acquisition_audit as original
from collections import defaultdict
from third_state_confirmation_audit import parse_process_time
Inputs = original.Inputs
zip_directory = original.zip_directory
reference = original.reference
audit_pairs = original.audit_pairs
git_blob = original.git_blob
wav_header = original.wav_header
request_totals = original.request_totals


def verify_member_bytes(raw, source):
    if len(raw) != source["size"] or f"{zlib.crc32(raw):08x}" != source["crc32"]:
        raise AssertionError("Saved IDMT bytes differ from the selected ZIP member")


def parse_gnu_time(text):
    try:
        result = parse_process_time(text, require_success=False)
    except AssertionError as error:
        raise ValueError(str(error)) from error
    result["max_rss_kbytes"] = result.pop("maximum_rss_kb")
    return result


def attempt_costs_archived(inputs, data, receipt=None, explicit_process_logs=()):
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
        if not inputs.path(name).resolve().is_relative_to((data / "attempts" / attempt_id).resolve()):
            raise AssertionError("Use archived process logs inside their assigned attempt directory")
        assignments[inputs.path(name).resolve()] = attempt_id
    candidates = set((data / "attempts").rglob("*time*.txt")) | set(assignments)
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


def audit_core(data, output, explicit_process_logs=(), partial=False):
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
            verify_member_bytes(raw, source)
            verify_member_bytes(annotation, row["annotation_source"])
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
    costs = attempt_costs_archived(inputs, data, receipt, explicit_process_logs)
    costs["console_logs"] = []
    for path in sorted((data / "attempts").glob("*/acquisition_console*")):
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




def combine_costs(base, recovery):
    """Keep network attempts distinct from local slices and diagnostic wall time."""
    if recovery["status"] != "passed" or not recovery["eligible_to_local_accept"] or recovery["selected_idmt_records"] != 128:
        raise AssertionError("A complete independent range audit is required")
    transport = recovery["costs"]
    keys = ("requests", "retries", "payload_bytes", "retry_wait_seconds")
    combined = {key: base["all_attempt_network"][key] + transport["all_attempt_network"][key] for key in keys}
    old_wall, recovery_wall = base["all_attempt_process_wall_seconds"], transport["all_attempt_process_wall_seconds"]
    return {"range_recovery": transport, "all_acquisition_network_including_recovery": combined,
            "measured_acquisition_process_wall_seconds_including_recovery": base["measured_process_wall_seconds"] + transport["measured_process_wall_seconds"],
            "all_acquisition_attempt_process_wall_seconds_including_recovery": old_wall + recovery_wall if old_wall is not None and recovery_wall is not None else None,
            "acquisition_process_user_seconds_including_recovery": base["measured_user_seconds"] + transport["measured_user_seconds"],
            "acquisition_process_system_seconds_including_recovery": base["measured_system_seconds"] + transport["measured_system_seconds"],
            "maximum_rss_kbytes_across_acquisition_processes": max(v for v in (base["max_rss_kbytes_across_attempts"], transport["max_rss_kbytes_across_attempts"]) if v is not None),
            "range_cache_slices_count_as_network_requests": False,
            "scope": "Original acquisition attempts, range recovery attempts, and final local acceptance are distinct processes. The receipt covers local acceptance only. HEAD diagnostic walls remain separate and may overlap other processes. Historical research and unmeasured metadata retrieval are outside these totals."}


def verify_recovery_link(inputs, folder, selection_sha256, selection_freeze_sha256):
    run = inputs.json(folder / "run.json")
    hashes = inputs.json(folder / "input_hashes.json")
    for name, expected in hashes.items():
        inputs.read(name, expected)
    if (run["selection_sha256"] != selection_sha256 or run["selection_freeze_sha256"] != selection_freeze_sha256
            or run["status"] != "passed" or not run["eligible_to_local_accept"] or run["selected_idmt_records"] != 128):
        raise AssertionError("Range audit does not certify this frozen selection")
    freeze_path = inputs.path(run["recovery_freeze_path"])
    inputs.read(freeze_path, run["recovery_freeze_sha256"])
    recovery = freeze_path.parent
    attempts = run["costs"]["attempts"]
    actual = {path.name for path in (recovery / "attempts").iterdir() if path.is_dir()}
    if len(attempts) != len(actual) or {row["id"] for row in attempts} != actual:
        raise AssertionError("The saved range audit omits or duplicates a recovery attempt")
    for row in attempts:
        path = inputs.path(row["process_time_path"]).resolve()
        if path != (recovery / "attempts" / row["id"] / "process_time.txt").resolve():
            raise AssertionError("Recovery process time is not assigned to its own attempt")
        measured = parse_gnu_time(inputs.read(path, row["process_time_sha256"]).decode())
        if measured != row["process_time"] or (measured["exit_status"] == 0) != (row["status"] == "complete"):
            raise AssertionError("Recovery process measurements or outcome changed")
    return run


def audit(data, output, recovery_audit, acceptance_run, explicit_process_logs=()):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(output)
    # Source checks are retained; only archived-attempt logs and the unique receipt timer are discovered.
    base = audit_core(data, output / "original_acquisition", explicit_process_logs, partial=False)
    inputs = original.Inputs()
    inputs.read(Path(__file__))
    for name, expected in inputs.json(output / "original_acquisition/input_hashes.json").items():
        inputs.read(name, expected)
    rows = inputs.json(output / "original_acquisition/records.json")
    inputs.read(output / "original_acquisition/run.json")
    recovery = verify_recovery_link(inputs, recovery_audit, base["selection_sha256"], base["selection_freeze_sha256"])
    acceptance = inputs.json(acceptance_run)
    receipt = inputs.json(data / "acquisition_receipt.json")
    validate_acceptance_link(acceptance, receipt, recovery_audit, inputs)
    combined = combine_costs(base["costs"], recovery)
    base["costs"].update(combined)
    base["costs"]["independent_range_recovery_audit"] = {"path": inputs.name(recovery_audit),
        "run_sha256": inputs.hashes[inputs.name(recovery_audit / "run.json")],
        "input_hashes_sha256": inputs.hashes[inputs.name(recovery_audit / "input_hashes.json")]}
    base["costs"]["local_acceptance_run"] = {"path": inputs.name(acceptance_run), "sha256": inputs.hashes[inputs.name(acceptance_run)]}
    base["schema"] = "third_state_acquisition_audit_r2_v1"
    base["verified_input_hashes"] = len(inputs.hashes)
    base["audit_wall_seconds_before_output"] = time.perf_counter() - started
    for name, value in (("run.json", base), ("records.json", rows), ("input_hashes.json", inputs.hashes)):
        with (output / name).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return base


def validate_acceptance_link(acceptance, receipt, recovery_audit, inputs):
    """Verify the receipt was first published by the frozen network-denied wrapper."""
    if (acceptance["status"] != "complete" or acceptance["records"] != 210 or acceptance["reused_records"] != 210
            or acceptance["network_denied"] is not True or acceptance["network_requests"] != 0 or acceptance["payload_bytes"] != 0):
        raise AssertionError("Local acceptance is incomplete or recorded network traffic")
    for key in ("selection_sha256", "selection_freeze_sha256", "attempt_log", "attempt_log_sha256", "process_time_path", "transport_recovery"):
        if acceptance[key] != receipt[key]:
            raise AssertionError(f"Local acceptance and receipt differ: {key}")
    inputs.read(acceptance["receipt"], acceptance["receipt_sha256"])
    inputs.read(acceptance["attempt_log"], acceptance["attempt_log_sha256"])
    binding = receipt["transport_recovery"]
    if inputs.path(binding["range_audit"]).resolve() != recovery_audit.resolve():
        raise AssertionError("Local acceptance used a different range audit")
    inputs.read(recovery_audit / "run.json", binding["range_audit_run_sha256"])
    inputs.read(recovery_audit / "input_hashes.json", binding["range_audit_inputs_sha256"])
    frozen = inputs.json(binding["recovery_freeze"], binding["recovery_freeze_sha256"])
    inputs.read(binding["local_acceptance_program"], binding["local_acceptance_program_sha256"])
    if frozen["sources"].get(binding["local_acceptance_program"]) != binding["local_acceptance_program_sha256"]:
        raise AssertionError("The acceptance wrapper was not locked by the recovery freeze")
    for name, expected in inputs.json(recovery_audit / "input_hashes.json").items():
        if receipt["input_sha256"].get(name) != expected:
            raise AssertionError("The receipt omitted verified range recovery provenance")
    if receipt["network_requests"] or any(receipt["costs"][key] for key in ("requests", "payload_bytes", "retries")):
        raise AssertionError("The local-only receipt must record zero network requests")
    if len(receipt["records"]) != 210 or not all(row["acquisition"]["reused"] for row in receipt["records"]):
        raise AssertionError("Local acceptance must reuse all selected files")
    measured = parse_gnu_time(inputs.read(acceptance["process_time_path"]).decode())
    if measured["exit_status"] != 0:
        raise AssertionError("The complete local-acceptance process failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=original.DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--range-audit", type=Path, required=True)
    parser.add_argument("--acceptance-run", type=Path, required=True)
    parser.add_argument("--process-log", action="append", default=[], metavar="ATTEMPT=PATH")
    args = parser.parse_args()
    result = audit(args.data.resolve(), args.output.resolve(), args.range_audit.resolve(), args.acceptance_run.resolve(), args.process_log)
    print(json.dumps({key: result[key] for key in ("status", "records", "eligible_to_infer")}))


if __name__ == "__main__":
    main()
