"""Compute a fixed contiguous ZIP range from cached metadata; never use the network."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from third_state_acquisition_audit import Inputs, zip_directory


def main():
    inputs = Inputs()
    inputs.read(Path(__file__))
    inputs.read(HERE / "third_state_acquisition_audit.py")
    data_root = ROOT / "docs/datasets/whole_change_confirmation"
    frozen = inputs.json(data_root / "selection_freeze.json")
    selection = inputs.json(data_root / "selection.json", frozen["selection_sha256"])
    source = selection["sources"]["idmt"]
    verified = zip_directory(inputs, source)
    raw = inputs.read(source["directory_cache"]["zip_central"]["path"])
    selected = {row["source"]["archive_path"]: row for row in selection["records"] if row["dataset"] == "idmt"}
    assert len(selected) == 128
    position, entries = 0, []
    while position < len(raw):
        fields = struct.unpack_from("<4s6H3I5H2I", raw, position)
        name_bytes = raw[position + 46:position + 46 + fields[10]]
        name = name_bytes.decode("utf-8" if fields[3] & 0x800 else "cp437")
        entries.append(dict(verified[name], name=name, flags=fields[3], filename_bytes=fields[10],
                            central_extra_bytes=fields[11], selected=name in selected))
        position += 46 + sum(fields[10:13])
    assert position == len(raw)
    entries.sort(key=lambda row: row["header_offset"])
    for current, following in zip(entries, entries[1:]):
        current["next_header_offset"] = following["header_offset"]
        current["minimum_local_payload_end_exclusive"] = current["header_offset"] + 30 + current["filename_bytes"] + current["compressed_size"]
        current["extra_descriptor_padding_budget_bytes"] = following["header_offset"] - current["minimum_local_payload_end_exclusive"]
    chosen = [row for row in entries if row["selected"]]
    assert len(chosen) == 128
    for row in chosen:
        assert all(row[key] == selected[row["name"]]["source"][key] for key in verified[row["name"]])
    first, last = chosen[0], chosen[-1]
    start, end_exclusive = first["header_offset"], last["next_header_offset"]
    inside = [row for row in entries if start <= row["header_offset"] < end_exclusive]
    excluded = [row for row in inside if not row["selected"]]
    extra_audio = [row["name"] for row in excluded if Path(row["name"]).suffix.lower() in {".wav", ".mp3", ".flac", ".aif", ".aiff", ".ogg"}]
    assert not extra_audio
    assert all("/annotation/" in row["name"] or row["name"].endswith("/") for row in excluded)
    assert all(row["flags"] == 0 and row["extra_descriptor_padding_budget_bytes"] == 0 for row in inside)
    compressed = sum(row["compressed_size"] for row in chosen)
    span = end_exclusive - start
    nonselected_compressed = sum(row["compressed_size"] for row in excluded)
    minimum_headers = sum(30 + row["filename_bytes"] for row in inside)
    assert compressed == 205071285 and span == compressed + nonselected_compressed + minimum_headers
    result = {
        "status": "metadata_feasible_transport_untested", "archive_url": source["url"],
        "archive_bytes": source["archive_bytes"], "range_start": start, "range_end_inclusive": end_exclusive - 1,
        "range_bytes": span, "range_header": f"bytes={start}-{end_exclusive - 1}",
        "expected_content_range": f"bytes {start}-{end_exclusive - 1}/{source['archive_bytes']}",
        "selected_members": len(chosen), "all_local_records_in_range": len(inside), "nonselected_records": len(excluded),
        "selected_compressed_bytes": compressed, "overhead_bytes": span - compressed,
        "overhead_percent_of_selected_compressed": 100 * (span - compressed) / compressed,
        "nonselected_compressed_metadata_bytes": nonselected_compressed, "minimum_local_headers_and_names_bytes": minimum_headers,
        "range_MiB": span / 1024 ** 2, "range_percent_of_archive": 100 * span / source["archive_bytes"],
        "unselected_audio": extra_audio,
        "nonselected_types": dict(Counter("directory" if row["name"].endswith("/") else Path(row["name"]).suffix for row in excluded)),
        "first_member": first, "last_member": last,
        "following_member": next(row for row in entries if row["header_offset"] == end_exclusive),
        "all_950_extra_descriptor_padding_budgets_zero": True,
        "local_header_reading_depth": "Local headers were not fetched. All 950 central entries have flags=0, and each next-header offset equals current offset + 30 + central filename byte count + compressed size. Thus the safe span ends exactly at the next member boundary; local extra=0 remains a condition to verify from the fetched headers, not an assumption that central extra=36 applies locally.",
        "request_comparison": {"original_no_retry_requests_for_128_members": 256, "proposed_single_range_requests_no_retry": 1},
        "cost_scope": "This plan retransmits any already verified selected bytes inside the range. No speedup or transfer success has been measured. The full ZIP MD5 remains unverified.",
        "input_sha256": inputs.hashes,
    }
    output = ROOT / "results/whole_change/third_state_range_feasibility"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "run.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    with (output / "members.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inside[0]))
        writer.writeheader()
        writer.writerows(inside)
    print(json.dumps({key: result[key] for key in ("status", "range_header", "range_bytes", "selected_members", "all_local_records_in_range", "overhead_bytes", "overhead_percent_of_selected_compressed", "unselected_audio")}, indent=2))


if __name__ == "__main__":
    main()
