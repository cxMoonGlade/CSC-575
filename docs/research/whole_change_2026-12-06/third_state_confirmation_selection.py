"""Prepare the complete prospective source selection from saved metadata only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "docs/datasets/whole_change_confirmation/selection.json"
FRESH = HERE / "fresh_inventory_audit.json"
IDMT = ROOT / "docs/datasets/IDMT-SMT-Guitar"
ARCHIVE_BYTES = 1329918978
CENTRAL_OFFSET = 1329215801
PRIMARY = (
    "1006 1007 1010 1015 1018 1019 1020 1025 1027 1028 "
    "2002 2003 2006 2012 2013 2014 2015 2016 2017 2019 2020 2021 2023 2024 2025 2027 2028 "
    "4002 4006 4010 4012 4016 4017 4018 4019 4020 4021 4022 4024 4027"
).split()
ORIGIN_CACHE = {
    "zip_tail": (Path("/tmp/chordrec_opt2/idmt_zip_tail.bin"), ARCHIVE_BYTES - 100000),
    "zip_central": (Path("/tmp/chordrec_opt2/idmt_zip_central.bin"), CENTRAL_OFFSET),
}
CACHE_ROOT = OUTPUT.parent / "range_cache"
CACHE = {key: (CACHE_ROOT / path.name, offset) for key, (path, offset) in ORIGIN_CACHE.items()}
PREPARATION = CACHE_ROOT / "preparation.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def prepare_cache() -> None:
    """Copy only existing directory metadata and preserve its preparation cost."""
    started = time.perf_counter()
    if PREPARATION.exists():
        saved = json.loads(PREPARATION.read_text())
        for row in saved["files"]:
            require(sha(ROOT / row["path"]) == row["sha256"], "prepared cache changed")
        return
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, (origin, offset) in ORIGIN_CACHE.items():
        begin = time.perf_counter()
        raw = origin.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        target = CACHE[key][0]
        existed = target.exists()
        if existed:
            require(sha(target) == digest, "existing directory cache has different content")
        else:
            with target.open("xb") as stream:
                stream.write(raw)
        require(sha(target) == digest, "copied directory cache differs")
        rows.append({"key": key, "path": relative(target), "origin_absolute_path": str(origin),
                     "offset": offset, "bytes": len(raw), "sha256": digest,
                     "preexisting_identical": existed, "copied_bytes": 0 if existed else len(raw),
                     "copy_and_verify_wall_seconds": time.perf_counter() - begin})
    PREPARATION.write_text(json.dumps({"schema": "source_directory_cache_preparation_v1", "files": rows,
                                      "copied_bytes": sum(x["copied_bytes"] for x in rows),
                                      "network_bytes": 0, "audio_payloads_read": False,
                                      "wall_seconds_before_receipt_write": time.perf_counter() - started},
                                     indent=2, sort_keys=True) + "\n")


class CachedDirectory(io.RawIOBase):
    """Expose saved ZIP directory bytes; any other read fails without networking."""

    def __init__(self) -> None:
        self.position = 0
        self.regions = [(offset, path.read_bytes()) for path, offset in CACHE.values()]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else ARCHIVE_BYTES)
        require(self.position >= 0, "negative ZIP offset")
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = ARCHIVE_BYTES if size < 0 else min(ARCHIVE_BYTES, self.position + size)
        for start, data in self.regions:
            if start <= self.position <= end <= start + len(data):
                result = data[self.position - start:end - start]
                self.position = end
                return result
        raise ValueError("requested ZIP bytes are outside saved directory caches")


def checked_members() -> list[dict]:
    saved = json.loads((IDMT / "archive_members.json").read_text())
    with zipfile.ZipFile(CachedDirectory()) as archive:
        actual = [{"name": x.filename, "size": x.file_size,
                   "compressed_size": x.compress_size, "crc32": f"{x.CRC:08x}",
                   "header_offset": x.header_offset, "compress_type": x.compress_type}
                  for x in archive.infolist()]
    require(actual == saved, "saved ZIP directory differs from archive inventory")
    return saved


def build() -> dict:
    fresh = json.loads(FRESH.read_text())
    tree_path = ROOT / "docs/datasets/klangio_gst/source_tree.json"
    tree = json.loads(tree_path.read_text())
    tree_by_path = {x["path"]: x for x in tree["tree"]}
    require(tree["sha"] == fresh["source_commit"], "Klangio commit mismatch")
    for path, expected in fresh["input_sha256"].items():
        require(sha(ROOT / path) == expected, f"fresh inventory source changed: {path}")
    by_recording = {x["recording"]: x for x in fresh["records"]}
    require(sorted(fresh["remaining_by_group"]["1"] + fresh["remaining_by_group"]["2"]
                   + fresh["remaining_by_group"]["4"]) ==
            sorted("recording_" + x for x in PRIMARY), "fixed forty IDs differ")
    require(by_recording["recording_1009"]["status"] == "potentially_exposed_upstream_prediction",
            "1009 exposure designation changed")
    records = []
    for number in PRIMARY + ["4011"]:
        old = by_recording["recording_" + number]
        is_control = number == "4011"
        expected = "constant_chord_control_inventory" if is_control else "eligible_no_located_project_prediction_exposure"
        require(old["status"] == expected, "Klangio status changed")
        annotation = ROOT / old["annotation"]
        blob = hashlib.sha1(b"blob " + str(annotation.stat().st_size).encode() + b"\0" + annotation.read_bytes()).hexdigest()
        require(sha(annotation) == old["annotation_sha256"] and blob == old["annotation_git_blob"],
                "Klangio annotation mismatch")
        for channel in ("phone", "line"):
            source = old["source_audio"][channel]
            entry = tree_by_path[source["source_path"]]
            require(entry["sha"] == source["git_blob"] and entry["size"] == source["bytes"],
                    "Klangio source blob mismatch")
            identifier = old["recording"] + "_" + channel
            records.append({"id": identifier, "cohort": "klangio_constant_control" if is_control else "klangio_primary",
                            "dataset": "klangio", "recording": old["recording"], "channel": channel,
                            "group_id": old["recording"], "piece_id": None, "tempo": None,
                            "recording_group": old["recording_group"], "direction_group": old["direction_group"],
                            "audio": f"docs/datasets/whole_change_confirmation/audio/{identifier}.wav",
                            "annotation": old["annotation"], "annotation_sha256": old["annotation_sha256"],
                            "annotation_git_blob": old["annotation_git_blob"],
                            "reference_policy": "inherited_klangio_event_hold_max_gap_2s",
                            "duration_seconds": None, "sample_rate": None, "audio_sha256": None,
                            "source": {"kind": "git_blob", **source, "commit": fresh["source_commit"]}})

    members = checked_members()
    members_by_name = {x["name"]: x for x in members}
    metadata_path = IDMT / "metadata_sources.json"
    metadata = json.loads(metadata_path.read_text())
    metadata_by_name = {x["archive_path"]: x for x in metadata["files"]}
    audio_source = json.loads((IDMT / "audio_sources.json").read_text())
    require(metadata["archive_bytes"] == audio_source["archive_bytes"] == ARCHIVE_BYTES,
            "archive size changed")
    selected = [x for x in members if "/dataset4/Ibanez 2820/" in x["name"] and x["name"].endswith(".wav")]
    require(len(selected) == 128, "Ibanez stream is not 128 WAV members")
    for source in sorted(selected, key=lambda x: x["name"]):
        name = source["name"]
        path = PurePosixPath(name)
        tempo, genre = path.parts[3:5]
        match = re.fullmatch(r"(.+)_(\d+)BPM\.wav", path.name)
        require(match is not None and tempo in ("slow", "fast"), "unexpected Ibanez filename")
        piece, bpm = match.group(1), int(match.group(2))
        annotation_name = name.replace("/audio/", "/annotation/chords/")[:-4] + ".csv"
        annotation_info = metadata_by_name[annotation_name]
        annotation_member = members_by_name[annotation_name]
        annotation = IDMT / annotation_info["local_path"]
        raw = annotation.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == annotation_info["sha256"] and
                len(raw) == annotation_info["bytes"] == annotation_member["size"] and
                f"{zlib.crc32(raw):08x}" == annotation_info["crc32"] == annotation_member["crc32"],
                f"Ibanez annotation mismatch: {annotation_name}")
        identifier = f"idmt_ibanez_{tempo}_{piece}"
        records.append({"id": identifier, "cohort": "idmt_ibanez", "dataset": "idmt",
                        "recording": identifier, "channel": "ibanez", "group_id": piece,
                        "piece_id": piece, "tempo": tempo, "bpm": bpm, "genre": genre,
                        "instrument": "Ibanez RG2820", "archive_stream": "Ibanez 2820",
                        "audio": f"docs/datasets/whole_change_confirmation/audio/{identifier}.wav",
                        "annotation": relative(annotation), "annotation_sha256": annotation_info["sha256"],
                        "annotation_source": {"archive_path": annotation_name, **{k: v for k, v in annotation_member.items() if k != "name"}},
                        "reference_policy": "inherited_idmt_load_chords_reduce_label_no_gap_bridge",
                        "duration_seconds": None, "sample_rate": None, "audio_sha256": None,
                        "source": {"kind": "zip_member", "archive_path": name, **{k: v for k, v in source.items() if k != "name"}}})
    ibanez = [x for x in records if x["dataset"] == "idmt"]
    old_inventory = json.loads((HERE / "idmt_continuous_inventory.json").read_text())
    old_pieces = {x["piece_id"] for x in old_inventory["records"]}
    require({x["piece_id"] for x in ibanez} == old_pieces and len(old_pieces) == 64,
            "Ibanez and exposed acoustic-mic repertoire differ")
    for piece in old_pieces:
        require(sorted(x["tempo"] for x in ibanez if x["piece_id"] == piece) == ["fast", "slow"],
                "incomplete or duplicated tempo pair")
    require(len(records) == len({x["id"] for x in records}) == len({x["audio"] for x in records}) == 210,
            "duplicate or missing selected recording")
    inputs = [Path(__file__).resolve(), FRESH, tree_path, HERE / "idmt_continuous_inventory.json",
              HERE / "controlled_protocol.json", IDMT / "archive_members.json", metadata_path,
              IDMT / "audio_sources.json", IDMT / "dataset_description.txt", PREPARATION]
    for item in records:
        inputs.append(ROOT / item["annotation"])
    inputs.extend(path for path, _ in CACHE.values())
    caches = {key: {"path": relative(path), "origin_absolute_path": str(ORIGIN_CACHE[key][0]),
                    "offset": offset, "bytes": path.stat().st_size, "sha256": sha(path)}
              for key, (path, offset) in CACHE.items()}
    return {"schema": "third_state_confirmation_selection_v1", "date": "2026-12-06",
            "status": "metadata_only", "selection_rule": {
                "klangio_primary": "All forty remaining eligible performances in the prior exposure audit, both channels.",
                "klangio_constant_control": "The preidentified constant-chord recording_4011, both channels.",
                "idmt_ibanez": "Every dataset4 Ibanez 2820 WAV member, including both tempi for all64 pieces.",
                "excluded": {"recording_1009": "Potentially exposed saved upstream notebook prediction."},
                "no_filter_on": ["future predictions", "scoreable support", "reference chord composition", "actions", "future metrics"]},
            "counts": {"records": 210, "cohorts": dict(Counter(x["cohort"] for x in records)),
                       "klangio_primary_performances": 40, "idmt_pieces": 64,
                       "idmt_tempi": dict(Counter(x["tempo"] for x in ibanez)),
                       "idmt_genres": dict(Counter(x["genre"] for x in ibanez)),
                       "klangio_primary_audio_bytes": sum(x["source"]["bytes"] for x in records if x["cohort"] == "klangio_primary"),
                       "klangio_control_audio_bytes": sum(x["source"]["bytes"] for x in records if x["cohort"] == "klangio_constant_control"),
                       "idmt_compressed_audio_bytes": sum(x["source"]["compressed_size"] for x in ibanez),
                       "idmt_uncompressed_audio_bytes": sum(x["source"]["size"] for x in ibanez)},
            "sources": {"klangio": {"commit": fresh["source_commit"], "tree": relative(tree_path), "tree_sha256": sha(tree_path)},
                        "idmt": {"url": audio_source["source_url"], "official_dataset_url": audio_source["official_dataset_url"],
                                 "archive_bytes": ARCHIVE_BYTES, "published_full_archive_md5": audio_source["published_full_archive_md5"],
                                 "full_archive_md5_verified": False, "saved_license": audio_source["license"],
                                 "directory_cache": caches, "directory_cache_preparation": {"path": relative(PREPARATION), "sha256": sha(PREPARATION)},
                                 "directory_members_verified": len(members),
                                 "annotation_bytes_verified": True, "audio_payloads_read": False}},
            "dependencies": ["Phone and line share one Klangio performance; filename groups do not identify independent performers.",
                             "Ibanez slow and fast versions share64 compositions, all already exposed through acoustic_mic recordings.",
                             "Ibanez RG2820 also appears in the exposed dataset1 isolated-chord material; this is a new continuous-recording stream, not a project-unseen instrument model.",
                             "Checkpoint-training independence is not established for either dataset."],
            "freeze_sequence": ["Freeze this complete source selection, prospective protocol and method hashes before acquisition.",
                                "Validate every acquired member and header; preserve the selected IDs and record failures without replacement.",
                                "Freeze execution inputs, references, code and headers before model inference."],
            "input_sha256": {relative(path): sha(path) for path in sorted(set(inputs))},
            "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_cache()
    result = build()
    if args.command == "check" or args.output.exists():
        require(json.loads(args.output.read_text()) == result, "prepared selection differs; do not overwrite a frozen selection")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"path": str(args.output), "sha256": sha(args.output), "status": result["status"], "counts": result["counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
