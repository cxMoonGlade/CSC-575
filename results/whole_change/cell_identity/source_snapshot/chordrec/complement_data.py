"""Reserve paired recordings for the chord-evidence comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .onset_data import used_recordings
from .strum_data import (COMMIT, DATASET_PATH, REPOSITORY, annotation_summary,
                        download_audio, git_blob_sha, read_strums,
                        reference_intervals, sha256)

PROJECT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT / "docs/datasets/klangio_gst"
DEFAULT_ROOT = PROJECT / "docs/datasets/klangio_complementarity"
PRIOR_MANIFESTS = (SOURCE_ROOT / "manifest.json",
                   PROJECT / "docs/datasets/klangio_onset_mechanisms/manifest.json")
PRIOR_RESULTS = (PROJECT / "results/strumming_comparison",
                 PROJECT / "results/onset_mechanisms")
SEED = 20261204


def select_records(catalog: list[dict], excluded: set[str], seed: int = SEED) -> list[dict]:
    """Sample four eligible recordings per filename group in sorted order."""
    if len({row["recording"] for row in catalog}) != len(catalog):
        raise ValueError("Recording IDs must be unique")
    pool = sorted((row for row in catalog if row["recording"] not in excluded
                   and row["chord_changes"] >= 2 and row["repeated_strums"] >= 2
                   and row["unsupported_events"] == 0), key=lambda row: row["recording"])
    rng = random.Random(seed)
    selected = []
    for group in ("1", "2", "4"):
        candidates = [row for row in pool if row["recording_group"] == group]
        if len(candidates) < 4:
            raise ValueError(f"Four eligible recordings required in group {group}")
        selected.extend(rng.sample(candidates, 4))
    return sorted(selected, key=lambda row: row["recording"])


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT).as_posix()
    except ValueError:
        return str(path)


def build_manifest(root: Path = DEFAULT_ROOT, source_root: Path = SOURCE_ROOT,
                   prior_manifests=PRIOR_MANIFESTS, prior_results=PRIOR_RESULTS) -> dict:
    root, source_root = root.resolve(), source_root.resolve()
    documents = [json.loads(path.read_text()) for path in prior_manifests]
    tree_path = source_root / "source_tree.json"
    tree = json.loads(tree_path.read_text())
    if tree["sha"] != COMMIT or tree.get("truncated") is not False:
        raise ValueError("Unexpected or incomplete source tree")
    tree_hash = sha256(tree_path)
    if any(document["source_tree_sha256"] != tree_hash
           or document["source_commit"] != COMMIT for document in documents):
        raise ValueError("Source tree differs from a prior manifest")
    excluded = {row["recording"] for document in documents for row in document["records"]}
    for directory in prior_results:
        excluded.update(used_recordings({"records": []}, directory))
    sources = {item["path"]: item for item in tree["tree"]}
    catalog = []
    for path in sorted((source_root / "annotations").glob("*.strums")):
        source = sources[f"{DATASET_PATH}/{path.name}"]
        if git_blob_sha(path.read_bytes()) != source["sha"]:
            raise ValueError(f"Annotation hash mismatch: {path.name}")
        catalog.append({"recording": path.stem, "recording_group": path.stem.split("_")[1][0],
                        **annotation_summary(path)})
    if len(catalog) != 82:
        raise ValueError("Expected 82 source annotations")
    selected = select_records(catalog, excluded)
    if any(row["minor_events"] for row in selected):
        raise ValueError("The frozen selection is expected to contain major chords only")
    records = []
    for row in selected:
        name = row["recording"]
        original = source_root / "annotations" / f"{name}.strums"
        record = {**row, "split": "confirmation",
                  "annotation": _relative(root / "annotations" / original.name),
                  "annotation_sha256": sha256(original),
                  "annotation_git_blob": sources[f"{DATASET_PATH}/{original.name}"]["sha"],
                  "performer": None, "tempo_bpm": None, "technique": None,
                  "source_audio": {}}
        for channel in ("phone", "line"):
            path = f"{DATASET_PATH}/{name}_{channel}.wav"
            source = sources[path]
            record[f"{channel}_audio"] = _relative(root / "audio" / f"{name}_{channel}.wav")
            record["source_audio"][channel] = {
                "git_blob": source["sha"], "bytes": source["size"],
                "url": f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}"}
        records.append(record)
    return {"version": 1, "study": "complementarity", "source_commit": COMMIT,
            "seed": SEED,
            "selection": "Sample four recordings without replacement from each sorted eligible filename group (1, 2, 4), using one Python random.Random(20261204) generator in that group order. Both audio channels stay together. No predictions are consulted.",
            "eligibility": {"minimum_chord_changes": 2, "minimum_repeated_strums": 2,
                            "unsupported_events": 0},
            "independence": "Recordings reserved from the new method choices. The released model trained or validated on this corpus. Filename groups do not establish performer independence.",
            "reference_scope": "All selected reference chords are major. This sample cannot establish performance on minor chords. Continuous intervals are derived from event labels and have not been manually verified.",
            "excluded_recordings": sorted(excluded),
            "prior_manifest_sha256": {_relative(path): sha256(path) for path in prior_manifests},
            "prior_result_roots": [_relative(path) for path in prior_results],
            "source_tree_sha256": tree_hash,
            "selection_source_sha256": sha256(Path(__file__)),
            "reference_policy": documents[0]["reference_policy"], "records": records}


def _save_once(path: Path, data: bytes):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs; refusing replacement: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def _save_json(path: Path, value):
    _save_once(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def prepare(root: Path = DEFAULT_ROOT, source_root: Path = SOURCE_ROOT) -> dict:
    manifest = build_manifest(root, source_root)
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing manifest differs; refusing replacement")
    for row in manifest["records"]:
        target = PROJECT / row["annotation"]
        data = (source_root / "annotations" / target.name).read_bytes()
        _save_once(target, data)
    if not path.exists():
        _save_json(path, manifest)
    return manifest


def download(manifest: dict, root: Path = DEFAULT_ROOT) -> dict:
    files = download_audio(manifest, "confirmation")
    by_id = {(row["recording"], row["channel"]): row for row in files}
    reference_seconds, changes = 0.0, 0
    for row in manifest["records"]:
        phone, line = (by_id[(row["recording"], channel)] for channel in ("phone", "line"))
        if phone["duration"] != line["duration"]:
            raise ValueError(f"Paired durations differ: {row['recording']}")
        if phone["annotation_overrun"] or line["annotation_overrun"]:
            raise ValueError(f"Annotation exceeds audio: {row['recording']}")
        reference = reference_intervals(read_strums(PROJECT / row["annotation"]),
                                        duration=phone["duration"], max_gap=2.0)
        reference_seconds += 2 * sum(end - start for start, end, _ in reference)
        changes += 2 * sum(abs(left[1] - right[0]) < 1e-9
                           for left, right in zip(reference, reference[1:]))
    _save_json(root / "downloads_confirmation.json", files)
    summary = {"manifest_sha256": sha256(root / "manifest.json"),
               "performances": len(manifest["records"]), "audio_files": len(files),
               "audio_seconds": sum(row["duration"] for row in files),
               "source_audio_bytes": sum(row["bytes"] for row in files),
               "scoreable_seconds": reference_seconds, "scored_chord_changes": changes,
               "minor_reference_seconds": 0.0, "paired_durations_equal": True,
               "maximum_annotation_overrun": 0.0, "recognizer_predictions_run": False}
    _save_json(root / "preinference_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "download"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    manifest = prepare(args.root)
    summary = download(manifest, args.root) if args.command == "download" else {}
    print(json.dumps({"manifest": str(args.root / "manifest.json"),
                      "sha256": sha256(args.root / "manifest.json"),
                      "recordings": [row["recording"] for row in manifest["records"]],
                      **summary}))


if __name__ == "__main__":
    main()
