"""Reserve unused paired recordings for the onset-mechanism comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .strum_data import (COMMIT, DATASET_PATH, REPOSITORY, annotation_summary,
                         download_audio, git_blob_sha, sha256)

PROJECT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT / "docs/datasets/klangio_gst"
DEFAULT_ROOT = PROJECT / "docs/datasets/klangio_onset_mechanisms"
PRIOR_RESULTS = PROJECT / "results/strumming_comparison"


def used_recordings(manifest: dict, result_root: Path) -> set[str]:
    """Exclude prior manifest records and recording-specific result folders."""
    used = {row["recording"] for row in manifest["records"]}
    for path in result_root.rglob("*"):
        match = re.fullmatch(r"(recording_\d{4})_(phone|line)", path.name)
        if path.is_dir() and match:
            used.add(match[1])
    return used


def selection_features(row: dict) -> tuple[float, float]:
    span = row["last_onset"] - row["first_onset"]
    if span <= 0:
        raise ValueError("Annotations require a positive bounded span")
    return 60 * row["chord_changes"] / span, (row["events"] - 1) / span


def select_records(catalog: list[dict], excluded: set[str]) -> tuple[list[dict], list[dict]]:
    """Cover two annotation rates, with four recordings per filename group."""
    pool = sorted((row for row in catalog if row["recording"] not in excluded
                   and row["chord_changes"] >= 2 and row["repeated_strums"] >= 2
                   and row["unsupported_events"] == 0), key=lambda row: row["recording"])
    if len({row["recording"] for row in pool}) != len(pool):
        raise ValueError("Recording IDs must be unique")
    groups = ("1", "2", "4")
    for group in groups:
        if sum(row["recording_group"] == group for row in pool) < 4:
            raise ValueError(f"Four eligible recordings required in group {group}")
    rates = {row["recording"]: selection_features(row) for row in pool}
    minimum = [min(pair[i] for pair in rates.values()) for i in range(2)]
    scale = [max(pair[i] for pair in rates.values()) - minimum[i] or 1.0 for i in range(2)]
    points = {name: tuple((pair[i] - minimum[i]) / scale[i] for i in range(2))
              for name, pair in rates.items()}
    chosen, trace = [], []

    def add(row, reason):
        chosen.append(row)
        trace.append({"recording": row["recording"], "reason": reason,
                      "annotated_changes_per_minute": rates[row["recording"]][0],
                      "strums_per_second": rates[row["recording"]][1]})

    for row in pool:
        if row["minor_events"]:
            add(row, "remaining minor-containing recording")
    down = next((row for row in pool if row["direction_group"] == "D"), None)
    if down is None:
        raise ValueError("A down-only recording is required")
    if down not in chosen:
        add(down, "first eligible down-only recording")
    if any(sum(row["recording_group"] == group for row in chosen) > 4 for group in groups):
        raise ValueError("Required coverage exceeds a group quota")
    while len(chosen) < 12:
        for group in groups:
            if sum(row["recording_group"] == group for row in chosen) == 4:
                continue
            candidates = [row for row in pool if row["recording_group"] == group and row not in chosen]

            def distance(row):
                point = points[row["recording"]]
                return min(sum((point[i] - points[other["recording"]][i]) ** 2
                               for i in range(2)) for other in chosen)

            selected = min(candidates, key=lambda row: (-distance(row), row["recording"]))
            add(selected, "largest minimum squared distance in normalized annotation rates")
    return sorted(chosen, key=lambda row: row["recording"]), trace


def build_manifest(root: Path = DEFAULT_ROOT, source_root: Path = SOURCE_ROOT,
                   prior_results: Path = PRIOR_RESULTS) -> dict:
    root, source_root = root.resolve(), source_root.resolve()
    prior_path = source_root / "manifest.json"
    prior = json.loads(prior_path.read_text())
    tree_path = source_root / "source_tree.json"
    tree = json.loads(tree_path.read_text())
    if tree["sha"] != COMMIT or tree.get("truncated"):
        raise ValueError("Unexpected or incomplete source tree")
    if sha256(tree_path) != prior["source_tree_sha256"]:
        raise ValueError("Source tree differs from the previous manifest")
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
    excluded = used_recordings(prior, prior_results)
    selected, trace = select_records(catalog, excluded)

    def relative(path):
        try:
            return path.relative_to(PROJECT).as_posix()
        except ValueError:
            return str(path)

    records = []
    for row in selected:
        name = row["recording"]
        original = source_root / "annotations" / f"{name}.strums"
        change_rate, strum_rate = selection_features(row)
        record = {**row, "split": "confirmation",
                  "annotation": relative(root / "annotations" / original.name),
                  "annotation_sha256": sha256(original),
                  "annotation_git_blob": sources[f"{DATASET_PATH}/{original.name}"]["sha"],
                  "performer": None, "tempo_bpm": None, "technique": None,
                  "annotated_changes_per_minute": change_rate, "strums_per_second": strum_rate,
                  "source_audio": {}}
        for channel in ("phone", "line"):
            path = f"{DATASET_PATH}/{name}_{channel}.wav"
            source = sources[path]
            record[f"{channel}_audio"] = relative(root / "audio" / f"{name}_{channel}.wav")
            record["source_audio"][channel] = {
                "git_blob": source["sha"], "bytes": source["size"],
                "url": f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}"}
        records.append(record)
    return {"version": 1, "study": "onset_mechanisms", "source_commit": COMMIT,
            "selection": "Four recordings per filename group 1/2/4. Include remaining minor recordings and the first down-only recording, then cyclic group-wise farthest-point coverage of min-max normalized annotated change rate and strum rate. Lexicographic ID breaks ties. No predictions are consulted.",
            "independence": "New recordings reserved from the additional processing choices. The released neural model trained or validated on this corpus; this is not independent evaluation of its weights. Filename groups do not establish performer independence.",
            "minor_coverage": "Only one eligible minor-containing recording remains after excluding the previous 16 performances; this confirmation sample is mostly major chords.",
            "excluded_recordings": sorted(excluded), "prior_manifest_sha256": sha256(prior_path),
            "source_tree_sha256": sha256(tree_path), "reference_policy": prior["reference_policy"],
            "selection_trace": trace, "records": records}


def prepare(root: Path = DEFAULT_ROOT, source_root: Path = SOURCE_ROOT,
            prior_results: Path = PRIOR_RESULTS) -> dict:
    manifest = build_manifest(root, source_root, prior_results)
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing manifest differs; refusing replacement")
    root.mkdir(parents=True, exist_ok=True)
    for row in manifest["records"]:
        target = PROJECT / row["annotation"]
        data = (source_root / "annotations" / target.name).read_bytes()
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"Existing annotation differs: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)
    if not path.exists():
        with path.open("x") as handle:
            handle.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "download"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    manifest = prepare(args.root)
    if args.command == "download":
        rows = download_audio(manifest, "confirmation")
        (args.root / "downloads_confirmation.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"manifest": str(args.root / "manifest.json"),
                      "sha256": sha256(args.root / "manifest.json"),
                      "recordings": [row["recording"] for row in manifest["records"]]}))


if __name__ == "__main__":
    main()
