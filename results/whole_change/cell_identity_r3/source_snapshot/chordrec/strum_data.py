"""Load event annotations and prepare a fixed guitar-strumming pilot."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import urllib.request

COMMIT = "929e403f3256b055c1eea27064ae39f36905359e"
REPOSITORY = "Klangio/guitar-strumming-transcription"
DATASET_PATH = "dataset/klangio-gst-mm-2025"
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "docs/datasets/klangio_gst"
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass(frozen=True)
class StrumEvent:
    time: float
    direction: str
    label: str | None
    source_label: str


def normalize_label(label: str) -> str | None:
    match = re.fullmatch(r"([A-G])([#b]?)-(major|minor)", label)
    if match is None:
        return None
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    pitch = (base[match[1]] + {"": 0, "#": 1, "b": -1}[match[2]]) % 12
    return f"{PITCH_CLASSES[pitch]}:{'maj' if match[3] == 'major' else 'min'}"


def read_strums(path: str | Path) -> list[StrumEvent]:
    """Read strictly ordered onset, direction and chord rows."""
    events = []
    previous = -math.inf
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"Expected three columns at line {line_number}: {path}")
        time = float(fields[0])
        if not math.isfinite(time) or time < 0 or time <= previous:
            raise ValueError(f"Invalid or unordered time at line {line_number}: {path}")
        if fields[1] not in {"D", "U", "X"}:
            raise ValueError(f"Unsupported direction at line {line_number}: {path}")
        events.append(StrumEvent(time, fields[1], normalize_label(fields[2]), fields[2]))
        previous = time
    if len(events) < 2:
        raise ValueError(f"At least two events are needed: {path}")
    return events


def reference_intervals(
    events: list[StrumEvent], duration: float | None = None, max_gap: float = 2.0,
) -> list[tuple[float, float, str]]:
    """Hold each label to the next onset; exclude unbounded or long spans.

    The gap threshold marks unverified intervals, not detected rests. No label
    is assigned before the first onset or after the last onset.
    """
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("max_gap must be finite and positive")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("duration must be finite and positive")
    previous = -math.inf
    for event in events:
        if not math.isfinite(event.time) or event.time < 0 or event.time <= previous:
            raise ValueError("Events must have finite, increasing nonnegative times")
        previous = event.time
    result = []
    for left, right in zip(events, events[1:]):
        if left.label is None or right.time - left.time > max_gap:
            continue
        start = left.time
        end = right.time if duration is None else min(right.time, duration)
        if end <= start:
            continue
        if result and result[-1][2] == left.label and abs(result[-1][1] - start) < 1e-9:
            result[-1] = (result[-1][0], end, left.label)
        else:
            result.append((start, end, left.label))
    return result


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def fetch_metadata(root: str | Path = DEFAULT_ROOT, workers: int = 4) -> dict:
    """Fetch the fixed source tree and annotations, preserving verified files."""
    root = Path(root)
    api_url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"
    request = urllib.request.Request(api_url, headers={"User-Agent": "CSC575-strumming-data"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    try:
        tree = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("The source tree must be UTF-8 JSON") from error
    if not isinstance(tree, dict) or tree.get("sha") != COMMIT or tree.get("truncated") is not False:
        raise ValueError("Unexpected or incomplete source tree")
    entries = tree.get("tree")
    if not isinstance(entries, list):
        raise ValueError("Missing source-tree entries")
    annotations = [item for item in entries if isinstance(item, dict) and
                   str(item.get("path", "")).startswith(f"{DATASET_PATH}/") and
                   str(item.get("path", "")).endswith(".strums")]
    if len(annotations) != 82 or len({item["path"] for item in annotations}) != 82:
        raise ValueError("Expected 82 distinct source annotations")
    for item in annotations:
        if (re.fullmatch(re.escape(DATASET_PATH) + r"/recording_\d{4}\.strums", item["path"]) is None or
                item.get("type") != "blob" or not isinstance(item.get("size"), int) or item["size"] < 0 or
                re.fullmatch(r"[0-9a-f]{40}", str(item.get("sha", ""))) is None):
            raise ValueError("Invalid annotation entry in source tree")
    tree_path = root / "source_tree.json"
    tree_bytes = (json.dumps(tree, indent=2) + "\n").encode("utf-8")
    if tree_path.exists():
        if json.loads(tree_path.read_text(encoding="utf-8")) != tree:
            raise ValueError("Existing source tree differs; no files were changed")
        tree_bytes = tree_path.read_bytes()
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("source_commit") != COMMIT or
                manifest.get("source_tree_sha256") != hashlib.sha256(tree_bytes).hexdigest()):
            raise ValueError("Source tree disagrees with the existing manifest")

    def validate(data: bytes, item: dict):
        if len(data) != item["size"] or git_blob_sha(data) != item["sha"]:
            raise ValueError(f"Annotation differs from the fixed source: {item['path']}")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"Annotation is not UTF-8: {item['path']}") from error

    reused, pending = [], []
    for item in annotations:
        path = root / "annotations" / Path(item["path"]).name
        if path.exists():
            validate(path.read_bytes(), item)
            reused.append(path)
        else:
            pending.append((path, item))

    def fetch(job):
        path, item = job
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{item['path']}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        validate(data, item)
        return path, data

    with ThreadPoolExecutor(max_workers=workers) as executor:
        downloaded = list(executor.map(fetch, pending))
    root.mkdir(parents=True, exist_ok=True)
    if not tree_path.exists():
        with tree_path.open("xb") as handle:
            handle.write(tree_bytes)
    for path, data in downloaded:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    return {"root": str(root), "source_commit": COMMIT, "annotations": len(annotations),
            "downloaded": len(downloaded), "reused": len(reused),
            "source_tree_sha256": sha256(tree_path)}


def annotation_summary(path: str | Path) -> dict:
    events = read_strums(path)
    labels = [event.label for event in events]
    gaps = [right.time - left.time for left, right in zip(events, events[1:])]
    directions = sorted({event.direction for event in events})
    return {
        "events": len(events), "first_onset": events[0].time, "last_onset": events[-1].time,
        "chord_changes": sum(a != b and a is not None and b is not None for a, b in zip(labels, labels[1:])),
        "repeated_strums": sum(a == b and a is not None for a, b in zip(labels, labels[1:])),
        "minor_events": sum(label is not None and label.endswith(":min") for label in labels),
        "unsupported_events": sum(label is None for label in labels), "directions": directions,
        "direction_group": "mixed" if len(directions) > 1 else directions[0],
        "maximum_gap": max(gaps), "gaps_over_two_seconds": sum(gap > 2 for gap in gaps),
        "labels": sorted({label for label in labels if label is not None}),
    }


def _choose_group(pool: list[dict], rng: random.Random) -> list[dict]:
    minor = [row for row in pool if row["minor_events"] > 0]
    major = [row for row in pool if row["minor_events"] == 0]
    rng.shuffle(minor)
    rng.shuffle(major)
    if len(minor) < 3 or len(major) < 5:
        raise ValueError("The pilot requires three minor-containing and five major-only recordings per split")
    chosen = minor[:3]
    for direction in ("D", "U"):
        choices = [row for row in major if row["direction_group"] == direction]
        if not choices:
            raise ValueError(f"No major-only {direction} recording")
        chosen.append(choices[0])
    chosen_ids = {row["recording"] for row in chosen}
    chosen.extend(row for row in major if row["direction_group"] == "mixed" and row["recording"] not in chosen_ids)
    if len(chosen) < 8:
        raise ValueError("Not enough mixed-direction recordings")
    return chosen[:8]


def build_manifest(root: str | Path = DEFAULT_ROOT, seed: int = 20261204) -> dict:
    """Select paired recordings from annotation structure before scoring."""
    root = Path(root).resolve()
    project = Path(__file__).resolve().parents[1]
    tree = json.loads((root / "source_tree.json").read_text())
    if tree["sha"] != COMMIT or tree.get("truncated"):
        raise ValueError("Unexpected or incomplete source tree")
    sources = {item["path"]: item for item in tree["tree"]}
    catalog = []
    for path in sorted((root / "annotations").glob("*.strums")):
        source = sources[f"{DATASET_PATH}/{path.name}"]
        if git_blob_sha(path.read_bytes()) != source["sha"]:
            raise ValueError(f"Annotation differs from the fixed source: {path}")
        summary = annotation_summary(path)
        catalog.append({"recording": path.stem, "recording_group": path.stem.split("_")[1][0], **summary})
    if len(catalog) != 82:
        raise ValueError(f"Expected 82 annotation files, found {len(catalog)}")
    eligible = [row for row in catalog if row["chord_changes"] >= 2 and row["repeated_strums"] >= 2 and row["unsupported_events"] == 0]
    rng = random.Random(seed)
    selected = {
        "development": _choose_group([row for row in eligible if row["recording_group"] in {"2", "4"}], rng),
        "confirmation": _choose_group([row for row in eligible if row["recording_group"] == "1"], rng),
    }

    def relative(path: Path) -> str:
        try:
            return path.relative_to(project).as_posix()
        except ValueError:
            return str(path)

    records = []
    for split, rows in selected.items():
        for row in sorted(rows, key=lambda item: item["recording"]):
            name = row["recording"]
            annotation = root / "annotations" / f"{name}.strums"
            record = {
                **row, "split": split, "annotation": relative(annotation),
                "annotation_sha256": sha256(annotation), "annotation_git_blob": sources[f"{DATASET_PATH}/{name}.strums"]["sha"],
                "phone_audio": relative(root / "audio" / f"{name}_phone.wav"),
                "line_audio": relative(root / "audio" / f"{name}_line.wav"),
                "performer": None, "tempo_bpm": None, "technique": None, "source_audio": {},
            }
            for channel in ("phone", "line"):
                path = f"{DATASET_PATH}/{name}_{channel}.wav"
                source = sources[path]
                record["source_audio"][channel] = {"git_blob": source["sha"], "bytes": source["size"], "url": f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}"}
            records.append(record)
    return {
        "version": 1, "source_commit": COMMIT, "seed": seed,
        "selection": "Annotation-only, three minor-containing and five major-only recordings per split; major-only strata include down, up and mixed directions. Development uses recording groups 2/4; confirmation uses group 1. Groups are filename prefixes, not verified performer identities.",
        "independence": "Confirmation labels are reserved from new method development. The released neural checkpoint used its nominal test split for validation, so this is not an independent test of its learned weights.",
        "reference_policy": {"maximum_gap_seconds": 2.0, "leading_audio": "excluded", "after_last_onset": "excluded", "rest_annotations": "not provided", "long_gaps": "exclude the whole interval; do not infer silence"},
        "source_tree_sha256": sha256(root / "source_tree.json"), "catalog": catalog, "records": records,
    }


def download_audio(manifest: dict, split: str, workers: int = 4) -> list[dict]:
    """Download and verify the selected WAV files against source blob hashes."""
    if split not in {"development", "confirmation"}:
        raise ValueError("Unknown split")
    project = Path(__file__).resolve().parents[1]
    jobs = [(row, channel) for row in manifest["records"] if row["split"] == split for channel in ("phone", "line")]

    def fetch(job):
        import soundfile as sf

        row, channel = job
        path = project / row[f"{channel}_audio"]
        source = row["source_audio"][channel]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urllib.request.urlopen(source["url"], timeout=90) as response:
                data = response.read()
            if len(data) != source["bytes"] or git_blob_sha(data) != source["git_blob"]:
                raise ValueError(f"Downloaded WAV does not match source: {path.name}")
            temporary = path.with_suffix(".wav.partial")
            temporary.write_bytes(data)
            temporary.replace(path)
        data = path.read_bytes()
        if len(data) != source["bytes"] or git_blob_sha(data) != source["git_blob"]:
            raise ValueError(f"Existing WAV does not match source: {path.name}")
        info = sf.info(path)
        return {"recording": row["recording"], "split": split, "channel": channel, "path": row[f"{channel}_audio"], "sha256": hashlib.sha256(data).hexdigest(), "git_blob": source["git_blob"], "bytes": len(data), "frames": info.frames, "sample_rate": info.samplerate, "channels": info.channels, "duration": info.duration, "annotation_overrun": max(0, row["last_onset"] - info.duration)}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(fetch, jobs))


def alignment_diagnostic(manifest: dict) -> dict:
    """Compare development channels using 10-ms RMS rises, without labels."""
    import numpy as np
    import soundfile as sf

    project = Path(__file__).resolve().parents[1]
    records = []

    def rise(path):
        audio, sample_rate = sf.read(path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        block = round(sample_rate * 0.01)
        count = len(audio) // block
        rms = np.sqrt(np.mean(audio[:count * block].reshape(count, block) ** 2, axis=1))
        return np.maximum(np.diff(rms, prepend=rms[0]), 0)

    def lag_correlation(phone, line):
        n = min(len(phone), len(line))
        correlations = []
        for lag in range(-10, 11):
            p = phone[max(lag, 0):n + min(lag, 0)]
            q = line[max(-lag, 0):n + min(-lag, 0)]
            p, q = p - p.mean(), q - q.mean()
            denominator = np.linalg.norm(p) * np.linalg.norm(q)
            correlations.append(float(p @ q / denominator) if denominator else 0.0)
        best = int(np.argmax(correlations))
        return {"phone_lag_seconds": (best - 10) * 0.01,
                "peak_correlation": correlations[best], "zero_lag_correlation": correlations[10]}

    for row in manifest["records"]:
        if row["split"] != "development":
            continue
        curves = {channel: rise(project / row[f"{channel}_audio"]) for channel in ("phone", "line")}
        n = min(map(len, curves.values()))
        windows = []
        for start in range(0, n, 1000):
            end = min(start + 1000, n)
            if end - start < 200:
                continue
            windows.append({"start_seconds": start * 0.01, "end_seconds": end * 0.01,
                            **lag_correlation(curves["phone"][start:end], curves["line"][start:end])})
        events = read_strums(project / row["annotation"])
        local_peaks = {}
        for channel, curve in curves.items():
            times = np.arange(len(curve)) * 0.01 + 0.005
            offsets = []
            for event in events:
                indices = np.flatnonzero(np.abs(times - event.time) <= 0.1)
                if len(indices):
                    peak = indices[int(np.argmax(curve[indices]))]
                    offsets.append(float(times[peak] - event.time))
            local_peaks[channel] = {"count": len(offsets), "median_seconds": float(np.median(offsets)),
                                    "p10_seconds": float(np.quantile(offsets, 0.1)),
                                    "p90_seconds": float(np.quantile(offsets, 0.9))}
        records.append({"recording": row["recording"], "whole_recording": lag_correlation(curves["phone"], curves["line"]),
                        "windows": windows, "annotation_local_peak_offsets": local_peaks})
    return {
        "method": "Positive first differences of nonoverlapping 10-ms RMS blocks; normalized correlation over lags from -100 to +100 ms. Positive lag means the phone curve follows the pickup curve.",
        "annotation_check": "Within each annotation's +/-100-ms neighbourhood, locate the largest RMS rise and report its offset. This constrained proximity check does not validate chord labels or prove onset correctness.",
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch-metadata", "prepare", "download", "alignment"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    args = parser.parse_args()
    manifest_path = args.root / "manifest.json"
    if args.command == "fetch-metadata":
        print(json.dumps(fetch_metadata(args.root)))
    elif args.command == "prepare":
        manifest = build_manifest(args.root)
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Existing manifest differs; use a separate data directory")
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"manifest": str(manifest_path), "sha256": sha256(manifest_path), "records": len(manifest["records"])}))
    elif args.command == "download":
        manifest = json.loads(manifest_path.read_text())
        rows = download_audio(manifest, args.split)
        output = args.root / f"downloads_{args.split}.json"
        output.write_text(json.dumps({"manifest_sha256": sha256(manifest_path), "verified_at": datetime.now(timezone.utc).isoformat(), "files": rows}, indent=2) + "\n")
        print(json.dumps({"download_record": str(output), "files": len(rows), "bytes": sum(row["bytes"] for row in rows)}))
    else:
        manifest = json.loads(manifest_path.read_text())
        output = args.root / "alignment_development.json"
        result = {"manifest_sha256": sha256(manifest_path), **alignment_diagnostic(manifest)}
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"alignment_record": str(output), "recordings": len(result["records"])}))


if __name__ == "__main__":
    main()
