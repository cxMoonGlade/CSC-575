"""Inventory exposed IDMT continuous recordings without audio inference."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec.data import reduce_label
from chordrec.idmt import load_chords
from chordrec.strum_metrics import _chord_reference, _events

WINDOW = 8192 / 22050


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    base = ROOT / "docs/datasets/IDMT-SMT-Guitar"
    dependencies = [Path(__file__), base / "dataset_description.txt", base / "archive_members.json",
                    base / "IDMT-SMT-GUITAR_V2/SMT_GUITAR_dataset_description.pdf",
                    ROOT / "chordrec/idmt.py", ROOT / "chordrec/data.py", ROOT / "chordrec/strum_metrics.py",
                    ROOT / "chordrec/evaluate.py"]
    records = []
    for tempo, folder in (("slow", "IDMT-SMT-Guitar"), ("fast", "IDMT-SMT-Guitar-fast")):
        data = ROOT / "docs/datasets" / folder
        manifest = read(data / "validation_manifest.json")
        if "source_loader_sha256" in manifest:
            assert manifest["source_loader_sha256"] == digest(ROOT / "chordrec/idmt.py")
        audio_meta = read(data / "audio_sources.json")
        meta = read(data / "metadata_sources.json")
        dependencies += [data / name for name in ("validation_manifest.json", "audio_sources.json", "metadata_sources.json")]
        audio_hashes = {r.get("local_path", r["archive_path"]): r["sha256"] for r in audio_meta["recordings"]}
        annotation_hashes = {(r["local_path"] if "local_path" in r else r["annotation"]): r["sha256"] for r in meta["files"]}
        if tempo == "slow":
            guide = "IDMT-SMT-GUITAR_V2/SMT_GUITAR_dataset_description.pdf"
            assert digest(data / guide) == annotation_hashes[guide]
        for row in manifest["recordings"]:
            audio, annotation = data / row["audio"], data / row["annotation"]
            assert digest(audio) == audio_hashes[row["audio"]]
            assert digest(annotation) == annotation_hashes[row["annotation"]]
            if tempo == "fast":
                assert digest(audio) == row["audio_sha256"] and digest(annotation) == row["annotation_sha256"]
            dependencies += [audio, annotation]
            with wave.open(str(audio)) as stream:
                assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype()) == (1, 2, 44100, "NONE")
                duration = stream.getnframes() / stream.getframerate()
            assert abs(duration - row.get("duration_seconds", row.get("audio_seconds"))) < 1e-12
            loaded, symbols = load_chords(annotation)
            if tempo == "fast":
                assert loaded == [tuple(x) for x in row["reference"]]
            chord = _chord_reference(loaded, duration)
            changes = _events(chord)
            categories = Counter()
            label_seconds = Counter()
            for start, end, label in loaded:
                reduced = reduce_label(label)
                category = "unsupported" if reduced is None else "N" if reduced == "N" else reduced.split(":")[1]
                categories[category] += end - start
                if reduced not in (None, "N"):
                    label_seconds[reduced] += end - start
            scoreable = sum(b - a for a, b, _ in chord)
            span = loaded[-1][1] - loaded[0][0]
            assert abs(sum(categories.values()) - span) < 1e-8
            assert abs(scoreable - categories["maj"] - categories["min"]) < 1e-8
            short = [(a, b, label) for a, b, label in chord if b - a < WINDOW]
            adjacent_short = sum(any(abs(t - a) < 1e-9 or abs(t - b) < 1e-9 for a, b, _ in short)
                                 for t, _, _ in changes)
            aba = []
            for left, middle, right in zip(chord, chord[1:], chord[2:]):
                if (abs(left[1] - middle[0]) < 1e-9 and abs(middle[1] - right[0]) < 1e-9
                        and left[2] == right[2] and left[2] != middle[2]):
                    aba.append({"start": middle[0], "end": middle[1], "a": left[2], "b": middle[2],
                                "duration_seconds": middle[1] - middle[0]})
            records.append({"tempo": tempo, "piece_id": row["piece_id"], "audio": str(audio.relative_to(ROOT)),
                            "annotation": str(annotation.relative_to(ROOT)), "audio_sha256": digest(audio),
                            "annotation_sha256": digest(annotation), "audio_bytes": audio.stat().st_size,
                            "audio_seconds": duration, "first_annotated_beat": loaded[0][0],
                            "last_annotated_beat": loaded[-1][1], "unannotated_seconds": duration - span,
                            "scoreable_chord_seconds": scoreable, "scoreable_chord_fraction": scoreable / duration,
                            "major_seconds": categories["maj"], "minor_seconds": categories["min"],
                            "reference_N_seconds": categories["N"], "unsupported_seconds": categories["unsupported"],
                            "major_minor_labels": sorted(label_seconds), "label_seconds": dict(label_seconds),
                            "merged_scoreable_runs": len(chord), "scoreable_change_count": len(changes),
                            "shorter_than_window_runs": len(short), "changes_adjacent_to_short_run": adjacent_short,
                            "reference_ABA_count": len(aba), "reference_ABA_short_middle_count": sum(r["duration_seconds"] < WINDOW for r in aba),
                            "short_reference_runs": short, "reference_ABA": aba,
                            "zero_chord_support": not bool(chord),
                            "converted_symbol_pairs": sorted(set(symbols))})
    assert len(records) == 128 and len({r["piece_id"] for r in records}) == 64
    summaries = []
    for tempo in ("slow", "fast", "all"):
        group = [r for r in records if tempo == "all" or r["tempo"] == tempo]
        numeric = ("audio_seconds", "unannotated_seconds", "scoreable_chord_seconds", "major_seconds", "minor_seconds",
                   "reference_N_seconds", "unsupported_seconds", "merged_scoreable_runs", "scoreable_change_count",
                   "shorter_than_window_runs", "changes_adjacent_to_short_run", "reference_ABA_count",
                   "reference_ABA_short_middle_count", "audio_bytes")
        summary = {"tempo": tempo, "recordings": len(group), "piece_ids": len({r["piece_id"] for r in group}),
                   **{k: sum(r[k] for r in group) for k in numeric},
                   "zero_chord_support": [{"tempo": r["tempo"], "piece_id": r["piece_id"]} for r in group if r["zero_chord_support"]],
                   "zero_scoreable_changes": sum(r["scoreable_change_count"] == 0 for r in group),
                   "supported_label_count": len({x for r in group for x in r["major_minor_labels"]})}
        summary["scoreable_chord_fraction"] = summary["scoreable_chord_seconds"] / summary["audio_seconds"]
        summaries.append(summary)
    members = read(base / "archive_members.json")
    archive = {r["name"]: r for r in members}
    streams = defaultdict(list)
    for name, member in archive.items():
        parts = Path(name).parts
        if len(parts) > 4 and parts[1] == "dataset4" and name.endswith(".wav"):
            streams[parts[2], parts[3]].append(member)
    available = []
    pieces = {r["piece_id"] for r in records}
    for (stream, tempo), group in sorted(streams.items()):
        ids = {Path(r["name"]).stem.rsplit("_", 1)[0] for r in group}
        annotation_paths = [r["name"].replace("/audio/", "/annotation/chords/").removesuffix(".wav") + ".csv" for r in group]
        prefix = f"IDMT-SMT-GUITAR_V2/dataset4/{stream}/{tempo}/"
        all_annotations = [name for name in archive if name.startswith(prefix) and "/annotation/chords/" in name and name.endswith(".csv")]
        available.append({"stream": stream, "tempo": tempo, "archive_audio_files": len(group),
                          "archive_annotation_files": sum(a in archive for a in annotation_paths),
                          "archive_chord_annotation_members": len(all_annotations),
                          "unmatched_audio_annotation_names": [
                              {"audio": audio["name"], "expected_annotation": annotation,
                               "same_piece_annotation_paths": [name for name in all_annotations
                                   if Path(name).stem.rsplit("_", 1)[0] == Path(audio["name"]).stem.rsplit("_", 1)[0]]}
                              for audio, annotation in zip(group, annotation_paths) if annotation not in archive],
                          "local_audio_files_in_original_data_root": sum((base / r["name"]).exists() for r in group),
                          "local_audio_files_in_fast_data_root": sum((ROOT / "docs/datasets/IDMT-SMT-Guitar-fast" / r["name"]).exists() for r in group),
                          "local_annotation_files": sum((base / a).exists() for a in annotation_paths),
                          "compressed_audio_bytes": sum(r["compressed_size"] for r in group),
                          "missing_piece_ids_relative_to_64": sorted(pieces - ids),
                          "new_piece_ids_relative_to_64": sorted(ids - pieces)})
    result = {"date": "2026-12-06", "status": "Read-only feasibility inventory; no new experiment authorized or executed",
              "policy": "Unmodified idmt.load_chords, data.reduce_label and strum_metrics._chord_reference/_events; no extrapolation or gap bridging; N and unsupported excluded",
              "window_seconds": WINDOW, "short_run_definition": "A merged supported reference chord run shorter than 8192/22050 seconds; annotation metadata only",
              "summary": summaries, "records": records, "archive_stream_availability": available,
              "reference_scope": "Beat-attached chord symbols and timings; not independently acoustically verified; no reported 100-ms boundary guarantee",
              "reading_depth": {"guide_path": "docs/datasets/IDMT-SMT-Guitar/IDMT-SMT-GUITAR_V2/SMT_GUITAR_dataset_description.pdf",
                                "direct": "Text of §1.3.4 printed p5, §2.1 pp5–7, §2.2.2 pp10–11; figures not re-examined",
                                "loader": "Full idmt.py and reduce_label; normalization and change/gap handling inspected",
                                "audio": "All128 SHA256 and WAV headers only; no samples listened to or analyzed",
                                "linked_DAFx_paper": "Not read or evaluated for this inventory",
                                "other_stream_labels": "Availability from archive/path metadata only; contents not parsed"},
              "license": "CC BY-NC-ND 4.0 as recorded in existing official-source metadata",
              "independence": "128 tempo versions share64 pieces and are already project-exposed; other streams reuse pieces, microphone/pickup independence is unverified, and training-weight independence is not proved",
              "other_stream_result_search": {"scope": "Project results JSON/CSV text search for stream names", "hits": ["results/optimization_v2/external/selection.json", "results/root_optimization/fast/previous_selection.json"], "interpretation": "Both hits are candidate-stream inventories in acoustic_mic selection metadata; no inference output for other streams identified"},
              "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(dependencies))}}
    destination = HERE / "idmt_continuous_inventory.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"summary": summaries, "availability": available}, indent=2))


if __name__ == "__main__":
    main()
