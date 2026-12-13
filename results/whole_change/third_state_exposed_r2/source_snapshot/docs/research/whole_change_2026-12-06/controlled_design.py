"""Freeze source hashes and construction schedules without rendering audio."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import wave
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "docs/datasets/IDMT-SMT-Guitar-isolated"
SEED = 20261206
SR = 44100
METHODS = ("joint_model", "projection_viterbi", "relative")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def source_records():
    manifest = json.loads((DATA / "validation_manifest.json").read_text())
    records = []
    for row in sorted(manifest["recordings"], key=lambda r: r["id"]):
        audio, annotation = DATA / row["audio"], DATA / row["annotation"]
        if digest(audio) != row["audio_sha256"] or digest(annotation) != row["annotation_sha256"]:
            raise ValueError(f"Source hash mismatch: {row['id']}")
        xml = ET.parse(annotation).getroot()
        notes = [(float(e.findtext("onsetSec")), float(e.findtext("offsetSec")),
                  int(e.findtext("pitch"))) for e in xml.findall("transcription/event")]
        index, fingering, quality_shift = Path(row["audio"]).stem.split("-", 2)
        quality, shift = quality_shift.split()
        if (index, fingering, quality) not in (("1", "E1", "Major"), ("2", "E1", "Minor"),
                                               ("3", "A2", "Major"), ("4", "A2", "Minor")):
            raise ValueError("Unexpected fingering or quality")
        root = ({"E1": 4, "A2": 9}[fingering] + int(shift)) % 12
        pitches = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
        label = pitches[root] + (":maj" if quality == "Major" else ":min")
        expected = {(root + x) % 12 for x in (0, 4 if quality == "Major" else 3, 7)}
        if ({n[2] % 12 for n in notes} != expected or row["reference"][0][2] != label
                or max(n[0] for n in notes) > 0.5 or min(n[1] for n in notes) < 2.0):
            raise ValueError("Reference or common-note crop mismatch")
        with wave.open(str(audio)) as stream:
            header = (stream.getnchannels(), stream.getframerate(), stream.getsampwidth(),
                      stream.getnframes(), stream.getcomptype())
        if header != (1, SR, 2, 110250, "NONE"):
            raise ValueError("Unexpected source audio format")
        instrument = "fender" if row["instrument"].startswith("Fender") else "ibanez"
        records.append({"source_id": f"{instrument}_{fingering}_{quality.lower()}_{shift}",
                        "original_id": row["id"], "instrument": row["instrument"],
                        "pair_id": f"{instrument}_{fingering}_{shift}",
                        "cross_instrument_group": f"{fingering}_{shift}",
                        "fingering": fingering, "shift": int(shift), "quality": quality.lower(),
                        "label": label, "audio": str(audio.relative_to(ROOT)),
                        "annotation": str(annotation.relative_to(ROOT)),
                        "audio_sha256": row["audio_sha256"],
                        "annotation_sha256": row["annotation_sha256"],
                        "all_note_interval_seconds": [max(n[0] for n in notes), min(n[1] for n in notes)]})
    if len(records) != 88 or len({r["source_id"] for r in records}) != 88:
        raise ValueError("Expected the complete 88-source collection")
    return sorted(records, key=lambda r: r["source_id"])


def construction(anchor, other, pattern, middle_samples, reattack):
    sources = (anchor, anchor if pattern == "AAA" else other, anchor)
    durations = (66150, middle_samples, 66150)
    segments, blocks, start = [], [], 22050
    for block, (source, samples) in enumerate(zip(sources, durations)):
        blocks.append({"block": block, "start_sample": start, "end_sample": start + samples,
                       "source_id": source["source_id"], "label": source["label"]})
        step = 22050 if reattack == "every_0.5" else samples
        for offset in range(0, samples, step):
            length = min(step, samples - offset)
            segments.append({"block": block, "start_sample": start + offset,
                             "end_sample": start + offset + length,
                             "source_id": source["source_id"], "source_audio_sha256": source["audio_sha256"],
                             "source_start_sample": 22050, "source_end_sample": 22050 + length,
                             "label": source["label"]})
        start += samples
    identifier = f"{anchor['source_id']}__{pattern}__m{middle_samples // 441}__{reattack}"
    reference = ([[0.5, start / SR, anchor["label"]]] if pattern == "AAA" else
                 [[b["start_sample"] / SR, b["end_sample"] / SR, b["label"]] for b in blocks])
    reference = [[0.0, 0.5, "N"]] + reference + [[start / SR, (start + 22050) / SR, "N"]]
    row = {"id": identifier, "anchor_source": anchor["source_id"], "other_source": other["source_id"],
           "pair_id": anchor["pair_id"], "cross_instrument_group": anchor["cross_instrument_group"],
           "pattern": pattern, "middle_seconds": middle_samples / SR, "reattack": reattack,
           "paired_label_contrast": f"{anchor['source_id']}__m{middle_samples // 441}__{reattack}",
           "gain": 1.0, "sample_rate": SR, "samples": start + 22050,
           "duration_seconds": (start + 22050) / SR, "chord_span_seconds": [0.5, start / SR],
           "blocks": blocks, "segments": segments,
           "attack_samples": [s["start_sample"] for s in segments],
           "block_attack_samples": [b["start_sample"] for b in blocks],
           "reference_intervals": reference,
           "true_changes": ([[2.0, anchor["label"], other["label"]],
                             [2.0 + middle_samples / SR, other["label"], anchor["label"]]]
                            if pattern == "ABA" else []),
           "planned_audio": f"results/whole_change/controlled/audio/{identifier}.wav",
           "audio_sha256": None}
    row["construction_sha256"] = hashlib.sha256(encoded({"segments": segments, "gain": 1.0,
                                                         "sample_rate": SR, "fade_samples": 441,
                                                         "padding_samples_each_end": 22050})).hexdigest()
    return row


def validate(records, rows):
    sources = {r["source_id"]: r for r in records}
    assert len(rows) == len({r["id"] for r in rows}) == 704
    assert len({r["construction_sha256"] for r in rows}) == 704
    counts = Counter((r["pattern"], r["middle_seconds"], r["reattack"]) for r in rows)
    assert len(counts) == 8 and set(counts.values()) == {88}
    assert set(Counter(r["pair_id"] for r in records).values()) == {2}
    pairs = {}
    for row in rows:
        a, b = sources[row["anchor_source"]], sources[row["other_source"]]
        assert a["pair_id"] == b["pair_id"] and a["quality"] != b["quality"]
        assert a["label"].split(":")[0] == b["label"].split(":")[0]
        assert row["samples"] - 44100 == sum(s["end_sample"] - s["start_sample"] for s in row["segments"])
        assert row["segments"][0]["start_sample"] == 22050
        assert row["segments"][-1]["end_sample"] == row["samples"] - 22050
        assert all(a["end_sample"] == b["start_sample"] for a, b in zip(row["segments"], row["segments"][1:]))
        assert all(22050 == s["source_start_sample"] < s["source_end_sample"] <= 88200 for s in row["segments"])
        expected_attacks = 3 if row["reattack"] == "none" else (7 if row["middle_seconds"] == 0.5 else 9)
        assert len(row["attack_samples"]) == expected_attacks
        pairs.setdefault(row["paired_label_contrast"], []).append(row)
    assert len(pairs) == 352
    for pair in pairs.values():
        assert len(pair) == 2 and {r["pattern"] for r in pair} == {"AAA", "ABA"}
        assert pair[0]["attack_samples"] == pair[1]["attack_samples"]
        assert pair[0]["samples"] == pair[1]["samples"] and pair[0]["gain"] == pair[1]["gain"]
        for first, second in zip(pair[0]["segments"], pair[1]["segments"]):
            if first["block"] != 1:
                assert first == second


def build():
    records = source_records()
    by_pair = {}
    for record in records:
        by_pair.setdefault(record["pair_id"], []).append(record)
    rows = []
    for anchor in records:
        other, = [r for r in by_pair[anchor["pair_id"]] if r["source_id"] != anchor["source_id"]]
        for pattern, middle, repeat in itertools.product(("AAA", "ABA"), (22050, 66150), ("none", "every_0.5")):
            rows.append(construction(anchor, other, pattern, middle, repeat))
    validate(records, rows)
    rows.sort(key=lambda r: r["id"])
    random.Random(SEED).shuffle(rows)
    orders = list(itertools.permutations(METHODS))
    for index, row in enumerate(rows):
        row["processing_index"] = index
        row["method_order"] = list(orders[index % len(orders)])
    freeze_path = ROOT / "results/complementary_evidence/freeze.json"
    freeze = json.loads(freeze_path.read_text())
    for relative, expected in freeze["sources"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Existing method freeze changed: {relative}")
    for relative, expected in freeze["external_sources"].items():
        if digest(Path(freeze["external_root"]) / relative) != expected:
            raise ValueError(f"External method source changed: {relative}")
    if digest(Path(freeze["checkpoint"])) != freeze["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash changed")
    inputs = [Path(__file__), HERE / "controlled_protocol.md", HERE / "episode_diagnostic.py",
              HERE / "episode_protocol.json", HERE / "aba_contradiction.py", HERE / "aba_contradiction_protocol.json",
              HERE / "controlled_material_inventory.json", DATA / "validation_manifest.json",
              DATA / "annotation_preflight.json", DATA / "audio_sources.json", freeze_path,
              ROOT / "results/strumming_comparison/baseline_selection.json",
              ROOT / "results/strumming_comparison/external/development/run.json"]
    return {
        "version": 1, "status": "Frozen construction and analysis design; audio not rendered and models not run",
        "date": "2026-12-06", "seed": SEED,
        "question": "Do negative local or whole-run evidence cases persist with explicit constructed chord targets?",
        "scope": "Mechanism evidence from previously exposed source recordings; no fresh-recording generalization",
        "counts": {"source_recordings": 88, "directed_anchors": 88, "major_minor_source_pairs": 44,
                   "cross_instrument_fingering_shift_groups": 22, "factor_cells": 8,
                   "clips": 704, "distinct_construction_specs": 704, "paired_label_contrasts": 352,
                   "audio_seconds": sum(r["duration_seconds"] for r in rows),
                   "chord_seconds": sum(r["chord_span_seconds"][1] - 0.5 for r in rows),
                   "scheduled_attacks": sum(len(r["attack_samples"]) for r in rows),
                   "true_changes": sum(len(r["true_changes"]) for r in rows)},
        "factors": {"pattern": ["AAA", "ABA"], "middle_seconds": [0.5, 1.5],
                    "within_each_block_reattack": ["none", "every_0.5"]},
        "construction": {"sample_rate": SR, "channels": 1, "format": "WAV", "subtype": "FLOAT",
                         "decode": "PCM16 integer divided by 32768.0; float64 fade calculation, final float32",
                         "source_crop_samples": [22050, 88200], "outer_block_samples": 66150,
                         "padding_samples_each_end": 22050, "padding_reference": "N; excluded from chord metrics",
                         "padding_reason": "Fixed before rendering: put the initial attack inside the onset finder's analysis window",
                         "gain": 1.0, "gain_scope": "Shared by every source pair and all derived conditions; no normalization",
                         "source_restart": "Every segment restarts at source sample 22050",
                         "fade_samples": 441,
                         "fade_formula": "For k=0..440, sin(pi*k/(2*440))**2 at start, reversed at end; unity elsewhere",
                         "join": "Adjacent half-open chord segments; no overlap, interior gaps, mixing, pitch shift or time stretch",
                         "three_block_attacks": "Always present, including AAA; repeat factor adds attacks inside every block",
                         "byte_identity": "704 distinct specifications; waveform byte distinctness is checked only after future rendering"},
        "methods": {"names": list(METHODS), "projection_switch_penalty": 8.0,
                    "onset_threshold": 0.3, "neural_sample_rate": 16000, "neural_fps": 100,
                    "configuration": "Use the existing frozen model, adapter, feature config and decoding; no new candidate"},
        "analysis": {"change_tolerance_seconds": 0.1, "stable_margin_seconds": 0.1, "zero_tolerance": 1e-12,
                     "primary_reports": ["Full-duration exact chord accuracy", "All unmatched label changes",
                                         "Stable-interior switches", "Both true edges retained on ABA",
                                         "Constructed attacks detected/missed", "Initial attack at 0.5s detection/latency and first N-to-chord entry"],
                     "diagnostic": "Reuse episode_protocol.json on joint-model runs; compute observables before reference categories",
                     "fixed_failure_checks": ["Correctly matched raw-joint transitions with nonpositive local contrast",
                                              "True ABA excursions with nonpositive centre-minus-either-flank projection contrast",
                                              "True ABA excursions with negative absolute centre margin",
                                              "Isolated removal helps versus harms, evaluated without producing edited paths"],
                     "aggregation": "Paired within anchor, then summarize 44 source pairs and instrument/fingering strata; no clip-level independence or significance claim",
                     "repetition_interpretation": "Whole-sequence attack density; the short middle has no internal repeat",
                     "scoring_support": "All constructed chord audio including 10-ms fades and any predicted initial N; only fixed padding is excluded",
                     "padding_overlap": "Keep inherited observables unchanged; attach evaluation-only chord/padding overlap durations for left/centre/right runs and report padding-overlap strata separately",
                     "frame_score_caveat": "Released chord targets are onset-local pulses; frame means are not sustained-chord probabilities",
                     "zero_detected_onsets": "Keep sample; joint/relative predict all N with zero episode rows; projection Viterbi still runs",
                     "negative_outcomes": "Retain detector misses and absent target errors; do not redesign stimuli or tune thresholds"},
        "processing": {"order": "Python Random(20261206).shuffle of lexically sorted clip IDs",
                       "method_order": "Six decoder permutations cycle over shuffled clips after common neural/projection extraction once per clip",
                       "timing": "Record generation, file IO, resampling, shared features, neural inference and each decoder separately; separate load/warmup; cached decode times are not end-to-end method timings"},
        "source_records": records, "clips": rows,
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
        "inherited_method_freeze": {k: freeze[k] for k in ("sources", "external_root", "external_sources", "checkpoint", "checkpoint_sha256")},
        "prohibited": ["Audio rendering or inference during manifest generation", "Using construction labels during inference",
                       "Parameter search", "New repair candidate", "Stimulus changes chosen from model outputs",
                       "Fresh-confirmation claim", "GitHub synchronization"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "check"))
    parser.add_argument("--output", type=Path, default=HERE / "controlled_protocol.json")
    args = parser.parse_args()
    result = build()
    payload = encoded(result)
    if args.action == "write":
        with args.output.open("xb") as stream:
            stream.write(payload)
    elif args.output.read_bytes() != payload:
        raise ValueError("Frozen protocol differs from deterministic regeneration")
    print(json.dumps({"action": args.action, "protocol_sha256": hashlib.sha256(payload).hexdigest(),
                      **result["counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
