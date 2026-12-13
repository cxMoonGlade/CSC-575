"""Render the fixed controlled schedule and verify every constructed sample."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import time
import wave

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = Path(__file__).with_name("controlled_protocol.json")
SR, FADE, PADDING = 44100, 441, 22050


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def rooted(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a root-relative path: {relative}")
    destination = (Path(root) / path).resolve()
    if not destination.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path leaves the project root: {relative}")
    return destination


def construction_digest(clip):
    return hashlib.sha256(encoded({"segments": clip["segments"], "gain": clip["gain"],
                                  "sample_rate": clip["sample_rate"], "fade_samples": FADE,
                                  "padding_samples_each_end": PADDING})).hexdigest()


def validate_clip(clip, sources):
    if (clip["sample_rate"] != SR or clip["gain"] != 1.0 or clip["pattern"] not in ("AAA", "ABA")
            or clip["middle_seconds"] not in (.5, 1.5) or clip["reattack"] not in ("none", "every_0.5")):
        raise ValueError("Clip changes a fixed construction factor")
    middle = int(round(clip["middle_seconds"] * SR))
    lengths = (66150, middle, 66150)
    expected_samples = 2 * PADDING + sum(lengths)
    if clip["samples"] != expected_samples or clip["duration_seconds"] != expected_samples / SR:
        raise ValueError("Clip sample count differs from its fixed blocks and padding")
    if Path(clip["planned_audio"]).name != clip["id"] + ".wav":
        raise ValueError("Audio filename differs from clip ID")
    anchor, other = sources[clip["anchor_source"]], sources[clip["other_source"]]
    if (anchor["pair_id"] != other["pair_id"] or anchor["quality"] == other["quality"]
            or anchor["label"].split(":")[0] != other["label"].split(":")[0]):
        raise ValueError("A and B must be opposite-quality sources in one pair")
    source_ids = (anchor["source_id"], anchor["source_id"] if clip["pattern"] == "AAA" else other["source_id"], anchor["source_id"])
    blocks, segments, cursor = [], [], PADDING
    for block, (source_id, length) in enumerate(zip(source_ids, lengths)):
        source = sources[source_id]
        blocks.append({"block": block, "start_sample": cursor, "end_sample": cursor + length,
                       "source_id": source_id, "label": source["label"]})
        step = PADDING if clip["reattack"] == "every_0.5" else length
        for offset in range(0, length, step):
            samples = min(step, length - offset)
            segments.append({"block": block, "start_sample": cursor + offset,
                             "end_sample": cursor + offset + samples, "source_id": source_id,
                             "source_audio_sha256": source["audio_sha256"], "source_start_sample": PADDING,
                             "source_end_sample": PADDING + samples, "label": source["label"]})
        cursor += length
    if clip["blocks"] != blocks or clip["segments"] != segments:
        raise ValueError("Block, crop or segment schedule differs from the fixed design")
    if (clip["attack_samples"] != [s["start_sample"] for s in segments]
            or clip["block_attack_samples"] != [b["start_sample"] for b in blocks]):
        raise ValueError("Recorded attacks differ from segment starts")
    expected_reference = ([[.5, cursor / SR, anchor["label"]]] if clip["pattern"] == "AAA" else
                          [[b["start_sample"] / SR, b["end_sample"] / SR, b["label"]] for b in blocks])
    expected_reference = [[0.0, .5, "N"]] + expected_reference + [[cursor / SR, expected_samples / SR, "N"]]
    expected_changes = ([] if clip["pattern"] == "AAA" else
                        [[2.0, anchor["label"], other["label"]], [2.0 + middle / SR, other["label"], anchor["label"]]])
    if (clip["reference_intervals"] != expected_reference or clip["true_changes"] != expected_changes
            or clip["chord_span_seconds"] != [.5, cursor / SR]):
        raise ValueError("References differ from the constructed chord spans")
    if construction_digest(clip) != clip["construction_sha256"]:
        raise ValueError("Construction hash differs")


def preflight(protocol, root=ROOT, check_inputs=True):
    sources = {r["source_id"]: r for r in protocol["source_records"]}
    clips = protocol["clips"]
    if (len(sources) != 88 or len(protocol["source_records"]) != 88 or len(clips) != 704
            or protocol["counts"]["clips"] != 704):
        raise ValueError("Expected 88 sources and 704 fixed construction specifications")
    settings = protocol["construction"]
    for key, expected in {"sample_rate": SR, "channels": 1, "format": "WAV", "subtype": "FLOAT",
                          "fade_samples": FADE, "padding_samples_each_end": PADDING, "gain": 1.0,
                          "outer_block_samples": 66150, "source_crop_samples": [22050, 88200]}.items():
        if settings[key] != expected:
            raise ValueError(f"Construction setting differs: {key}")
    if len({r["id"] for r in clips}) != 704 or len({r["planned_audio"] for r in clips}) != 704:
        raise ValueError("Clip IDs and output paths must be unique")
    if len({r["construction_sha256"] for r in clips}) != 704:
        raise ValueError("Construction specifications are not distinct")
    if [r["processing_index"] for r in clips] != list(range(704)):
        raise ValueError("Stored processing order is not contiguous")
    for clip in clips:
        rooted(root, clip["planned_audio"])
        validate_clip(clip, sources)
    cells = Counter((r["pattern"], r["middle_seconds"], r["reattack"]) for r in clips)
    if len(cells) != 8 or set(cells.values()) != {88}:
        raise ValueError("Fixed factor cells are incomplete")
    pairs = defaultdict(list)
    for clip in clips:
        pairs[clip["paired_label_contrast"]].append(clip)
    if len(pairs) != 352:
        raise ValueError("Expected 352 paired AAA/ABA constructions")
    for pair in pairs.values():
        if len(pair) != 2 or {c["pattern"] for c in pair} != {"AAA", "ABA"}:
            raise ValueError("Incomplete paired label contrast")
        a, b = pair
        if a["attack_samples"] != b["attack_samples"] or a["samples"] != b["samples"]:
            raise ValueError("Paired attack schedules or lengths differ")
        if [s for s in a["segments"] if s["block"] != 1] != [s for s in b["segments"] if s["block"] != 1]:
            raise ValueError("Paired outer construction specifications differ")
    if check_inputs:
        for relative, expected in protocol["input_sha256"].items():
            if digest(rooted(root, relative)) != expected:
                raise ValueError(f"Frozen protocol input differs: {relative}")
    for source in sources.values():
        audio, annotation = rooted(root, source["audio"]), rooted(root, source["annotation"])
        if digest(audio) != source["audio_sha256"] or digest(annotation) != source["annotation_sha256"]:
            raise ValueError(f"Source hash differs: {source['source_id']}")
        info = sf.info(audio)
        if (info.channels, info.samplerate, info.frames, info.format, info.subtype) != (1, SR, 110250, "WAV", "PCM_16"):
            raise ValueError("Source audio must retain native mono PCM16 format")
        onset, offset = source["all_note_interval_seconds"]
        if onset > .5 or offset < 2.0:
            raise ValueError("The fixed crop leaves the annotated all-note interval")
    return {"sources": 88, "clips": 704, "factor_cells": 8, "paired_label_contrasts": 352,
            "distinct_construction_hashes": 704, "audio_rendered": False}


def load_sources(protocol, root=ROOT):
    arrays, metadata = {}, []
    for source in protocol["source_records"]:
        path = rooted(root, source["audio"])
        if digest(path) != source["audio_sha256"]:
            raise ValueError("Source changed before decoding")
        values, sr = sf.read(path, dtype="int16", always_2d=True)
        if sr != SR or values.shape != (110250, 1):
            raise ValueError("Decoded source dimensions differ")
        arrays[source["source_id"]] = values[:, 0]
        metadata.append({"source_id": source["source_id"], "audio": source["audio"],
                         "audio_sha256": source["audio_sha256"], "samples": len(values), "sample_rate": sr,
                         "integer_pcm_sha256": hashlib.sha256(values.astype("<i2").tobytes()).hexdigest()})
    return arrays, metadata


def render_clip(clip, integer_sources):
    """Apply the specified fades to PCM16 crops without level normalization."""
    output = np.zeros(clip["samples"], dtype=np.float32)
    ramp = np.sin(np.pi * np.arange(FADE, dtype=np.float64) / (2 * (FADE - 1))) ** 2
    for segment in clip["segments"]:
        source = integer_sources[segment["source_id"]]
        if source.ndim != 1 or source.dtype != np.int16:
            raise ValueError("Renderer expects original mono PCM16 integers")
        crop = source[segment["source_start_sample"]:segment["source_end_sample"]].astype(np.float64) / 32768.0
        start, end = segment["start_sample"], segment["end_sample"]
        if len(crop) != end - start or len(crop) < 2 * FADE:
            raise ValueError("Invalid source crop or fade length")
        envelope = np.ones(len(crop), dtype=np.float64)
        envelope[:FADE], envelope[-FADE:] = ramp, ramp[::-1]
        output[start:end] = (crop * envelope * clip["gain"]).astype(np.float32)
    return output


def write_float_wav(path, values):
    """Write deterministic IEEE_FLOAT WAV bytes, including the sample count."""
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Expected a finite mono float32 waveform")
    payload = values.astype("<f4", copy=False).tobytes()
    header = struct.pack("<4sI4s4sIHHIIHH4sII4sI", b"RIFF", 48 + len(payload), b"WAVE",
                         b"fmt ", 16, 3, 1, SR, SR * 4, 4, 32, b"fact", 4, len(values), b"data", len(payload))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(header)
        stream.write(payload)
    return payload


def float_payload(path):
    """Read RIFF chunks independently of the audio writer."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE" or struct.unpack_from("<I", data, 4)[0] + 8 != len(data):
        raise ValueError("Invalid RIFF length or format")
    chunks, offset = {}, 12
    while offset < len(data):
        name, size = struct.unpack_from("<4sI", data, offset)
        if name in chunks or offset + 8 + size > len(data):
            raise ValueError("Duplicate or truncated RIFF chunk")
        chunks[name] = data[offset + 8:offset + 8 + size]
        offset += 8 + size + size % 2
    if struct.unpack("<HHIIHH", chunks[b"fmt "]) != (3, 1, SR, SR * 4, 4, 32):
        raise ValueError("Expected mono 44.1-kHz IEEE_FLOAT encoding")
    payload = chunks[b"data"]
    if len(payload) % 4 or struct.unpack("<I", chunks[b"fact"])[0] != len(payload) // 4:
        raise ValueError("WAV sample count differs from the data chunk")
    return payload


def independent_sources(protocol, root=ROOT):
    """Decode integer samples with wave rather than the renderer's SoundFile path."""
    result = {}
    for source in protocol["source_records"]:
        path = rooted(root, source["audio"])
        if digest(path) != source["audio_sha256"]:
            raise ValueError("Source hash differs during independent verification")
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes(), stream.getcomptype()) != (1, 2, SR, 110250, "NONE"):
                raise ValueError("Independent source format check failed")
            result[source["source_id"]] = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    return result


def verify_clip(clip, path, original_sources):
    """Check output samples against source integers and the mathematical envelope."""
    info = sf.info(path)
    if (info.channels, info.samplerate, info.frames, info.format, info.subtype) != (1, SR, clip["samples"], "WAV", "FLOAT"):
        raise ValueError("Rendered audio header differs from the specification")
    payload = float_payload(path)
    decoded, sr = sf.read(path, dtype="float32")
    if sr != SR or decoded.astype("<f4", copy=False).tobytes() != payload or not np.isfinite(decoded).all():
        raise ValueError("Independent audio decoding differs from stored finite float32 bytes")
    edge_bytes = PADDING * 4
    if payload[:edge_bytes] != bytes(edge_bytes) or payload[-edge_bytes:] != bytes(edge_bytes):
        raise ValueError("Padding is not exactly positive-zero samples")
    covered = np.zeros(clip["samples"], dtype=bool)
    endpoint_count = 0
    for segment in clip["segments"]:
        start, end = segment["start_sample"], segment["end_sample"]
        if np.any(covered[start:end]) or start < PADDING or end > clip["samples"] - PADDING:
            raise ValueError("Segment coverage overlaps or enters padding")
        covered[start:end] = True
        length = end - start
        index = np.arange(length)
        endpoint_distance = np.minimum(index, length - 1 - index)
        phase_index = np.minimum(endpoint_distance, FADE - 1).astype(np.float64)
        envelope = np.sin(phase_index * np.pi / (2 * (FADE - 1))) ** 2
        original = original_sources[segment["source_id"]][segment["source_start_sample"]:segment["source_end_sample"]]
        expected = (original.astype(np.float64) / 32768.0 * clip["gain"] * envelope).astype("<f4")
        if len(expected) != length or payload[start * 4:end * 4] != expected.tobytes():
            raise ValueError(f"Source crop or fade differs: {clip['id']} block {segment['block']}")
        if decoded[start] != 0.0 or decoded[end - 1] != 0.0:
            raise ValueError("Fade endpoints are not zero")
        endpoint_count += 2
    if not covered[PADDING:-PADDING].all() or covered[:PADDING].any() or covered[-PADDING:].any():
        raise ValueError("Chord coverage has gaps or enters padding")
    return {"id": clip["id"], "audio_sha256": digest(path),
            "waveform_sha256": hashlib.sha256(payload).hexdigest(),
            "construction_sha256": construction_digest(clip), "samples": len(decoded),
            "padding_samples_checked": 2 * PADDING, "segments_checked": len(clip["segments"]),
            "zero_fade_endpoints_checked": endpoint_count,
            "source_crop_and_fade_exact": True, "padding_exact_zero": True,
            "outer_block_sha256": [hashlib.sha256(payload[b["start_sample"] * 4:b["end_sample"] * 4]).hexdigest()
                                   for b in clip["blocks"] if b["block"] != 1]}


def duplicate_groups(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row["id"])
    return [ids for _, ids in sorted(grouped.items()) if len(ids) > 1]


def verify_paired_outer_blocks(protocol, checked):
    by_id = {r["id"]: r for r in checked}
    grouped = defaultdict(list)
    for clip in protocol["clips"]:
        grouped[clip["paired_label_contrast"]].append(clip)
    pairs = []
    for name, clips in sorted(grouped.items()):
        if len(clips) != 2 or {c["pattern"] for c in clips} != {"AAA", "ABA"}:
            raise ValueError("Incomplete AAA/ABA comparison")
        a, b = clips
        if by_id[a["id"]]["outer_block_sha256"] != by_id[b["id"]]["outer_block_sha256"]:
            raise ValueError("Paired outer block bytes differ")
        pairs.append({"paired_label_contrast": name, "clip_ids": [a["id"], b["id"]],
                      "outer_block_bytes_identical": True,
                      "outer_block_sha256": by_id[a["id"]]["outer_block_sha256"]})
    return pairs


def verify_written(protocol, rendered_rows, root=ROOT):
    """Verify every clip, paired outer block and actual hash-distinctness result."""
    started = time.perf_counter()
    sources = {s["source_id"]: s for s in protocol["source_records"]}
    originals = independent_sources(protocol, root)
    recorded = {r["id"]: r for r in rendered_rows}
    if len(recorded) != len(rendered_rows) or set(recorded) != {r["id"] for r in protocol["clips"]}:
        raise ValueError("Rendered clip set differs from the construction manifest")
    checked = []
    for clip in protocol["clips"]:
        validate_clip(clip, sources)
        row = recorded[clip["id"]]
        if row["audio"] != clip["planned_audio"] or row["construction_sha256"] != clip["construction_sha256"]:
            raise ValueError("Rendered row differs from its fixed path or construction")
        result = verify_clip(clip, rooted(root, row["audio"]), originals)
        for key in ("audio_sha256", "waveform_sha256", "construction_sha256", "samples"):
            if result[key] != row[key]:
                raise ValueError(f"Rendered metadata mismatch: {clip['id']}/{key}")
        checked.append(result)
    pairs = verify_paired_outer_blocks(protocol, checked)
    duplicate_audio = duplicate_groups(checked, "audio_sha256")
    duplicate_waveforms = duplicate_groups(checked, "waveform_sha256")
    return {"clips_checked": len(checked), "paired_outer_blocks_checked": len(pairs),
            "structural_checks_passed": True,
            "audio_hashes_distinct": not duplicate_audio, "waveform_hashes_distinct": not duplicate_waveforms,
            "duplicate_audio_groups": duplicate_audio, "duplicate_waveform_groups": duplicate_waveforms,
            "distinctness_policy": "Report the actual result; do not alter the stimulus construction if hashes coincide.",
            "verification_seconds": time.perf_counter() - started,
            "independence": "Source PCM decoded with wave; output decoded with SoundFile and RIFF parsing; envelope checked from distance to segment endpoints.",
            "clips": checked, "pairs": pairs}


def render_study(protocol, manifest_path, output_manifest, root=ROOT):
    started = time.perf_counter()
    source_start = time.perf_counter()
    preflight(protocol, root)
    sources, source_metadata = load_sources(protocol, root)
    source_seconds = time.perf_counter() - source_start
    output_manifest = Path(output_manifest)
    verification_path = output_manifest.with_name("construction_verification.json")
    outputs = [rooted(root, row["planned_audio"]) for row in protocol["clips"]]
    if output_manifest.exists() or verification_path.exists() or any(path.exists() for path in outputs):
        raise FileExistsError("Rendering requires absent output files and manifests")
    rows = []
    for clip, path in zip(protocol["clips"], outputs):
        phase_start = time.perf_counter()
        samples = render_clip(clip, sources)
        compute_seconds = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        payload = write_float_wav(path, samples)
        write_seconds = time.perf_counter() - phase_start
        rows.append({"id": clip["id"], "audio": clip["planned_audio"], "audio_sha256": digest(path),
                     "waveform_sha256": hashlib.sha256(payload).hexdigest(),
                     "construction_sha256": clip["construction_sha256"], "samples": len(samples), "sample_rate": SR,
                     "processing_index": clip["processing_index"], "render_compute_seconds": compute_seconds,
                     "write_seconds": write_seconds, "audio_bytes": path.stat().st_size})
    verification = verify_written(protocol, rows, root)
    verification_path.parent.mkdir(parents=True, exist_ok=True)
    with verification_path.open("xb") as stream:
        stream.write(encoded(verification))
    manifest_sha256 = digest(manifest_path)
    result = {"version": 1, "protocol": {"path": str(Path(manifest_path).resolve().relative_to(Path(root).resolve())), "sha256": manifest_sha256},
              "protocol_sha256": manifest_sha256,
              "renderer": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": digest(__file__)},
              "sources": source_metadata, "clips": rows,
              "artifact_hashes": {r["audio"]: r["audio_sha256"] for r in rows},
              "verification": {"path": str(verification_path.resolve().relative_to(Path(root).resolve())), "sha256": digest(verification_path)},
              "timing": {"source_validation_and_read_seconds": source_seconds,
                         "render_compute_seconds": sum(r["render_compute_seconds"] for r in rows),
                         "write_seconds": sum(r["write_seconds"] for r in rows),
                         "verification_seconds": verification["verification_seconds"],
                         "wall_seconds_before_manifest_write": time.perf_counter() - started,
                         "interpretation": "Audio construction and verification only; no feature extraction, neural inference or method evaluation."},
              "versions": {"numpy": np.__version__, "soundfile": sf.__version__},
              "inference_performed": False}
    with output_manifest.open("xb") as stream:
        stream.write(encoded(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "render", "verify"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--render-manifest", type=Path, default=ROOT / "results/whole_change/controlled/render_manifest.json")
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    manifest_hash = digest(args.manifest)
    if args.expected_manifest_sha256 and args.expected_manifest_sha256 != manifest_hash:
        parser.error("Protocol hash differs from the expected freeze")
    protocol = json.loads(args.manifest.read_text())
    if args.action == "preflight":
        print(json.dumps({"protocol_sha256": manifest_hash, **preflight(protocol)}))
    elif args.action == "render":
        from controlled_execute import check
        frozen_protocol = check()
        if encoded(protocol) != encoded(frozen_protocol):
            raise ValueError("Requested rendering protocol differs from the execution freeze")
        result = render_study(protocol, args.manifest, args.render_manifest)
        check()
        print(json.dumps({"clips": len(result["clips"]), "protocol_sha256": manifest_hash,
                          "manifest": str(args.render_manifest), "timing": result["timing"]}))
    else:
        preflight(protocol)
        saved = json.loads(args.render_manifest.read_text())
        if saved["protocol_sha256"] != manifest_hash:
            raise ValueError("Rendered manifest belongs to another protocol")
        result = verify_written(protocol, saved["clips"])
        print(json.dumps({k: result[k] for k in ("clips_checked", "paired_outer_blocks_checked", "structural_checks_passed",
                                               "audio_hashes_distinct", "waveform_hashes_distinct", "verification_seconds")}))


if __name__ == "__main__":
    main()
