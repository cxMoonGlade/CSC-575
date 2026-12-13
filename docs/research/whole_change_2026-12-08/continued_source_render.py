"""Construct fixed source superpositions without reading recognition outputs."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import wave
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
SOURCE_PROTOCOL = Path("docs/research/whole_change_2026-12-06/controlled_protocol.json")
AUDIO_DIR = Path("results/whole_change/continued_source/audio")
SR, SOURCE_SAMPLES, SAMPLES, FADE = 44100, 110250, 198450, 441
GAIN = 0.5
CONDITIONS = ("retain", "at_remove", "early_remove")
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def rooted(root, relative):
    path = Path(relative)
    root = Path(root).resolve()
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a project-relative path")
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Path leaves the project")
    return result


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth(),
                stream.getnframes(), stream.getcomptype()) != (SR, 1, 2, SOURCE_SAMPLES, "NONE"):
            raise ValueError("Expected original mono 44.1 kHz, 2.5 s PCM16 source")
        return np.frombuffer(stream.readframes(SOURCE_SAMPLES), dtype="<i2").copy()


def pcm_statistics(values, first_onset):
    """Describe every source with the same fixed windows; do not select sources."""
    if values.dtype != np.int16 or values.shape != (SOURCE_SAMPLES,):
        raise ValueError("Invalid native source array")
    x = values.astype(np.float64) / 32768.0

    def stats(v):
        return {"samples": len(v), "peak": float(np.max(np.abs(v))) if len(v) else None,
                "rms": float(np.sqrt(np.mean(v * v))) if len(v) else None,
                "nonzero_samples": int(np.count_nonzero(v))}

    nonzero = np.flatnonzero(values)
    index = int(round(first_onset * SR)) + int(1.5 * SR)
    return {"scale": "PCM16 / 32768.0; no normalization", "whole": stats(x),
            "before_first_xml_onset": stats(x[:int(np.ceil(first_onset * SR))]),
            "last_10ms": stats(x[-FADE:]), "last_100ms": stats(x[-4410:]),
            "last_five_100ms": [stats(x[i:i + 4410]) for i in range(88200, 110250, 4410)],
            "old_at_new_first_100ms": stats(x[index:index + 4410]),
            "first_sample": float(x[0]), "last_sample": float(x[-1]),
            "first_nonzero_sample": int(nonzero[0]) if len(nonzero) else None,
            "last_nonzero_sample": int(nonzero[-1]) if len(nonzero) else None,
            "trailing_zero_samples": int(SOURCE_SAMPLES - 1 - nonzero[-1]) if len(nonzero) else SOURCE_SAMPLES,
            "full_scale_samples": int(np.count_nonzero((values == -32768) | (values == 32767)))}


def read_source(record, root=ROOT):
    """Validate saved hashes, XML identities and native PCM before describing a source."""
    audio, annotation = (rooted(root, record[k]) for k in ("audio", "annotation"))
    if digest(audio) != record["audio_sha256"] or digest(annotation) != record["annotation_sha256"]:
        raise ValueError("Original source hash changed")
    xml = ET.parse(annotation).getroot()
    if xml.tag != "instrumentRecording" or xml.findtext("globalParameter/audioFileName") != audio.name:
        raise ValueError("XML/audio identity mismatch")
    notes = []
    for event in xml.findall("transcription/event"):
        pitch = float(event.findtext("pitch"))
        start, end = float(event.findtext("onsetSec")), float(event.findtext("offsetSec"))
        if not np.isfinite([pitch, start, end]).all() or not pitch.is_integer() or not 0 <= pitch <= 127 or not 0 <= start < end <= 2.5:
            raise ValueError("Invalid XML note")
        notes.append({"pitch": int(pitch), "onset_seconds": start, "offset_seconds": end,
                      "fret": event.findtext("fretNumber"), "string": event.findtext("stringNumber"),
                      "excitation_style": event.findtext("excitationStyle"),
                      "expression_style": event.findtext("expressionStyle")})
    if not notes or any(n["offset_seconds"] != 2.5 for n in notes):
        raise ValueError("Expected the complete, previously inventoried note intervals")
    first, last = min(n["onset_seconds"] for n in notes), max(n["onset_seconds"] for n in notes)
    root_pc = ({"E1": 4, "A2": 9}[record["fingering"]] + record["shift"]) % 12
    quality = {"major": "maj", "minor": "min"}[record["quality"]]
    pitches = sorted({n["pitch"] % 12 for n in notes})
    expected = sorted({(root_pc + v) % 12 for v in (0, 4 if quality == "maj" else 3, 7)})
    if record["label"] != f"{PITCH_CLASSES[root_pc]}:{quality}" or pitches != expected:
        raise ValueError("Fingering/label/XML pitch classes differ")
    if record["all_note_interval_seconds"] != [last, 2.5]:
        raise ValueError("Original all-note interval changed")
    values = read_pcm(audio)
    nearest = int(round(first * SR))
    return {**record, "sample_rate": SR, "samples": SOURCE_SAMPLES, "duration_seconds": 2.5,
            "root_pitch_class": root_pc, "note_events": notes, "pitch_classes": pitches,
            "first_note_onset_seconds": first, "last_note_onset_seconds": last,
            "first_note_nearest_sample": nearest,
            "quantized_first_note_seconds": nearest / SR,
            "first_note_quantization_error_seconds": nearest / SR - first,
            "strum_spread_seconds": last - first,
            "pcm_sha256": hashlib.sha256(values.astype("<i2").tobytes()).hexdigest(),
            "pcm_statistics": pcm_statistics(values, first)}


def make_pairs(sources):
    """Enumerate all three metadata relations, with no model-based selection."""
    by_key = {(r["instrument"], r["fingering"], r["quality"], r["shift"]): r for r in sources}
    if len(by_key) != len(sources) or len({r["source_id"] for r in sources}) != len(sources):
        raise ValueError("Duplicate source identity or metadata tuple")
    pairs = []
    for old in sorted(sources, key=lambda r: r["source_id"]):
        opposite = "minor" if old["quality"] == "major" else "major"
        candidates = [("repeat", old), ("quality_change", by_key.get((old["instrument"], old["fingering"], opposite, old["shift"])))]
        target = (old["root_pitch_class"] + 5) % 12
        root_matches = [r for r in sources if (r["instrument"], r["fingering"], r["quality"], r["root_pitch_class"]) ==
                        (old["instrument"], old["fingering"], old["quality"], target)]
        if len(root_matches) > 1:
            raise ValueError("Ambiguous root+5 source")
        if root_matches:
            candidates.append(("root_plus5", root_matches[0]))
        for relation, new in candidates:
            if new is None:
                raise ValueError("Missing opposite-quality source")
            pairs.append({"id": f"{relation}__{old['source_id']}__{new['source_id']}",
                          "relation": relation, "old_source": old["source_id"], "new_source": new["source_id"],
                          "instrument": old["instrument"], "fingering": old["fingering"],
                          "old_shift": old["shift"], "new_shift": new["shift"],
                          "old_label": old["label"], "new_label": new["label"],
                          "root_interval_mod12": (new["root_pitch_class"] - old["root_pitch_class"]) % 12,
                          "shared_pitch_classes": sorted(set(old["pitch_classes"]) & set(new["pitch_classes"])),
                          "cross_instrument_family": old["fingering"]})
    return pairs


def component(source, target_sample, remove_sample=None):
    offset = target_sample - source["first_note_nearest_sample"]
    natural_end = offset + SOURCE_SAMPLES
    end = natural_end if remove_sample is None else remove_sample
    if offset < 0 or natural_end > SAMPLES or end - offset < FADE or end > natural_end:
        raise ValueError("Invalid component placement or removal")
    return {"source_id": source["source_id"], "source_audio_sha256": source["audio_sha256"],
            "source_pcm_sha256": source["pcm_sha256"], "source_start_sample": 0,
            "source_end_sample": SOURCE_SAMPLES, "offset_sample": offset,
            "natural_end_sample": natural_end, "fade_end_sample": end,
            "fade_start_sample": end - FADE, "annotated_first_note_target_sample": target_sample,
            "mapped_first_xml_onset_seconds": offset / SR + source["first_note_onset_seconds"],
            "mapped_last_xml_onset_seconds": offset / SR + source["last_note_onset_seconds"],
            "label": source["label"], "pitch_classes": source["pitch_classes"]}


def make_clip(pair, condition, sources, audio_dir=AUDIO_DIR):
    if condition not in CONDITIONS:
        raise ValueError("Unknown tail condition")
    old, new = sources[pair["old_source"]], sources[pair["new_source"]]
    removal = {"retain": None, "at_remove": 88200, "early_remove": 66150}[condition]
    components = {"old": component(old, 22050, removal), "new": component(new, 88200)}
    start = components["new"]["mapped_last_xml_onset_seconds"]
    end = (components["old"]["natural_end_sample"] - FADE) / SR
    half_window = 4096 / 22050
    centers = [start + half_window, end - half_window]
    if centers[0] > centers[1]:
        raise ValueError("No complete oracle projection window fits the common interval")
    identifier = pair["id"] + "__" + condition
    clip = {"id": identifier, "pair_id": pair["id"], "relation": pair["relation"], "condition": condition,
            "old_source": old["source_id"], "new_source": new["source_id"],
            "sample_rate": SR, "samples": SAMPLES, "duration_seconds": SAMPLES / SR,
            "gain": GAIN, "fade_samples": FADE, "components": components,
            "oracle_common_interval_seconds": [start, end],
            "oracle_projection_window": {"sample_rate": 22050, "samples": 8192,
                                         "admissible_center_interval_seconds": centers},
            "planned_audio": (Path(audio_dir) / f"{identifier}.wav").as_posix()}
    clip["construction_sha256"] = hashlib.sha256(encoded(clip)).hexdigest()
    return clip


def build_manifest(root=ROOT, source_protocol=SOURCE_PROTOCOL, output_audio_dir=AUDIO_DIR):
    """Return the complete fixed manifest in memory; never write or render audio."""
    protocol_path = rooted(root, source_protocol)
    rooted(root, output_audio_dir)
    original = json.loads(protocol_path.read_text())["source_records"]
    if len(original) != 88:
        raise ValueError("Expected all 88 previously exposed sources")
    sources = [read_source(row, root) for row in original]
    tuples = {(s["instrument"], s["fingering"], s["quality"], s["shift"]) for s in sources}
    instruments = {s["instrument"] for s in sources}
    expected = {(i, f, q, s) for i in instruments for f in ("E1", "A2") for q in ("major", "minor") for s in range(11)}
    if len(instruments) != 2 or tuples != expected:
        raise ValueError("Incomplete fixed instrument/fingering/quality/shift inventory")
    pairs = make_pairs(sources)
    if Counter(p["relation"] for p in pairs) != {"repeat": 88, "quality_change": 88, "root_plus5": 80}:
        raise ValueError("Fixed 256-pair inventory differs")
    by_id = {s["source_id"]: s for s in sources}
    clips = [make_clip(p, c, by_id, output_audio_dir) for p in pairs for c in CONDITIONS]
    inputs = {Path(source_protocol).as_posix(): digest(protocol_path)}
    for s in sources:
        inputs.update({s["audio"]: s["audio_sha256"], s["annotation"]: s["annotation_sha256"]})
    return {"schema": "continued_source_render_v1", "scope": "Fixed local superpositions of exposed source waveforms",
            "source_protocol": Path(source_protocol).as_posix(), "input_sha256": inputs,
            "source_records": sources, "pairs": pairs, "clips": clips,
            "counts": {"sources": 88, "pairs": 256, "clips": 768, "conditions": 3},
            "construction": {"sample_rate": SR, "samples": SAMPLES, "gain": GAIN, "fade_samples": FADE,
                             "fade": "sin(pi*k/(2*440))**2, reversed, k=0..440; unchanged source beginning",
                             "arithmetic": "PCM16 / 32768 in float64; fixed envelopes; sum old then new; gain 0.5; float32",
                             "onset_alignment": "nearest native sample via int(round(XML first onset * 44100)); annotated onset, not acoustic silence",
                             "prefix": "All original samples before the annotated first note are retained",
                             "oracle": "Common complete-window interval, not a pure-new-chord acoustic label"},
            "dependence": "Repeated sources are shared across conditions and directed pairs; root+5 relations connect shifts within two fingering families, not independent performances"}


def load_sources(manifest, root=ROOT):
    arrays = {}
    for source in manifest["source_records"]:
        path = rooted(root, source["audio"])
        if digest(path) != source["audio_sha256"]:
            raise ValueError("Source audio hash changed")
        values = read_pcm(path)
        if hashlib.sha256(values.astype("<i2").tobytes()).hexdigest() != source["pcm_sha256"]:
            raise ValueError("Source PCM hash changed")
        arrays[source["source_id"]] = values
    return arrays


def validate_clip(clip):
    payload = {k: v for k, v in clip.items() if k != "construction_sha256"}
    if hashlib.sha256(encoded(payload)).hexdigest() != clip["construction_sha256"]:
        raise ValueError("Construction hash changed")
    if (clip["sample_rate"], clip["samples"], clip["gain"], clip["fade_samples"]) != (SR, SAMPLES, GAIN, FADE):
        raise ValueError("Fixed construction settings changed")
    condition = clip["condition"]
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition")
    for role, target in (("old", 22050), ("new", 88200)):
        c = clip["components"][role]
        if c["source_id"] != clip[role + "_source"]:
            raise ValueError("Component and clip source identities differ")
        end = c["natural_end_sample"] if role == "new" or condition == "retain" else {"at_remove": 88200, "early_remove": 66150}[condition]
        if (c["source_start_sample"], c["source_end_sample"], c["annotated_first_note_target_sample"]) != (0, SOURCE_SAMPLES, target):
            raise ValueError("Source support or annotated onset changed")
        if not (0 <= c["offset_sample"] < c["natural_end_sample"] <= SAMPLES) or c["natural_end_sample"] - c["offset_sample"] != SOURCE_SAMPLES:
            raise ValueError("Invalid native placement")
        if c["fade_end_sample"] != end or c["fade_start_sample"] != end - FADE or end - FADE < c["offset_sample"]:
            raise ValueError("Tail envelope changed")
    start = clip["components"]["new"]["mapped_last_xml_onset_seconds"]
    end = (clip["components"]["old"]["natural_end_sample"] - FADE) / SR
    if (clip["oracle_common_interval_seconds"] != [start, end] or
            clip["oracle_projection_window"] != {"sample_rate": 22050, "samples": 8192,
                 "admissible_center_interval_seconds": [start + 4096 / 22050, end - 4096 / 22050]}):
        raise ValueError("Oracle interval differs from component geometry")


def render_components(clip, sources):
    """Return two ungained float64 components, with no new onset envelope."""
    validate_clip(clip)
    ramp = np.sin(np.pi * np.arange(FADE, dtype=np.float64) / (2 * (FADE - 1))) ** 2
    result = {}
    for role in ("old", "new"):
        c = clip["components"][role]
        original = sources[c["source_id"]]
        if original.dtype != np.int16 or original.shape != (SOURCE_SAMPLES,):
            raise ValueError("Expected original mono int16 array")
        if hashlib.sha256(original.astype("<i2").tobytes()).hexdigest() != c["source_pcm_sha256"]:
            raise ValueError("Component PCM differs from construction")
        n = c["fade_end_sample"] - c["offset_sample"]
        values = original[:n].astype(np.float64) / 32768.0
        values[-FADE:] *= ramp[::-1]
        out = np.zeros(SAMPLES, dtype=np.float64)
        out[c["offset_sample"]:c["fade_end_sample"]] = values
        result[role] = out
    return result


def render_clip(clip, sources):
    components = render_components(clip, sources)
    return ((components["old"] + components["new"]) * GAIN).astype(np.float32)


def verify_clip(clip, rendered, sources):
    """Rebuild from native indices and endpoint distances, independently of rendering."""
    validate_clip(clip)
    if rendered.dtype != np.float32 or rendered.shape != (SAMPLES,) or not np.isfinite(rendered).all():
        raise ValueError("Invalid rendered waveform")
    expected = np.zeros(SAMPLES, dtype=np.float64)
    for role in ("old", "new"):
        c = clip["components"][role]
        values = sources[c["source_id"]]
        if values.dtype != np.int16 or values.shape != (SOURCE_SAMPLES,) or hashlib.sha256(values.astype("<i2").tobytes()).hexdigest() != c["source_pcm_sha256"]:
            raise ValueError("Independent source validation failed")
        indices = np.arange(c["offset_sample"], c["fade_end_sample"])
        distance = c["fade_end_sample"] - 1 - indices
        envelope = np.ones(len(indices), dtype=np.float64)
        selected = distance < FADE
        envelope[selected] = np.sin(np.pi * distance[selected].astype(np.float64) / (2 * (FADE - 1))) ** 2
        expected[indices] += (values[indices - c["offset_sample"]].astype(np.float64) / 32768.0) * envelope
    expected = (expected * GAIN).astype(np.float32)
    if expected.tobytes() != rendered.tobytes():
        raise ValueError("Rendered samples differ from independent reconstruction")
    return {"id": clip["id"], "samples": SAMPLES, "independent_reconstruction_exact": True,
            "pcm_float32_sha256": hashlib.sha256(rendered.astype("<f4").tobytes()).hexdigest(),
            "peak": float(np.max(np.abs(rendered))), "samples_over_unit": int(np.count_nonzero(np.abs(rendered) > 1))}


def verify_condition_group(clips, rendered, sources):
    """Verify all conditions and the identical new component/post-removal samples."""
    by_condition = {c["condition"]: c for c in clips}
    if len(clips) != 3 or set(by_condition) != set(CONDITIONS) or len({c["pair_id"] for c in clips}) != 1:
        raise ValueError("Expected one complete three-condition pair")
    checks = [verify_clip(c, rendered[c["id"]], sources) for c in clips]
    reference = by_condition["retain"]
    unchanged_old = {k: v for k, v in reference["components"]["old"].items()
                     if k not in ("fade_start_sample", "fade_end_sample")}
    for c in clips:
        if {k: v for k, v in c["components"]["old"].items()
                if k not in ("fade_start_sample", "fade_end_sample")} != unchanged_old:
            raise ValueError("Old source or placement differs between conditions")
        if (c["components"]["new"] != reference["components"]["new"] or
                c["oracle_common_interval_seconds"] != reference["oracle_common_interval_seconds"] or
                c["oracle_projection_window"] != reference["oracle_projection_window"]):
            raise ValueError("New component or common oracle interval differs")
    new_parts = [render_components(c, sources)["new"].tobytes() for c in clips]
    if len(set(new_parts)) != 1:
        raise ValueError("New components differ")
    a, b = (rendered[by_condition[k]["id"]][88200:].tobytes() for k in ("at_remove", "early_remove"))
    if a != b:
        raise ValueError("Post-2-second removal waveforms differ")
    return {"pair_id": reference["pair_id"], "clips": checks,
            "new_component_exact": True, "removal_conditions_post2_exact": True}


def write_float_wav(path, values):
    """Write only when explicitly called by the study orchestrator."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if values.dtype != np.float32 or values.shape != (SAMPLES,) or not np.isfinite(values).all():
        raise ValueError("Expected finite fixed-length float32 samples")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, values, SR, subtype="FLOAT", format="WAV")
    decoded, rate = sf.read(path, dtype="float32")
    if rate != SR or decoded.tobytes() != values.tobytes():
        raise ValueError("Stored FLOAT WAV differs from supplied samples")
    return {"audio_sha256": digest(path), "samples": len(values), "sample_rate": rate,
            "pcm_float32_sha256": hashlib.sha256(values.astype("<f4").tobytes()).hexdigest()}
