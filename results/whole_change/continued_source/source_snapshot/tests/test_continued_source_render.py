"""Test source placement and independent reconstruction using synthetic PCM only."""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import wave
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("continued_source_render_test", ROOT / "docs/research/whole_change_2026-12-08/continued_source_render.py")
render = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(render)


def synthetic_source(instrument="fender", fingering="E1", quality="major", shift=0, onset=.203, last=.301):
    root = ({"E1": 4, "A2": 9}[fingering] + shift) % 12
    identifier = f"{instrument}_{fingering}_{quality}_{shift:02d}"
    values = ((np.arange(render.SOURCE_SAMPLES, dtype=np.int64) * 31 + 171 + shift * 17) % 60001 - 30000).astype(np.int16)
    return {"source_id": identifier, "instrument": instrument, "fingering": fingering,
            "quality": quality, "shift": shift, "root_pitch_class": root,
            "label": render.PITCH_CLASSES[root] + (":maj" if quality == "major" else ":min"),
            "pitch_classes": sorted({(root + v) % 12 for v in (0, 4 if quality == "major" else 3, 7)}),
            "first_note_onset_seconds": onset, "last_note_onset_seconds": last,
            "first_note_nearest_sample": int(round(onset * render.SR)),
            "pcm_sha256": hashlib.sha256(values.astype("<i2").tobytes()).hexdigest(),
            "audio_sha256": "synthetic_not_a_real_file", "annotation_sha256": "synthetic_not_a_real_file",
            "audio": identifier + ".wav", "annotation": identifier + ".xml"}, values


def material():
    old, x = synthetic_source()
    new, y = synthetic_source(quality="minor", onset=.198, last=.411)
    sources = {old["source_id"]: old, new["source_id"]: new}
    arrays = {old["source_id"]: x, new["source_id"]: y}
    pair = next(p for p in render.make_pairs(list(sources.values())) if p["relation"] == "quality_change" and p["old_source"] == old["source_id"])
    clips = [render.make_clip(pair, c, sources) for c in render.CONDITIONS]
    return sources, arrays, pair, clips


def full_metadata():
    return [synthetic_source(i, f, q, s)[0] for i in ("fender", "ibanez") for f in ("E1", "A2")
            for q in ("major", "minor") for s in range(11)]


def test_all_metadata_relations_without_missing_root_replacement():
    sources = full_metadata()
    pairs = render.make_pairs(sources)
    assert Counter(p["relation"] for p in pairs) == {"repeat": 88, "quality_change": 88, "root_plus5": 80}
    assert len({p["id"] for p in pairs}) == 256
    by_id = {s["source_id"]: s for s in sources}
    for p in pairs:
        old, new = by_id[p["old_source"]], by_id[p["new_source"]]
        assert old["instrument"] == new["instrument"] and old["fingering"] == new["fingering"]
        if p["relation"] == "repeat":
            assert old is new
        elif p["relation"] == "quality_change":
            assert old["shift"] == new["shift"] and old["quality"] != new["quality"]
        else:
            assert (new["root_pitch_class"] - old["root_pitch_class"]) % 12 == 5
            assert new["quality"] == old["quality"]
    assert len({p["old_source"] for p in pairs if p["relation"] == "root_plus5"}) == 80


def test_manifest_is_complete_in_memory_and_does_not_write(tmp_path, monkeypatch):
    metadata = full_metadata()
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"source_records": metadata}))
    monkeypatch.setattr(render, "read_source", lambda record, root: record)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    manifest = render.build_manifest(tmp_path, "source.json", "future_audio")
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before
    assert manifest["counts"] == {"sources": 88, "pairs": 256, "clips": 768, "conditions": 3}
    assert len({c["id"] for c in manifest["clips"]}) == 768
    assert len({c["construction_sha256"] for c in manifest["clips"]}) == 768
    assert len(manifest["input_sha256"]) == 177
    for clip in manifest["clips"]:
        render.validate_clip(clip)
        assert Path(clip["planned_audio"]).parent == Path("future_audio")
    source.write_text(json.dumps({"source_records": metadata[:-1]}))
    with pytest.raises(ValueError, match="88"):
        render.build_manifest(tmp_path, "source.json")


@pytest.mark.parametrize("condition", render.CONDITIONS)
def test_waveforms_equal_independent_reconstruction(condition):
    _, arrays, _, clips = material()
    clip = next(c for c in clips if c["condition"] == condition)
    values = render.render_clip(clip, arrays)
    checked = render.verify_clip(clip, values, arrays)
    assert checked["independent_reconstruction_exact"]
    assert values.shape == (198450,) and values.dtype == np.float32
    assert checked["samples_over_unit"] == 0
    assert np.all(values[:min(c["offset_sample"] for c in clip["components"].values())] == 0)
    assert np.all(values[clip["components"]["new"]["natural_end_sample"]:] == 0)


def test_native_prefix_endpoints_and_gain_have_scalar_meaning():
    _, arrays, _, clips = material()
    clip = clips[0]
    components = render.render_components(clip, arrays)
    for role in ("old", "new"):
        c = clip["components"][role]
        original = arrays[c["source_id"]]
        # Original first sample is deliberately nonzero, and receives no onset fade.
        assert original[0] != 0
        assert components[role][c["offset_sample"]] == original[0] / 32768
        assert components[role][c["fade_start_sample"]] == original[c["fade_start_sample"] - c["offset_sample"]] / 32768
        assert components[role][c["fade_end_sample"] - 1] == 0
        k = c["fade_end_sample"] - 1 - 220
        expected = original[k - c["offset_sample"]] / 32768 * np.sin(np.pi * 220 / 880) ** 2
        assert components[role][k] == expected
    mixed = render.render_clip(clip, arrays)
    at = clip["components"]["old"]["offset_sample"]
    assert mixed[at] == np.float32(arrays[clip["old_source"]][0] / 32768 * .5)


def test_all_conditions_keep_new_samples_and_post2_removal_identical():
    _, arrays, _, clips = material()
    rendered = {c["id"]: render.render_clip(c, arrays) for c in clips}
    result = render.verify_condition_group(clips, rendered, arrays)
    assert result["new_component_exact"] and result["removal_conditions_post2_exact"]
    early, at, retain = (next(c for c in clips if c["condition"] == name) for name in ("early_remove", "at_remove", "retain"))
    assert rendered[early["id"]][88200:].tobytes() == rendered[at["id"]][88200:].tobytes()
    assert not np.array_equal(rendered[early["id"]], rendered[at["id"]])
    assert not np.array_equal(rendered[at["id"]], rendered[retain["id"]])
    for c in clips:
        old = render.render_components(c, arrays)["old"]
        assert np.all(old[c["components"]["old"]["fade_end_sample"]:] == 0)


def test_oracle_common_window_and_annotated_onset_quantization():
    sources, _, _, clips = material()
    intervals = [c["oracle_common_interval_seconds"] for c in clips]
    assert intervals[0] == intervals[1] == intervals[2]
    for clip in clips:
        lo, hi = clip["oracle_projection_window"]["admissible_center_interval_seconds"]
        half = 4096 / 22050
        assert np.isclose(lo - half, intervals[0][0], rtol=0, atol=1e-15)
        assert np.isclose(hi + half, intervals[0][1], rtol=0, atol=1e-15)
        assert lo <= hi
        for role, target in (("old", .5), ("new", 2.0)):
            comp = clip["components"][role]
            source = sources[comp["source_id"]]
            assert comp["offset_sample"] + source["first_note_nearest_sample"] == round(target * render.SR)
            actual = comp["offset_sample"] / render.SR + source["first_note_onset_seconds"]
            assert comp["mapped_first_xml_onset_seconds"] == actual
            assert abs(actual - target) <= .5 / render.SR
            assert comp["offset_sample"] < round(target * render.SR)


def test_condition_group_rejects_different_old_source_with_same_pair_name():
    sources, arrays, pair, clips = material()
    third, values = synthetic_source(shift=1)
    sources[third["source_id"]] = third
    arrays[third["source_id"]] = values
    changed_pair = {**pair, "old_source": third["source_id"]}
    clips[-1] = render.make_clip(changed_pair, "early_remove", sources)
    rendered = {c["id"]: render.render_clip(c, arrays) for c in clips}
    with pytest.raises(ValueError, match="Old source"):
        render.verify_condition_group(clips, rendered, arrays)


def test_verification_rejects_modified_samples_or_sources():
    _, arrays, _, clips = material()
    clip = clips[0]
    values = render.render_clip(clip, arrays)
    values[12345] = np.nextafter(values[12345], np.float32(np.inf))
    with pytest.raises(ValueError, match="reconstruction"):
        render.verify_clip(clip, values, arrays)
    changed = {k: v.copy() for k, v in arrays.items()}
    changed[clip["new_source"]][100] += 1
    with pytest.raises(ValueError, match="PCM"):
        render.render_clip(clip, changed)
    modified = copy.deepcopy(clip)
    modified["components"]["old"]["offset_sample"] += 1
    with pytest.raises(ValueError, match="hash"):
        render.render_clip(modified, arrays)


def test_float_wav_io_is_exact_and_never_overwrites(tmp_path):
    _, arrays, _, clips = material()
    values = render.render_clip(clips[0], arrays)
    path = tmp_path / "synthetic.wav"
    result = render.write_float_wav(path, values)
    assert result["audio_sha256"] == render.digest(path)
    info = sf.info(path)
    assert (info.frames, info.samplerate, info.channels, info.subtype) == (198450, 44100, 1, "FLOAT")
    with pytest.raises(FileExistsError):
        render.write_float_wav(path, values)


def write_source(tmp_path):
    source, values = synthetic_source()
    audio, annotation = tmp_path / source["audio"], tmp_path / source["annotation"]
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, render.SR, len(values), "NONE", "not compressed"))
        stream.writeframes(values.astype("<i2").tobytes())
    xml = ET.Element("instrumentRecording")
    global_parameters = ET.SubElement(xml, "globalParameter")
    ET.SubElement(global_parameters, "audioFileName").text = audio.name
    events = ET.SubElement(xml, "transcription")
    for pitch, onset in zip([40, 44, 47], [.203, .251, .301]):
        event = ET.SubElement(events, "event")
        for key, value in (("pitch", pitch), ("onsetSec", onset), ("offsetSec", 2.5)):
            ET.SubElement(event, key).text = str(value)
    ET.ElementTree(xml).write(annotation)
    source.update({"audio_sha256": render.digest(audio), "annotation_sha256": render.digest(annotation),
                   "all_note_interval_seconds": [.301, 2.5]})
    return source, values


def test_source_xml_and_uniform_statistics_are_bound_to_original_bytes(tmp_path):
    source, values = write_source(tmp_path)
    result = render.read_source(source, tmp_path)
    assert result["first_note_nearest_sample"] == 8952
    assert result["first_note_quantization_error_seconds"] == 8952 / 44100 - .203
    assert result["pitch_classes"] == [4, 8, 11]
    assert result["pcm_statistics"]["before_first_xml_onset"]["nonzero_samples"] > 0
    assert result["pcm_statistics"]["before_first_xml_onset"]["samples"] == 8953
    assert result["pcm_statistics"]["whole"]["peak"] == np.max(np.abs(values.astype(float))) / 32768
    loaded = render.load_sources({"source_records": [result]}, tmp_path)
    assert np.array_equal(loaded[source["source_id"]], values)
    source["annotation_sha256"] = "incorrect"
    with pytest.raises(ValueError, match="hash"):
        render.read_source(source, tmp_path)


def test_zero_pcm_statistics_and_invalid_roots_are_explicit(tmp_path):
    stats = render.pcm_statistics(np.zeros(render.SOURCE_SAMPLES, dtype=np.int16), .2)
    assert stats["whole"]["rms"] == 0 and stats["last_nonzero_sample"] is None
    assert stats["trailing_zero_samples"] == render.SOURCE_SAMPLES
    with pytest.raises(ValueError, match="relative"):
        render.rooted(tmp_path, "../escape.wav")
    source, _ = write_source(tmp_path)
    source["label"] = "F:maj"
    with pytest.raises(ValueError, match="pitch classes"):
        render.read_source(source, tmp_path)
