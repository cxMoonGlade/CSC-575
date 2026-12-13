"""Check construction fidelity with temporary synthetic PCM16 sources."""
from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs/research/whole_change_2026-12-06"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = load_module("controlled_render")
design = load_module("controlled_design")


@pytest.fixture
def material(tmp_path):
    sources, values = [], {}
    for quality, offset in (("major", 123), ("minor", 891)):
        identifier = "fixture_" + quality
        samples = (((np.arange(110250, dtype=np.int64) * 37 + offset) % 60001) - 30000).astype(np.int16)
        path = tmp_path / (identifier + ".wav")
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 44100, len(samples), "NONE", "not compressed"))
            stream.writeframes(samples.astype("<i2").tobytes())
        sources.append({"source_id": identifier, "audio": path.name, "audio_sha256": render.digest(path),
                        "pair_id": "fixture", "cross_instrument_group": "fixture", "quality": quality,
                        "label": "A:" + ("maj" if quality == "major" else "min")})
        values[identifier] = samples
    return tmp_path, sources, values


def pair(sources, middle=22050, reattack="none"):
    clips = [design.construction(sources[0], sources[1], pattern, middle, reattack) for pattern in ("AAA", "ABA")]
    for index, clip in enumerate(clips):
        clip["processing_index"] = index
    return clips


def write_pair(root, clips, values):
    rows = []
    for clip in clips:
        samples = render.render_clip(clip, values)
        path = root / clip["planned_audio"]
        payload = render.write_float_wav(path, samples)
        rows.append({"id": clip["id"], "audio": clip["planned_audio"], "audio_sha256": render.digest(path),
                     "waveform_sha256": render.hashlib.sha256(payload).hexdigest(),
                     "construction_sha256": clip["construction_sha256"], "samples": clip["samples"]})
    return rows


@pytest.mark.parametrize("middle,reattack", [(22050, "none"), (66150, "none"), (22050, "every_0.5"), (66150, "every_0.5")])
def test_complete_sample_and_pair_verification(material, middle, reattack):
    root, sources, values = material
    clips = pair(sources, middle, reattack)
    for clip in clips:
        render.validate_clip(clip, {s["source_id"]: s for s in sources})
    rows = write_pair(root, clips, values)
    result = render.verify_written({"source_records": sources, "clips": clips}, rows, root)
    assert result["clips_checked"] == 2
    assert result["paired_outer_blocks_checked"] == 1
    assert result["structural_checks_passed"]
    assert result["audio_hashes_distinct"] and result["waveform_hashes_distinct"]
    for clip, row in zip(clips, rows):
        info = sf.info(root / row["audio"])
        assert (info.samplerate, info.channels, info.subtype, info.frames) == (44100, 1, "FLOAT", clip["samples"])


def test_scalar_fade_values_and_interior_preserve_pcm_scale(material):
    _, sources, values = material
    clip = pair(sources)[1]
    actual = render.render_clip(clip, values)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual[:22050], np.zeros(22050, dtype=np.float32))
    np.testing.assert_array_equal(actual[-22050:], np.zeros(22050, dtype=np.float32))
    for segment in clip["segments"]:
        start, end = segment["start_sample"], segment["end_sample"]
        source = values[segment["source_id"]]
        for offset in (0, 1, 220, 439, 440, 441, 1000, end - start - 441, end - start - 1):
            distance = min(offset, end - start - 1 - offset, 440)
            coefficient = math.sin(math.pi * distance / 880) ** 2
            expected = np.float32(float(source[22050 + offset]) / 32768.0 * coefficient)
            assert actual[start + offset] == expected
        np.testing.assert_array_equal(actual[start + 441:end - 441],
                                      (source[22050 + 441:22050 + end - start - 441].astype(np.float64) / 32768.0).astype(np.float32))


def test_deterministic_float_header_preserves_samples_without_clipping(tmp_path):
    values = np.array([0.0, -0.0, 1.25, -1.75, 1 / 32768], dtype=np.float32)
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    render.write_float_wav(first, values)
    render.write_float_wav(second, values)
    assert first.read_bytes() == second.read_bytes()
    decoded, rate = sf.read(first, dtype="float32")
    assert rate == 44100
    assert decoded.tobytes() == values.tobytes()
    with pytest.raises(FileExistsError):
        render.write_float_wav(first, values)


@pytest.mark.parametrize("where", ["padding", "fade", "interior"])
def test_independent_checker_rejects_modified_samples(material, where):
    root, sources, values = material
    clip = pair(sources)[1]
    samples = render.render_clip(clip, values)
    index = {"padding": 10, "fade": 22051, "interior": 23050}[where]
    samples[index] += np.float32(.001)
    path = root / "changed.wav"
    render.write_float_wav(path, samples)
    originals = render.independent_sources({"source_records": sources}, root)
    with pytest.raises(ValueError, match="Padding|Source crop or fade"):
        render.verify_clip(clip, path, originals)


def test_independent_pair_checker_rejects_outer_difference(material):
    _, sources, _ = material
    clips = pair(sources)
    checked = [{"id": c["id"], "outer_block_sha256": ["same", "same"]} for c in clips]
    checked[1]["outer_block_sha256"][1] = "changed"
    with pytest.raises(ValueError, match="outer block"):
        render.verify_paired_outer_blocks({"clips": clips}, checked)


@pytest.mark.parametrize("mutation", ["crop", "overlap", "gain", "reference", "hash"])
def test_schedule_validation_rejects_construction_drift(material, mutation):
    _, sources, _ = material
    clip = copy.deepcopy(pair(sources)[1])
    if mutation == "crop":
        clip["segments"][0]["source_start_sample"] += 1
    elif mutation == "overlap":
        clip["segments"][1]["start_sample"] -= 1
    elif mutation == "gain":
        clip["gain"] = .5
    elif mutation == "reference":
        clip["reference_intervals"][1][0] = .6
    else:
        clip["construction_sha256"] = "invalid"
    with pytest.raises(ValueError):
        render.validate_clip(clip, {s["source_id"]: s for s in sources})


def test_hash_duplicates_are_reported_without_altering_audio():
    rows = [{"id": "a", "hash": "same"}, {"id": "b", "hash": "same"}, {"id": "c", "hash": "different"}]
    assert render.duplicate_groups(rows, "hash") == [["a", "b"]]


def test_paths_cannot_leave_project_root(tmp_path):
    with pytest.raises(ValueError):
        render.rooted(tmp_path, "../outside.wav")
    with pytest.raises(ValueError):
        render.rooted(tmp_path, "/absolute.wav")


@pytest.mark.parametrize("failure", ["missing_freeze", "different_protocol"])
def test_render_cli_checks_execution_freeze_before_writing(tmp_path, monkeypatch, failure):
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")

    def check():
        if failure == "missing_freeze":
            raise FileNotFoundError("execution_freeze.json")
        return {"different": True}

    def should_not_render(*args, **kwargs):
        pytest.fail("Rendering started before the execution freeze was verified")

    monkeypatch.setitem(sys.modules, "controlled_execute", SimpleNamespace(check=check))
    monkeypatch.setattr(sys, "argv", ["controlled_render.py", "render", "--manifest", str(protocol)])
    monkeypatch.setattr(render, "render_study", should_not_render)
    with pytest.raises((FileNotFoundError, ValueError)):
        render.main()
