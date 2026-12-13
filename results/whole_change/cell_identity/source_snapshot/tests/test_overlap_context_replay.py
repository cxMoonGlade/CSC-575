"""Synthetic checks for original-grid capture, equality and completion barriers."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace, ModuleType

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/overlap_context_replay.py"
SPEC = importlib.util.spec_from_file_location("overlap_context_replay_test_module", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def context():
    return {"source_commit": "synthetic", "source_path": "synthetic", "source_sha256": {},
            "checkpoint_path": "synthetic", "checkpoint_sha256": "synthetic", "adapter_sha256": "synthetic",
            "torch_version": "synthetic", "device": "cuda", "cpu_threads": 1,
            "sample_rate": 16000, "fps": 100., "segment_seconds": 10., "chord_labels": list(m.adapter.CHORD_LABELS)}


def native_fixture(tmp_path, monkeypatch, ident="synthetic", empty=False):
    monkeypatch.setattr(m, "ROOT", tmp_path)
    folder = tmp_path / "original" / ident
    folder.mkdir(parents=True)
    duration = 1.997
    # This valid event rounds to raw frame 200, beyond the cropped 0..199 frames.
    raw_times = np.asarray([] if empty else [1.996], dtype=np.float32)
    raw_actions = np.asarray([] if empty else ["D"])
    raw_labels = np.asarray([] if empty else ["C:maj"])
    times = np.asarray(raw_times, dtype=float)
    indices = np.rint(times * 100).astype(int)
    chords = np.zeros((1001, 24), np.float32)
    chords[:, 0] = .75
    strums = np.zeros((1001, 3), np.float32)
    raw = {"chords_output": chords, "reg_strums_output": strums, "event_times": raw_times,
           "event_actions": raw_actions, "event_labels": raw_labels, "fps": np.asarray(100.)}
    frame_times, frame_chords, frame_strums = m.adapter.crop_frame_outputs(chords, strums, duration, 100.)
    frames = dict(times=frame_times, chord_scores=frame_chords, strum_scores=frame_strums,
                  chord_labels=np.asarray(m.adapter.CHORD_LABELS), fps=100., duration=duration)
    events = dict(times=times, actions=raw_actions, labels=raw_labels, indices=indices,
                  chord_scores=chords[indices], chord_labels=np.asarray(m.adapter.CHORD_LABELS))
    for filename, values in (("raw_outputs.npz", raw), ("frames.npz", frames), ("events.npz", events)):
        np.savez_compressed(folder / filename, **values)
    import csv
    with (folder / "events.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "action", "label", "index"))
        writer.writerows(zip(times, raw_actions, raw_labels, indices))
    with (folder / "prediction.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("start", "end", "label"))
        writer.writerows(m.adapter.event_intervals(times, raw_labels, duration))
    metadata = dict(context(), audio_sha256=ident, audio_path=str(tmp_path / (ident + ".wav")),
                    duration=duration, onset_threshold=.3, original_sample_rate=44100,
                    events=len(times), excluded_padded_events=0, raw_frames=1001, retained_frames=len(frame_times),
                    audio_loading_resampling_seconds=.01, enframe_seconds=.001,
                    network_including_spectrogram_seconds=.02, postprocessing_seconds=.001,
                    audio_to_intervals_seconds=.032)
    (folder / "metadata.json").write_text(json.dumps(metadata))
    np.savez_compressed(folder / "evidence.npz", times=times, neural=chords[indices],
                        projection=np.zeros((len(times), 24)), path_joint_model=np.zeros(len(times), np.int64))
    row = {"id": ident, "duration": duration, "audio_sha256": ident, "event_count": len(times),
           "audio": ident + ".wav", "evidence": m.relative(folder / "evidence.npz"),
           "joint_prediction": m.relative(folder / "prediction.csv"),
           "native": {k: m.relative(folder / v) for k, v in m.FILES.items()}}
    captured = {"load_calls": 1, "forward_calls": 1, "actual_resampled_samples": 31952,
                "model_batch_calls": 1, "resampled_dtype": "float32", "capture_seconds_nested": 0.,
                "segment_outputs": {"chords_output": chords[None], "reg_strums_output": strums[None]}}
    return row, captured


@pytest.mark.parametrize("length,n,padded", [(1, 1, 160000), (160000, 1, 160000),
                                             (160001, 3, 320000), (320000, 3, 320000),
                                             (320001, 5, 480000)])
def test_segment_counts_and_retained_frame_mapping(length, n, padded):
    geom = m.segment_geometry(length)
    assert geom["padded_samples"] == padded
    assert geom["segment_starts_samples"].tolist() == list(range(0, padded - 160000 + 1, 80000))
    assert geom["retained_mask"].shape == (n, 1001)
    assert np.array_equal(geom["global_frame_indices"][geom["retained_mask"]],
                          np.arange(1001 if n == 1 else padded // 160))
    assert geom["retained_mask"][0, 1000] == (n == 1)


def test_overlap_endpoint_three_views_and_padding_not_audio_tail():
    geom = m.segment_geometry(12 * 16000)
    g = geom["global_frame_indices"]
    assert np.count_nonzero(g == 1000) == 3  # (0,1000), (1,500), (2,0)
    assert np.count_nonzero((g == 1000) & geom["retained_mask"]) == 1
    # Real 12 s endpoint still has two views; the single-view tail starts at 15 s.
    assert np.count_nonzero(g == 1199) == 2
    assert np.count_nonzero(g == 1501) == 1
    assert g[1, 500] == g[2, 0]


@pytest.mark.parametrize("length", [0, -1, 1.5])
def test_invalid_geometry(length):
    with pytest.raises(ValueError):
        m.segment_geometry(length)


@pytest.mark.parametrize("empty", [False, True])
def test_native_event_at_cropped_frame_edge_and_empty_prefix(tmp_path, monkeypatch, empty):
    row, captured = native_fixture(tmp_path, monkeypatch, empty=empty)
    native = m.load_native(row)
    assert m.validate_native(row, native)["all_native_links_exact"]
    geom = m.validate_capture(captured, native["raw"])
    assert len(geom["segment_starts_samples"]) == 1
    if empty:
        assert native["joint_intervals"] == [(0., row["duration"], "N")]
    else:
        assert native["events"]["indices"][0] == len(native["frames"]["times"])
    out = tmp_path / "replayed"
    shutil.copytree(tmp_path / "original" / row["id"], out)
    assert m.compare_replay(row, out, captured)[1]["all_original_outputs_exact"]


def test_exact_scores_and_csv_reject_one_bit_changes(tmp_path, monkeypatch):
    row, captured = native_fixture(tmp_path, monkeypatch)
    out = tmp_path / "replayed"
    shutil.copytree(tmp_path / "original" / row["id"], out)
    data = m.archive(out / "raw_outputs.npz")
    data["chords_output"][0, 0] = np.nextafter(data["chords_output"][0, 0], np.float32(1))
    np.savez_compressed(out / "raw_outputs.npz", **data)
    with pytest.raises(ValueError, match="Exact reproduction"):
        m.compare_replay(row, out, captured)
    shutil.copy2(tmp_path / row["native"]["raw_outputs"], out / "raw_outputs.npz")
    with (out / "prediction.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="CSV bytes"):
        m.compare_replay(row, out, captured)


def test_capture_returns_identical_objects_and_restores_after_failure():
    waveform = np.ones(160000, np.float32)
    outputs = {"chords_output": np.zeros((1, 1001, 24), np.float32),
               "reg_strums_output": np.zeros((1, 1001, 3), np.float32)}
    calls = []
    def load(*args, **kwargs):
        calls.append("load")
        return waveform, 16000
    def forward(model, x, batch_size):
        calls.append(("forward", batch_size))
        return outputs
    lib, infer = SimpleNamespace(load=load), SimpleNamespace(forward=forward)
    with pytest.raises(RuntimeError):
        with m.capture_original(lib, infer) as result:
            assert lib.load("fake", sr=16000, mono=True)[0] is waveform
            assert infer.forward(None, waveform[None], batch_size=1) is outputs
            assert result["segment_outputs"] is outputs
            raise RuntimeError("synthetic failure")
    assert lib.load is load and infer.forward is forward
    assert calls == ["load", ("forward", 1)]


def test_capture_rejects_second_load_and_nonoriginal_batch():
    load = lambda *args, **kwargs: (np.zeros(160000, np.float32), 16000)
    forward = lambda *args, **kwargs: {}
    lib, infer = SimpleNamespace(load=load), SimpleNamespace(forward=forward)
    with m.capture_original(lib, infer):
        lib.load("one")
        with pytest.raises(ValueError, match="load"):
            lib.load("two")
        with pytest.raises(ValueError, match="batch"):
            infer.forward(None, np.zeros((1, 160000)), batch_size=2)
    assert lib.load is load and infer.forward is forward


def test_complete_barrier_requires_all_exact_outputs_and_no_extra_files(tmp_path, monkeypatch):
    study = tmp_path / "study"
    study.mkdir()
    (study / "freeze.json").write_text("{}")
    (study / "manifest.json").write_text("{}")
    manifest = {"processing_order": ["one", "two"], "records": [{"id": "one"}, {"id": "two"}]}
    frozen = {"manifest_sha256": m.digest(study / "manifest.json")}
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "check", lambda _: (manifest, frozen))
    with pytest.raises(FileNotFoundError):
        m.completed_replay(study)
    for row in manifest["records"]:
        folder = study / "replay" / row["id"]
        for name in list(m.FILES.values()):
            path = folder / "adapter" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic")
        for name in ("segment_outputs.npz", "reproduction.json"):
            (folder / name).write_text("synthetic")
    (study / "replay/context.json").write_text("{}")
    artifacts = {m.relative(p): m.digest(p) for p in (study / "replay").rglob("*") if p.is_file()}
    m.save(study / "replay_artifacts.json", artifacts)
    marker = {"status": "complete", "records": ["one", "two"], "all_original_outputs_exact": True,
              "freeze_sha256": m.digest(study / "freeze.json"), "manifest_sha256": frozen["manifest_sha256"],
              "artifacts_sha256": m.digest(study / "replay_artifacts.json")}
    m.save(study / "replay_complete.json", marker)
    assert m.completed_replay(study)[1]["status"] == "complete"
    (study / "replay/unbound.txt").write_text("extra")
    with pytest.raises(ValueError, match="inventory"):
        m.completed_replay(study)
    (study / "replay/unbound.txt").unlink()
    (study / "replay/failure.json").write_text("{}")
    with pytest.raises(ValueError, match="complete exact"):
        m.completed_replay(study)


def test_replay_failure_preserved_without_completion_or_second_record(tmp_path, monkeypatch):
    row, captured = native_fixture(tmp_path, monkeypatch)
    study = tmp_path / "study"
    study.mkdir()
    (study / "freeze.json").write_text("{}")
    manifest = {"records": [row], "processing_order": [row["id"]], "external_context": context()}
    monkeypatch.setattr(m, "check", lambda _: (manifest, {"sources": {}, "inputs": {}}))
    monkeypatch.setattr(m.adapter, "load_model", lambda *args: (None, context()))
    monkeypatch.setattr(m.adapter, "warmup", lambda *args: .0)
    lib = ModuleType("librosa")
    lib.load = lambda *args, **kwargs: (np.zeros(31952, np.float32), 16000)
    infer = ModuleType("klangio.modules.strumming_crnn.infer_utils")
    infer.forward = lambda *args, **kwargs: captured["segment_outputs"]
    for name in ("klangio", "klangio.modules", "klangio.modules.strumming_crnn"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "librosa", lib)
    monkeypatch.setitem(sys.modules, "klangio.modules.strumming_crnn.infer_utils", infer)
    monkeypatch.setattr(m.importlib.metadata, "version", lambda _: "synthetic")
    old_load, old_forward = lib.load, infer.forward
    def bad_predict(*args, **kwargs):
        lib.load("synthetic")
        raise RuntimeError("deliberate adapter failure")
    monkeypatch.setattr(m.adapter, "predict_audio", bad_predict)
    with pytest.raises(RuntimeError, match="deliberate"):
        m.replay(study)
    assert lib.load is old_load and infer.forward is old_forward
    assert not (study / "replay_complete.json").exists()
    failed = json.loads((study / "replay/failure.json").read_text())
    assert failed["completed_records"] == [] and not failed["reference_evaluation_performed"]
    with pytest.raises(FileExistsError):
        m.replay(study)


def test_later_targets_and_references_are_bound_without_semantic_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ROOT", tmp_path)
    # Intentionally invalid NPZ/JSON: this stage may only hash these bytes.
    record = {"target": "targets.npz", "reference": "reference.json"}
    for key, name in record.items():
        (tmp_path / name).write_bytes(b"opaque inherited " + key.encode())
    expected = {name: m.digest(tmp_path / name) for name in record.values()}
    calls = []
    def track(path, prior):
        actual = m.digest(path)
        calls.append((Path(path).name, prior))
        if actual != prior:
            raise ValueError("Historical binding changed")
        return actual
    def forbidden(*args, **kwargs):
        raise AssertionError("No semantic annotation read is allowed")
    monkeypatch.setattr(m, "read_json", forbidden)
    monkeypatch.setattr(m, "archive", forbidden)
    bound = m.bind_annotation_artifacts(record, expected, track)
    assert calls == [(record[key], expected[record[key]]) for key in ("target", "reference")]
    assert bound == {**record, "target_sha256": expected[record["target"]],
                     "reference_sha256": expected[record["reference"]]}
    (tmp_path / record["reference"]).write_bytes(b"altered")
    with pytest.raises(ValueError, match="Historical binding"):
        m.bind_annotation_artifacts(record, expected, track)
    with pytest.raises(KeyError):
        m.bind_annotation_artifacts(record, {}, track)
