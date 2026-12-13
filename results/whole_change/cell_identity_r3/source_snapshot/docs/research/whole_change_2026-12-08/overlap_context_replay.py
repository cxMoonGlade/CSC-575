"""Freeze natural recordings and export original overlapping model outputs."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec import strum_external as adapter

DEFAULT = ROOT / "results/whole_change/overlap_context"
N13 = ROOT / "results/whole_change/grouped_identity"
ANCHOR = ROOT / "results/whole_change/anchor_temporal"
PROTOCOL = HERE / "overlap_context_protocol.md"
SEED, SR, FPS, SEGMENT, STEP = 20261208, 16000, 100, 160000, 80000
FILES = {"raw_outputs": "raw_outputs.npz", "frames": "frames.npz", "events": "events.npz",
         "events_csv": "events.csv", "prediction": "prediction.csv", "metadata": "metadata.json"}
EXTERNAL = {
    "original_development": "results/strumming_comparison/external/development",
    "original_confirmation_exposed": "results/strumming_comparison/external/confirmation",
    "onset_confirmation_exposed": "results/onset_mechanisms/external/confirmation",
    "confirmation": "results/complementary_evidence/external/confirmation",
    "idmt_128_exposed": "results/whole_change/anchored_idmt/external",
    "klangio_primary": "results/whole_change/third_state_confirmation/external",
    "klangio_constant_control": "results/whole_change/third_state_confirmation/external",
    "idmt_ibanez": "results/whole_change/third_state_confirmation/external",
}
EXPECTED_POPULATIONS = dict(zip(EXTERNAL, (16, 16, 24, 24, 128, 80, 2, 128)))
CONTEXT_KEYS = ("source_commit", "source_path", "source_sha256", "checkpoint_path", "checkpoint_sha256",
                "adapter_sha256", "torch_version", "device", "cpu_threads", "sample_rate", "fps",
                "segment_seconds", "chord_labels")


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def verify(hashes):
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen bytes changed: {name}")


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def exact(left, right, name):
    left, right = np.asarray(left), np.asarray(right)
    if left.dtype != right.dtype or left.shape != right.shape or not np.array_equal(left, right):
        raise ValueError(f"Exact reproduction failed: {name}")
    if left.dtype.kind in "fc" and not np.isfinite(left).all():
        raise ValueError(f"Nonfinite values: {name}")


def intervals(path):
    with Path(path).open() as stream:
        return [(float(r["start"]), float(r["end"]), r["label"]) for r in csv.DictReader(stream)]


def load_native(record):
    """Read frozen acoustic predictions only; never read targets or references."""
    paths = {k: ROOT / v for k, v in record["native"].items()}
    with np.load(ROOT / record["evidence"], allow_pickle=False) as data:
        evidence = {key: data[key] for key in ("times", "neural", "projection", "path_joint_model")}
    return {"raw": archive(paths["raw_outputs"]), "frames": archive(paths["frames"]),
            "events": archive(paths["events"]), "metadata": read_json(paths["metadata"]),
            "evidence": evidence, "joint_intervals": intervals(ROOT / record["joint_prediction"]),
            "adapter_intervals": intervals(paths["prediction"])}


def validate_native(record, native):
    raw, frames, events, evidence, metadata = (native[k] for k in ("raw", "frames", "events", "evidence", "metadata"))
    duration = record["duration"]
    if metadata["audio_sha256"] != record["audio_sha256"] or metadata["duration"] != duration:
        raise ValueError("Audio provenance differs from the original adapter")
    if (metadata["sample_rate"], metadata["fps"], metadata["segment_seconds"], metadata["onset_threshold"],
            metadata["device"], metadata["cpu_threads"]) != (SR, FPS, 10.0, .3, "cuda", 1):
        raise ValueError("Original numerical configuration differs")
    chords, strums = raw["chords_output"], raw["reg_strums_output"]
    if chords.ndim != 2 or chords.shape[1] != 24 or strums.shape != (len(chords), 3):
        raise ValueError("Malformed raw score arrays")
    for name, value in (("chords", chords), ("strums", strums)):
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Expected finite float32 {name}")
    n = len(events["times"])
    if n != record["event_count"] or events["chord_scores"].shape != (n, 24):
        raise ValueError("Native event coverage changed")
    order = sorted((i for i, t in enumerate(raw["event_times"]) if 0 <= t < duration),
                   key=lambda i: (raw["event_times"][i], i))
    for raw_key, event_key in (("event_times", "times"), ("event_actions", "actions"), ("event_labels", "labels")):
        # Match the original adapter's list construction, including empty-array dtype.
        values = [raw[raw_key][i] for i in order]
        rebuilt = np.asarray(values, dtype=float) if event_key == "times" else np.asarray(values)
        exact(rebuilt, events[event_key], f"raw-to-events:{event_key}")
    exact(np.rint(events["times"] * FPS).astype(int), events["indices"], "native indices")
    exact(chords[events["indices"]], events["chord_scores"], "native event scores")
    for key, value in zip(("times", "chord_scores", "strum_scores"),
                          adapter.crop_frame_outputs(chords, strums, duration, FPS)):
        exact(value, frames[key], f"native frames:{key}")
    exact(events["times"], evidence["times"], "evidence event grid")
    exact(events["chord_scores"], evidence["neural"], "evidence E")
    exact(np.argmax(events["chord_scores"], axis=1), evidence["path_joint_model"], "evidence native path")
    if evidence["projection"].shape != (n, 24) or not np.isfinite(evidence["projection"]).all():
        raise ValueError("Invalid saved event projection")
    if (float(raw["fps"]) != FPS or float(frames["fps"]) != FPS
            or float(frames["duration"]) != duration):
        raise ValueError("Native frame clock differs")
    labels = np.asarray(adapter.CHORD_LABELS)
    exact(labels, frames["chord_labels"], "frame class order")
    exact(labels, events["chord_labels"], "event class order")
    if n and not np.array_equal(labels[evidence["path_joint_model"]], events["labels"]):
        raise ValueError("Native labels differ from the original argmax")
    rebuilt = adapter.event_intervals(events["times"], events["labels"], duration)
    if rebuilt != native["adapter_intervals"] or rebuilt != native["joint_intervals"]:
        raise ValueError("Native and joint intervals disagree")
    with (ROOT / record["native"]["events_csv"]).open() as stream:
        rows = list(csv.DictReader(stream))
    rebuilt_rows = [(float(r["time"]), r["action"], r["label"], int(r["index"])) for r in rows]
    expected_rows = list(zip(events["times"].tolist(), events["actions"].tolist(), events["labels"].tolist(), events["indices"].tolist()))
    if rebuilt_rows != expected_rows:
        raise ValueError("Native event CSV disagrees with its array")
    return {"events": n, "raw_frames": len(chords), "frames": len(frames["times"]), "all_native_links_exact": True}


def bind_annotation_artifacts(record, expected_hashes, track):
    """Bind later annotation inputs by bytes without opening their contents."""
    bound = {}
    for key in ("target", "reference"):
        name = record[key]
        expected = expected_hashes[name]
        bound[key] = name
        bound[key + "_sha256"] = track(ROOT / name, expected)
    return bound


def build_manifest(n13=N13, anchor=ANCHOR):
    """Return an in-memory manifest and hashes without creating an experiment."""
    started, inputs = time.perf_counter(), {}
    def track(path, expected=None):
        name, actual = relative(path), digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Historical binding changed: {name}")
        if name in inputs and inputs[name] != actual:
            raise ValueError(f"Inconsistent historical inventories: {name}")
        inputs[name] = actual
        return actual
    def document(path, expected=None):
        track(path, expected)
        return read_json(path)
    complete = document(n13 / "prediction_complete.json")
    if complete["status"] != "complete":
        raise ValueError("The inherited prediction study is incomplete")
    frozen13 = document(n13 / "freeze.json", complete["freeze_sha256"])
    old = document(n13 / "manifest.json", frozen13["inputs"][relative(n13 / "manifest.json")])
    frozen11 = document(anchor / "freeze.json", frozen13["inputs"][relative(anchor / "freeze.json")])
    acoustics = document(anchor / "manifest.json", frozen11["manifest_sha256"])
    anchors = {r["id"]: r for r in acoustics["records"]}
    known = dict(frozen11["acoustic_inputs"])
    def add_known(mapping):
        for name, value in mapping.items():
            if name in known and known[name] != value:
                raise ValueError(f"Historical hash conflict: {name}")
            known[name] = value
    for population in list(EXTERNAL)[:4]:
        path = ROOT / f"results/complementary_evidence/{population}/inputs.json"
        add_known(document(path, known[relative(path)]))
    for name in ("anchored_idmt", "third_state_confirmation"):
        path = ROOT / f"results/whole_change/{name}/evaluation/inputs.json"
        add_known(document(path, known[relative(path)]))
    # This earlier descriptive inventory records old Klangio frame hashes, but
    # is not itself anchored to a completed experiment's cryptographic ledger.
    prior_frames_path = ROOT / "results/whole_change/diagnostic/provenance.json"
    prior_frames = document(prior_frames_path)["inputs"]
    records, common = [], None
    for original in old["records"]:
        if original["role"] != "real_oof":
            continue
        source = anchors[original["id"]]
        keys = ("id", "dataset", "population", "source_group", "channel", "piece_id", "tempo", "audio", "audio_sha256", "duration", "event_count", "evidence", "evidence_sha256", "projection")
        row = {k: source[k] for k in keys}
        for key in ("dataset", "population", "audio_sha256", "duration", "event_count", "evidence", "evidence_sha256"):
            if original[key] != source[key]:
                raise ValueError("n13 and original acoustic inventory disagree")
        row.update(bind_annotation_artifacts(original, frozen13["inputs"], track))
        row["zero_reference_support_inherited"] = original["full_support_seconds"] == 0
        row["native"] = {key: relative(ROOT / EXTERNAL[row["population"]] / row["id"] / name) for key, name in FILES.items()}
        row["joint_prediction"] = relative((ROOT / row["evidence"]).parent / "joint_model.csv")
        row["native_sha256"], row["native_historical_binding"] = {}, {}
        for key, path in row["native"].items():
            status = "completed_historical_inventory" if path in known else "earlier_unanchored_inventory" if path in prior_frames else "unknown_newly_frozen"
            row["native_sha256"][key] = track(ROOT / path, known.get(path, prior_frames.get(path)))
            row["native_historical_binding"][key] = status
        for key in ("audio", "evidence", "projection"):
            track(ROOT / row[key], known[row[key]])
        track(ROOT / row["joint_prediction"], frozen11["evaluation_inputs"].get(row["joint_prediction"], known.get(row["joint_prediction"])))
        native = load_native(row)
        row["native_validation"] = validate_native(row, native)
        context = {key: native["metadata"][key] for key in CONTEXT_KEYS}
        if common is not None and context != common:
            raise ValueError("Native records used different model contexts")
        common = context
        records.append(row)
    if (len(records) != 418 or Counter(r["dataset"] for r in records) != {"klangio": 162, "idmt": 256}
            or Counter(r["population"] for r in records) != EXPECTED_POPULATIONS
            or len({r["id"] for r in records}) != 418 or len({r["audio_sha256"] for r in records}) != 418
            or sum(r["zero_reference_support_inherited"] for r in records) != 26):
        raise ValueError("The complete 418-record natural scope is required")
    if digest(ROOT / "chordrec/strum_external.py") != common["adapter_sha256"]:
        raise ValueError("Original adapter was changed")
    track(Path(common["checkpoint_path"]), common["checkpoint_sha256"])
    for name, expected in common["source_sha256"].items():
        track(Path(common["source_path"]) / name, expected)
    audit = document(HERE / "overlap_context_source_audit.json")
    for name, expected in audit["source_sha256"].items():
        track(Path(name), expected)
    order = sorted(r["id"] for r in records)
    random.Random(SEED).shuffle(order)
    return {"schema": "overlap_context_manifest_v1", "records": sorted(records, key=lambda r: r["id"]),
            "processing_order": order, "shuffle_seed": SEED, "external_context": common,
            "counts": {"records": 418, "zero_reference_support_inherited": 26, "populations": EXPECTED_POPULATIONS,
                       "datasets": {"klangio": 162, "idmt": 256}},
            "historical_binding_limit": "Unknown old raw/CSV hashes are newly frozen; old frame provenance without a completed ledger is distinguished. Internal equality is not proof of historical byte identity.",
            "data_access": "No reference or target contents read; the inherited support flag is retained without selection.",
            "build_internal_seconds": time.perf_counter() - started}, inputs


def source_paths(extra_paths=()):
    return [Path(__file__), ROOT / "tests/test_overlap_context_replay.py", PROTOCOL,
            HERE / "overlap_context_diagnostic.py", ROOT / "tests/test_overlap_context_diagnostic.py",
            ROOT / "chordrec/strum_external.py", *map(Path, extra_paths)]


def prepare(study=DEFAULT, *, extra_paths=(), test_record=None):
    study = Path(study).resolve()
    if study.exists():
        raise FileExistsError("Preserve previous attempts; prepare requires a new directory")
    if test_record is None:
        raise ValueError("Provide the completed pre-execution test record path")
    paths = source_paths(extra_paths)
    if not all(p.is_file() for p in paths) or not Path(test_record).is_file():
        raise FileNotFoundError("Protocol, implementation, tests and test record must exist before freezing")
    manifest, inputs = build_manifest()
    inputs[relative(test_record)] = digest(test_record)
    sources = {relative(path): digest(path) for path in paths}
    if any(Path(name).is_absolute() for name in sources):
        raise ValueError("Source snapshots must be project-local files")
    study.mkdir(parents=True)
    save(study / "manifest.json", manifest)
    for name in sources:
        target = study / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    save(study / "freeze.json", {"schema": "overlap_context_freeze_v1", "inputs": inputs, "sources": sources,
        "manifest_sha256": digest(study / "manifest.json"), "test_record": relative(test_record),
        "numpy_version": np.__version__, "python": sys.version,
        "scientific_scope": "All natural records; original model and event grid; no reference-scored selection or context fusion.",
        "capture": {"batch_size": 1, "threshold": .3, "additional_forward_calls": 0,
                    "frontend_half_width_samples": 2304}})
    return manifest, read_json(study / "freeze.json")


def check(study=DEFAULT):
    study = Path(study).resolve()
    frozen, manifest = read_json(study / "freeze.json"), read_json(study / "manifest.json")
    if frozen["schema"] != "overlap_context_freeze_v1" or digest(study / "manifest.json") != frozen["manifest_sha256"]:
        raise ValueError("Invalid replay freeze")
    verify(frozen["sources"])
    verify(frozen["inputs"])
    for name, expected in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Source snapshot changed")
    ids = [r["id"] for r in manifest["records"]]
    if len(ids) != 418 or len(set(ids)) != 418 or sorted(manifest["processing_order"]) != sorted(ids):
        raise ValueError("Replay coverage changed")
    return manifest, frozen


def segment_geometry(actual_samples):
    if not isinstance(actual_samples, (int, np.integer)) or actual_samples <= 0:
        raise ValueError("Actual resampled length must be a positive integer")
    padded = ((int(actual_samples) + SEGMENT - 1) // SEGMENT) * SEGMENT
    n = 2 * (padded // SEGMENT) - 1
    starts = np.arange(n, dtype=np.int64) * STEP
    frames = np.arange(1001, dtype=np.int64)[None, :] + (starts // 160)[:, None]
    retained = np.zeros((n, 1001), dtype=bool)
    if n == 1:
        retained[0] = True
    else:
        retained[0, :750] = True
        retained[1:-1, 250:750] = True
        retained[-1, 250:1000] = True
    if not np.array_equal(frames[retained], np.arange(1001 if n == 1 else padded // 160)):
        raise ValueError("Retained-view mapping is not the original deframe geometry")
    return {"segment_starts_samples": starts, "global_frame_indices": frames, "retained_mask": retained,
            "actual_resampled_samples": np.asarray(actual_samples, dtype=np.int64),
            "padded_samples": np.asarray(padded, dtype=np.int64)}


@contextmanager
def capture_original(librosa_module, infer_module):
    """Capture the unmodified adapter's load and forward return values."""
    original_load, original_forward = librosa_module.load, infer_module.forward
    captured = {"load_calls": 0, "forward_calls": 0, "capture_seconds_nested": 0.0}
    def load(*args, **kwargs):
        waveform, rate = original_load(*args, **kwargs)
        tick = time.perf_counter()
        captured["load_calls"] += 1
        if captured["load_calls"] != 1 or rate != SR or np.ndim(waveform) != 1 or not len(waveform):
            raise ValueError("Unexpected original librosa load")
        captured["actual_resampled_samples"] = len(waveform)
        captured["resampled_dtype"] = str(waveform.dtype)
        captured["capture_seconds_nested"] += time.perf_counter() - tick
        return waveform, rate
    def forward(model, x, batch_size, **kwargs):
        if batch_size != 1 or np.ndim(x) != 2 or x.shape[1] != SEGMENT:
            raise ValueError("Original forward geometry or batch size changed")
        result = original_forward(model, x, batch_size=batch_size, **kwargs)
        tick = time.perf_counter()
        captured["forward_calls"] += 1
        if captured["forward_calls"] != 1 or set(result) != {"chords_output", "reg_strums_output"}:
            raise ValueError("Unexpected original forward outputs")
        captured["segment_outputs"] = result
        captured["model_batch_calls"] = len(x)
        captured["capture_seconds_nested"] += time.perf_counter() - tick
        return result
    librosa_module.load, infer_module.forward = load, forward
    try:
        yield captured
    finally:
        librosa_module.load, infer_module.forward = original_load, original_forward


def validate_capture(captured, replayed_raw):
    if captured["load_calls"] != 1 or captured["forward_calls"] != 1:
        raise ValueError("Replay did not use one original load and forward")
    geometry = segment_geometry(captured["actual_resampled_samples"])
    n = len(geometry["segment_starts_samples"])
    if captured["model_batch_calls"] != n:
        raise ValueError("Actual segment count and resampled length disagree")
    for key, classes in (("chords_output", 24), ("reg_strums_output", 3)):
        values = captured["segment_outputs"][key]
        if values.shape != (n, 1001, classes) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Malformed segment output: {key}")
        retained = values[geometry["retained_mask"]][:captured["actual_resampled_samples"]]
        exact(retained, replayed_raw[key], f"captured-to-deframed:{key}")
    return geometry


def compare_replay(record, output, captured):
    old = load_native(record)
    validate_native(record, old)
    checks = []
    for name, old_key in (("raw_outputs.npz", "raw"), ("frames.npz", "frames"), ("events.npz", "events")):
        new = archive(Path(output) / name)
        if set(new) != set(old[old_key]):
            raise ValueError(f"Archive keys changed: {name}")
        for key in new:
            exact(new[key], old[old_key][key], f"{name}:{key}")
            checks.append(f"{name}:{key}")
    for name in ("events.csv", "prediction.csv"):
        # Both files are emitted by the identical adapter, so byte equality also
        # protects the original CSV float formatting; no tolerance is introduced.
        source = record["native"]["events_csv" if name == "events.csv" else "prediction"]
        if (Path(output) / name).read_bytes() != (ROOT / source).read_bytes():
            raise ValueError(f"Original CSV bytes differ: {name}")
        checks.append(name)
    metadata = read_json(Path(output) / "metadata.json")
    for key in (*CONTEXT_KEYS, "audio_path", "audio_sha256", "original_sample_rate", "duration", "onset_threshold", "events", "excluded_padded_events", "raw_frames", "retained_frames"):
        if metadata[key] != old["metadata"][key]:
            raise ValueError(f"Native metadata changed: {key}")
    geom = validate_capture(captured, archive(Path(output) / "raw_outputs.npz"))
    return geom, {"all_original_outputs_exact": True, "exact_checks": checks,
                  "original_joint_intervals_exact": True, "event_grid_source": record["native"]["events"]}


def replay(study=DEFAULT):
    study = Path(study).resolve()
    started = time.perf_counter()
    manifest, frozen = check(study)
    validation_seconds = time.perf_counter() - started
    destination = study / "replay"
    if destination.exists() or (study / "replay_complete.json").exists():
        raise FileExistsError("A replay attempt already exists; failed attempts cannot be resumed")
    destination.mkdir()
    current, completed, context = None, [], None
    try:
        expected = manifest["external_context"]
        tick = time.perf_counter()
        model, context = adapter.load_model(expected["source_path"], expected["checkpoint_path"], expected["device"], expected["cpu_threads"])
        load_wall = time.perf_counter() - tick
        for key in CONTEXT_KEYS:
            if json.loads(json.dumps(context[key])) != expected[key]:
                raise ValueError(f"Replay model context differs: {key}")
        context["warmup_seconds"] = adapter.warmup(model, context)
        import librosa
        from klangio.modules.strumming_crnn import infer_utils
        runtime = {name: importlib.metadata.version(name) for name in ("numpy", "torch", "librosa", "soundfile", "torchlibrosa", "soxr")}
        save(destination / "context.json", {**context, "versions": runtime,
              "load_model_outer_seconds": load_wall, "pre_validation_seconds": validation_seconds})
        by_id = {row["id"]: row for row in manifest["records"]}
        for index, current in enumerate(manifest["processing_order"]):
            record = by_id[current]
            folder = destination / current
            tick = time.perf_counter()
            with capture_original(librosa, infer_utils) as captured:
                metadata = adapter.predict_audio(model, context, ROOT / record["audio"], folder / "adapter", threshold=.3)
            adapter_wall = time.perf_counter() - tick
            tick = time.perf_counter()
            geom, reproduction = compare_replay(record, folder / "adapter", captured)
            compare_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            np.savez_compressed(folder / "segment_outputs.npz", **captured["segment_outputs"], **geom)
            export_seconds = time.perf_counter() - tick
            reproduction.update(id=current, processing_index=index, segment_count=len(geom["segment_starts_samples"]),
                actual_resampled_samples=captured["actual_resampled_samples"], padded_samples=int(geom["padded_samples"]),
                resampled_dtype=captured["resampled_dtype"], forward_batch_size=1,
                model_batch_calls=captured["model_batch_calls"], additional_forward_calls=0,
                costs={"adapter_outer_seconds": adapter_wall,
                       "adapter_hash_native_io_wrapper_residual_seconds": adapter_wall - metadata["audio_to_intervals_seconds"],
                       "comparison_seconds": compare_seconds,
                       "segment_export_seconds": export_seconds, "capture_seconds_nested": captured["capture_seconds_nested"],
                       "audio_loading_resampling_seconds_nested": metadata["audio_loading_resampling_seconds"],
                       "enframe_seconds_nested": metadata["enframe_seconds"],
                       "network_including_spectrogram_seconds_nested": metadata["network_including_spectrogram_seconds"],
                       "postprocessing_seconds_nested": metadata["postprocessing_seconds"]},
                cost_scope="Adapter outer includes its hashing, load/resample, framing, network/spectrogram, postprocess and native output IO. Nested phase/capture costs are not additive. Segment export and comparison are additional; model load and warmup are separate.")
            save(folder / "reproduction.json", reproduction)
            completed.append(current)
            print(json.dumps({"completed": len(completed), "total": 418, "id": current, "exact": True}), flush=True)
        tick = time.perf_counter()
        verify(frozen["sources"])
        verify(frozen["inputs"])
        post_validation = time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts = {relative(path): digest(path) for path in sorted(destination.rglob("*")) if path.is_file()}
        output_hash_seconds = time.perf_counter() - tick
        save(study / "replay_artifacts.json", artifacts)
        save(study / "replay_complete.json", {"status": "complete", "records": completed,
            "all_original_outputs_exact": True, "reference_evaluation_performed": False,
            "freeze_sha256": digest(study / "freeze.json"), "manifest_sha256": digest(study / "manifest.json"),
            "artifacts_sha256": digest(study / "replay_artifacts.json"),
            "post_validation_seconds": post_validation, "output_hash_seconds": output_hash_seconds,
            "internal_seconds_before_marker_write": time.perf_counter() - started,
            "cost_scope": "Internal wall excludes process startup and final publication; report external GNU time separately. No new model windows or alternate event detection."})
    except Exception as error:
        save(destination / "failure.json", {"status": "failed", "current_id": current, "completed_records": completed,
             "exception": type(error).__name__, "message": str(error), "reference_evaluation_performed": False,
             "freeze_sha256": digest(study / "freeze.json"),
             "internal_seconds_before_failure_write": time.perf_counter() - started})
        raise


def completed_replay(study=DEFAULT):
    study = Path(study).resolve()
    manifest, frozen = check(study)
    marker = read_json(study / "replay_complete.json")
    if ((study / "replay/failure.json").exists() or marker["status"] != "complete"
            or marker["records"] != manifest["processing_order"] or not marker["all_original_outputs_exact"]
            or marker["freeze_sha256"] != digest(study / "freeze.json")
            or marker["manifest_sha256"] != frozen["manifest_sha256"]
            or marker["artifacts_sha256"] != digest(study / "replay_artifacts.json")):
        raise ValueError("A complete exact baseline reproduction is required")
    artifacts = read_json(study / "replay_artifacts.json")
    expected = {relative(study / "replay/context.json")}
    for row in manifest["records"]:
        folder = study / "replay" / row["id"]
        expected.update(relative(folder / "adapter" / name) for name in FILES.values())
        expected.update(relative(folder / name) for name in ("segment_outputs.npz", "reproduction.json"))
    actual = {relative(path) for path in (study / "replay").rglob("*") if path.is_file()}
    if set(artifacts) != expected or actual != expected:
        raise ValueError("Replay artifact inventory is incomplete or contains extra files")
    verify(artifacts)
    return manifest, marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "replay", "complete"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--test-record", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.study, test_record=args.test_record)
    else:
        {"check": check, "replay": replay, "complete": completed_replay}[args.stage](args.study)


if __name__ == "__main__":
    main()
