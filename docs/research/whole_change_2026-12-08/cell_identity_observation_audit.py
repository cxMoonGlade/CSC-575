"""Independently audit saved local features and targets, without fitting a head."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.evaluate import _normalize
from chordrec.model import LABELS

DEFAULT = ROOT / "results/whole_change/cell_identity"
OUTPUT = ROOT / "results/whole_change/cell_identity_observation_audit"
FILES = {"raw_outputs": "raw_outputs.npz", "frames": "frames.npz", "events": "events.npz",
         "events_csv": "events.csv", "prediction": "prediction.csv", "metadata": "metadata.json"}
CONTEXT = ("source_commit", "source_path", "source_sha256", "checkpoint_path", "checkpoint_sha256",
           "adapter_sha256", "torch_version", "device", "cpu_threads", "sample_rate", "fps",
           "segment_seconds", "chord_labels")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def exact(a, b, description):
    a, b = np.asarray(a), np.asarray(b)
    require(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), description)
    require(a.dtype.kind not in "fc" or np.isfinite(a).all(), "Nonfinite " + description)


def close(a, b, description, *, atol=1e-9):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), description + " shape/finite")
    delta = float(np.max(np.abs(a-b))) if a.size else 0.
    require(delta <= atol, description + f" maximum difference {delta} exceeds {atol}")
    return delta


def original_geometry(samples):
    """Reconstruct the documented original slices, without a producer import."""
    require(isinstance(samples, (int, np.integer)) and samples > 0, "Positive resampled samples required")
    padded = ((int(samples) - 1) // 160000 + 1) * 160000
    count = 1 + (padded - 160000) // 80000
    selected = np.zeros((count, 1001), bool)
    windows = [(0, 1001)] if count == 1 else [(0, 750)] + [(250, 750)] * (count-2) + [(250, 1000)]
    for i, (start, end) in enumerate(windows):
        selected[i, start:end] = True
    global_frames = np.stack([np.arange(1001, dtype=np.int64) + 500*i for i in range(count)])
    return {"segment_starts_samples": np.arange(count, dtype=np.int64)*80000,
            "global_frame_indices": global_frames, "retained_mask": selected,
            "actual_resampled_samples": np.asarray(samples, dtype=np.int64),
            "padded_samples": np.asarray(padded, dtype=np.int64)}


def rebuild_deframe(segments, samples):
    geometry = original_geometry(samples)
    require(segments.dtype == np.float32 and segments.shape == (*geometry["retained_mask"].shape, 768), "Feature segment shape/dtype")
    require(np.isfinite(segments).all(), "Nonfinite segment features")
    if len(segments) == 1:
        result = segments[0]
    else:
        result = np.concatenate([segments[0, :750], *[s[250:750] for s in segments[1:-1]], segments[-1, 250:1000]])
    return result[:samples], geometry


def midpoint_integral(clock, values, event_times, duration):
    """Direct local overlaps; no cumulative sums or interpolated integrals."""
    clock, x, times = np.asarray(clock, float), np.asarray(values, float), np.asarray(event_times, float)
    require(clock.ndim == times.ndim == 1 and len(clock) > 0 and x.ndim == 2 and len(x) == len(clock), "Invalid frame geometry")
    require(np.isfinite(x).all() and np.isfinite(clock).all() and np.isfinite(times).all(), "Nonfinite integration input")
    require(np.all(np.diff(clock) > 0) and 0 <= clock[0] and clock[-1] <= duration
            and np.all(np.diff(times) >= 0) and np.all((times >= 0) & (times < duration)), "Invalid frame/event clock")
    edges = np.r_[0., (clock[:-1] + clock[1:]) / 2, duration]
    require(np.all(np.diff(edges) > 0), "Nonpositive frame support")
    point_ids = np.searchsorted(edges[1:-1], times, side="right")
    points = x[point_ids]
    ends = np.r_[times[1:], duration] if len(times) else np.empty(0)
    means = points.copy()
    bounds = np.zeros_like(means)
    # A conservative floating verification envelope for the producer's global
    # cumulative integral/subtraction. This is not a method or decision cutoff.
    absolute_integral = np.sum(np.abs(x) * np.diff(edges)[:, None], axis=0)
    max_absolute = np.max(np.abs(x), axis=0)
    eps = np.finfo(np.float64).eps
    for i, (start, end) in enumerate(zip(times, ends)):
        width = end-start
        if width == 0:
            continue
        lo = int(np.searchsorted(edges, start, side="right")-1)
        hi = min(len(x), int(np.searchsorted(edges, end, side="left")))
        weights = np.maximum(0., np.minimum(edges[lo+1:hi+1], end)-np.maximum(edges[lo:hi], start))
        means[i] = np.sum(weights[:, None] * x[lo:hi], axis=0) / width
        bounds[i] = 32*eps*(len(clock)+2)*(absolute_integral + duration*max_absolute)/width
    return points, means, point_ids, np.maximum(bounds, 1e-10)


def check_integral(saved, reconstructed, numerical_bound, name):
    require(saved.shape == reconstructed.shape and np.isfinite(saved).all(), name + " shape/finite")
    error = np.abs(saved-reconstructed)
    require(np.all(error <= numerical_bound), name + " exceeds direct-integral roundoff envelope")
    return {"max_abs_difference": float(error.max()) if error.size else 0.,
            "max_numerical_bound": float(numerical_bound.max()) if numerical_bound.size else 0.,
            "max_bound_fraction": float(np.max(error/numerical_bound)) if error.size else 0.}


def target_integral(times, reference, duration):
    """Atom/overlap integration after the explicitly shared label normalizer."""
    times = np.asarray(times, float)
    require(times.ndim == 1 and np.isfinite(times).all() and np.all(np.diff(times) > 0)
            and np.all((times >= 0) & (times < duration)), "Original positive event cells required")
    supported = [r for r in _normalize(reference, duration) if r[2] in LABELS[:24]]
    ends = np.r_[times[1:], duration] if len(times) else np.empty(0)
    target = np.zeros((len(times), 24))
    for i, (start, end) in enumerate(zip(times, ends)):
        for left, right, label in supported:
            overlap = min(end, right)-max(start, left)
            if overlap > 0:
                target[i, LABELS.index(label)] += overlap
    prefix = float(times[0]) if len(times) else float(duration)
    prefix_support = sum(max(0., min(right, prefix)-left) for left, right, _ in supported)
    full = sum(right-left for left, right, _ in supported)
    require(abs(float(target.sum()) + prefix_support-full) <= 1e-9, "Reference support partition failed")
    summary = {"event_support_seconds": float(target.sum()), "prefix_seconds": prefix,
               "prefix_support_seconds": float(prefix_support), "full_support_seconds": float(full),
               "zero_support_cells": int(np.sum(target.sum(axis=1) == 0)),
               "mixed_cells": int(np.sum(np.count_nonzero(target > 0, axis=1) > 1))}
    return target, summary


def parse_timer(path):
    fields = dict(line.split("=", 1) for line in Path(path).read_text().splitlines() if "=" in line)
    require(set(fields) == {"elapsed_seconds", "user_seconds", "system_seconds", "max_rss_kib", "exit_status"}, "Unknown GNU timer schema")
    result = {key: int(value) if key in ("max_rss_kib", "exit_status") else float(value) for key, value in fields.items()}
    require(result["exit_status"] == 0 and all(np.isfinite(v) and v >= 0 for v in result.values()), "Failed or invalid core-stage timer")
    return result


def csv_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def interval_rows(path):
    return [(float(row["start"]), float(row["end"]), row["label"]) for row in csv_rows(path)]


def native_reproduction(record, folder):
    old = {key: archive(ROOT/record["native"][key]) for key in ("raw_outputs", "frames", "events")}
    for key, original in old.items():
        reproduced = archive(folder/"adapter"/FILES[key])
        require(set(original) == set(reproduced), "Adapter archive key mismatch")
        for name in original:
            exact(original[name], reproduced[name], f"Original {key}/{name}")
    for key in ("events_csv", "prediction"):
        require((ROOT/record["native"][key]).read_bytes() == (folder/"adapter"/FILES[key]).read_bytes(), "Original CSV changed")
    previous, current = read(ROOT/record["native"]["metadata"]), read(folder/"adapter/metadata.json")
    for key in (*CONTEXT, "audio_path", "audio_sha256", "original_sample_rate", "duration", "onset_threshold", "events", "excluded_padded_events", "raw_frames", "retained_frames"):
        require(previous[key] == current[key], "Original metadata changed: " + key)
    require(current["audio_sha256"] == record["audio_sha256"] and current["duration"] == record["duration"], "Audio provenance mismatch")
    raw, frames, events = (old[k] for k in ("raw_outputs", "frames", "events"))
    clock = np.arange(len(raw["chords_output"]), dtype=float)/100
    keep = clock < record["duration"]
    exact(clock[keep], frames["times"], "Original cropped times")
    exact(raw["chords_output"][keep], frames["chord_scores"], "Original cropped E")
    exact(raw["reg_strums_output"][keep], frames["strum_scores"], "Original cropped S")
    exact(np.rint(events["times"]*100).astype(int), events["indices"], "Native point indices")
    exact(raw["chords_output"][events["indices"]], events["chord_scores"], "Native point E")
    evidence = archive(ROOT/record["evidence"])
    exact(events["times"], evidence["times"], "Original evidence time")
    exact(events["chord_scores"], evidence["neural"], "Original evidence E")
    exact(np.argmax(events["chord_scores"], axis=1), evidence["path_joint_model"], "Original path")
    rows = csv_rows(ROOT/record["native"]["events_csv"])
    require([(float(r["time"]), r["action"], r["label"], int(r["index"])) for r in rows]
            == list(zip(events["times"].tolist(), events["actions"].tolist(), events["labels"].tolist(), events["indices"].tolist())), "Native event CSV disagrees with arrays")
    require(interval_rows(ROOT/record["native"]["prediction"]) == interval_rows(ROOT/record["joint_prediction"]), "Original joint output differs")
    return old, evidence, current


def audit_record(record, study, context, extraction, training, row):
    folder = study/"features"/record["id"]
    old, evidence, metadata = native_reproduction(record, folder)
    reproduction = read(folder/"reproduction.json")
    require(reproduction["id"] == record["id"] and reproduction["all_original_outputs_exact"]
            and reproduction["parameters_and_buffers_unchanged"] and reproduction["additional_forward_calls"] == 0
            and not reproduction["target_reference_contents_read"], "Per-record extraction claims inconsistent")
    require(reproduction["model_state_sha256"] == context["initial_model_state"]["sha256"] == extraction["model_state_sha256"], "Recorded state hashes differ")
    segments = np.load(folder/"segments.npy", mmap_mode="r", allow_pickle=False)
    raw = np.load(folder/"raw.npy", mmap_mode="r", allow_pickle=False)
    rebuilt, geometry = rebuild_deframe(segments, reproduction["actual_resampled_samples"])
    exact(raw, rebuilt, "Saved F deframe")
    saved_geometry = archive(folder/"geometry.npz")
    require(set(saved_geometry) == set(geometry), "Feature geometry keys differ")
    for key in geometry:
        exact(saved_geometry[key], geometry[key], "Saved geometry " + key)
    require(reproduction["segment_count"] == reproduction["hook_calls"] == reproduction["model_batch_calls"] == len(segments)
            and reproduction["forward_batch_size"] == 1 and reproduction["feature_dimension"] == 768
            and reproduction["raw_feature_frames"] == len(raw) == metadata["raw_frames"]
            and reproduction["feature_payload_bytes"] == raw.nbytes+segments.nbytes, "Recorded feature geometry/payload mismatch")
    require(reproduction["padded_samples"] == int(geometry["padded_samples"]), "Padded length metadata differs")
    frames, events = old["frames"], old["events"]
    require(reproduction["cropped_feature_frames"] == metadata["retained_frames"] == len(frames["times"]), "Crop denominator differs")
    observed = archive(study/"observations"/(record["id"]+".npz"))
    ometa = read(study/"observations"/(record["id"]+".json"))
    require(set(observed) == {"times", "indices", "point", "cell", "cell_seconds", "positive_cell_duration", "projection_point_indices"}, "Observation archive keys")
    for key in ("times", "indices"):
        exact(observed[key], events[key], "Observed native " + key)
    times, indices = observed["times"], observed["indices"]
    require(len(times) == record["event_count"] and np.all(indices < len(frames["times"])), "Invalid fixed native index")
    for view in ("point", "cell"):
        require(observed[view].dtype == np.float64 and observed[view].shape == (len(times), 780)
                and np.isfinite(observed[view]).all(), "Observed input dtype/shape differs")
    point = np.asarray(raw[indices], np.float64)
    exact(observed["point"][:, :768], point, "F point")
    _, fmean, _, fbound = midpoint_integral(frames["times"], raw[:len(frames["times"])], times, record["duration"])
    fcheck = check_integral(observed["cell"][:, :768], fmean, fbound, "F cell")
    projection = archive(ROOT/record["projection"])
    require(float(projection["duration"]) == record["duration"], "Chroma duration mismatch")
    ppoint, pmean, pids, pbound = midpoint_integral(projection["times"], projection["chroma"].T, times, record["duration"])
    exact(observed["point"][:, 768:], ppoint, "C point")
    exact(observed["projection_point_indices"], pids, "C point midpoint tie rule")
    pcheck = check_integral(observed["cell"][:, 768:], pmean, pbound, "C cell")
    templates = np.zeros((24, 12))
    for quality, third in enumerate((4, 3)):
        for root in range(12):
            templates[quality*12+root, [(root+i) % 12 for i in (0, third, 7)]] = 1/np.sqrt(3)
    # The frozen verification uses the saved mean, rather than the independent
    # mean's different summation order, to preserve its historical 1e-12 bound.
    saved_projection = (templates @ observed["cell"][:, 768:].T).T
    pdelta = close(saved_projection, evidence["projection"], "Inherited P", atol=1e-12)
    verification = ometa["original_P_verification"]
    require(verification == {"atol": 1e-12, "rtol": 0., "max_abs_delta": pdelta,
                            "exact_equal": bool(np.array_equal(saved_projection, evidence["projection"]))}, "Original P verification report differs")
    widths = np.diff(np.r_[times, record["duration"]])
    exact(observed["cell_seconds"], widths, "Event cell seconds")
    exact(observed["positive_cell_duration"], widths > 0, "Positive-duration mask")
    require(np.all(widths > 0), "Current study has no zero-duration event cells")
    require(ometa["id"] == record["id"] and ometa["events"] == len(times)
            and ometa["zero_width_cells"] == 0 and ometa["no_mean_normalization"]
            and ometa["no_new_prediction_path"] and not ometa["target_reference_contents_read"], "Observation scope metadata mismatch")
    require(ometa["duplicate_native_frame_indices"] == len(indices)-len(np.unique(indices)), "Repeated native-index count differs")
    reference = read(ROOT/record["reference"])
    require(reference["id"] == record["id"], "Reference record identity")
    target, support = target_integral(times, reference["reference"], record["duration"])
    inherited = archive(ROOT/record["target"])["target_seconds"]
    target_delta = close(target, inherited, "Independent normalized targets")
    lo, hi = row["lo"], row["hi"]
    require(hi-lo == len(times) and row["event_count"] == len(times), "Training slice length")
    exact(training["targets"][lo:hi], inherited, "Prepared target data")
    exact(training["cell_seconds"][lo:hi], widths, "Prepared cell durations")
    for view in ("point", "cell"):
        exact(training[view][lo:hi], observed[view], "Prepared " + view)
    canonical = record["dataset"]+":"+record["source_group"]
    require(np.all(training["group_ids"][lo:hi] == canonical) and row["fit_group"] == canonical, "Prepared group identity")
    for key, value in support.items():
        close(row[key], value, "Training support " + key)
    close(row["cell_seconds"], widths.sum(), "Group time contribution")
    require((support["full_support_seconds"] == 0) == record["zero_reference_support_inherited"], "Zero-support record changed")
    return {"id": record["id"], "group": canonical, "events": len(times), "segments": len(segments),
            "segment_rows": len(segments)*1001, "raw_rows": len(raw), "cropped_rows": len(frames["times"]),
            "feature_payload_bytes": int(raw.nbytes+segments.nbytes), "F_cell_verification": fcheck,
            "C_cell_verification": pcheck, "P_max_abs_difference": pdelta,
            "target_max_abs_difference": target_delta, "duplicate_native_indices": len(indices)-len(np.unique(indices)),
            "cell_width_seconds_min": float(widths.min()) if len(widths) else None,
            "cells_shorter_than_F_hop": int(np.sum(widths < 1/100)),
            "cells_shorter_than_C_hop": int(np.sum(widths < 512/22050)),
            "short_cell_definition": "Width below the existing representation's hop, retained without filtering.",
            **support}


def audit(study, output):
    started = time.perf_counter()
    study, output = Path(study).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_hash = sha(__file__)
    hashes, signatures, completed = {}, {}, []
    phase = "completion_barrier"
    def bind(path, expected=None):
        path = Path(path).resolve()
        name = str(path)
        actual = sha(path) if name not in hashes else hashes[name]
        require(expected is None or actual == expected, "Hash differs: " + name)
        hashes[name] = actual
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        require(name not in signatures or signatures[name] == signature, "File changed during audit: " + name)
        signatures[name] = signature
        return actual
    def document(path, expected=None):
        bind(path, expected)
        return read(path)
    try:
        bind(Path(__file__), source_hash)
        bind(ROOT/"tests/test_cell_identity_observation_audit.py")
        freeze = document(study/"freeze.json")
        manifest = document(study/"manifest.json", freeze["manifest_sha256"])
        require(freeze["schema"] == "cell_identity_freeze_v1" and manifest["schema"] == "cell_identity_manifest_v1", "Unknown frozen schema")
        for name in ("features/failure.json", "observation_failure.json"):
            require(not (study/name).exists(), "Earlier acoustic stage failed")
        extraction = document(study/"extraction_complete.json")
        observation = document(study/"observations_complete.json")
        targets = document(study/"target_complete.json")
        for marker in (extraction, observation, targets):
            require(marker["status"] == "complete" and marker["freeze_sha256"] == hashes[str(study/"freeze.json")], "Incomplete or rebound stage")
        require(extraction["all_original_outputs_exact"] and extraction["parameters_and_buffers_unchanged"]
                and extraction["additional_forward_calls"] == 0 and not extraction["target_reference_contents_read"], "Extraction scope changed")
        require(not observation["target_reference_contents_read"] and not observation["new_prediction_paths"]
                and observation["extraction_complete_sha256"] == hashes[str(study/"extraction_complete.json")]
                and targets["observations_complete_sha256"] == hashes[str(study/"observations_complete.json")], "Stage ordering/binding changed")
        for marker in (extraction, observation):
            require(marker["manifest_sha256"] == freeze["manifest_sha256"], "Stage manifest mismatch")
        phase = "hash_verification"
        for name, value in freeze["sources"].items():
            bind(ROOT/name, value)
            bind(study/"source_snapshot"/name, value)
        for name, value in freeze["inputs"].items():
            bind(ROOT/name, value)
        test_record = document(ROOT/freeze["test_record"])
        require(test_record["status"] == "passed" and test_record["sources_unchanged"]
                and test_record["sources"] == freeze["sources"] and test_record["failures"] == test_record["errors"] == 0, "Pre-execution tests not bound")
        feature_artifacts = document(study/"feature_artifacts.json", extraction["artifacts_sha256"])
        ledgers = {"features": feature_artifacts, "observations": observation["artifacts"], "targets": targets["artifacts"]}
        for ledger in (*ledgers.values(), targets["inputs"]):
            for name, value in ledger.items():
                bind(ROOT/name, value)
        records = manifest["records"]
        require(len(records) == 418 and len({r["id"] for r in records}) == 418
                and Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Natural record inventory")
        require(extraction["records"] == manifest["processing_order"] and sorted(extraction["records"]) == sorted(r["id"] for r in records), "Extraction record order")
        require([r["id"] for r in observation["records"]] == [r["id"] for r in records], "Observation record order")
        expected_features = {str((study/"features/context.json").relative_to(ROOT))}
        expected_observations = set()
        for record in records:
            for name in (*["adapter/"+v for v in FILES.values()], "segments.npy", "raw.npy", "geometry.npz", "reproduction.json"):
                expected_features.add(str((study/"features"/record["id"]/name).relative_to(ROOT)))
            for suffix in (".json", ".npz"):
                expected_observations.add(str((study/"observations"/(record["id"]+suffix)).relative_to(ROOT)))
        require(set(feature_artifacts) == expected_features and set(observation["artifacts"]) == expected_observations, "Exact acoustic artifact inventory")
        for directory, expected in ((study/"features", expected_features), (study/"observations", expected_observations)):
            require({str(p.relative_to(ROOT)) for p in directory.rglob("*") if p.is_file()} == expected, "Extra/missing acoustic files")
        expected_training = {str((study/"training"/(name+".npy")).relative_to(ROOT)) for name in ("targets", "cell_seconds", "group_ids", "point", "cell")}
        require(set(targets["artifacts"]) == expected_training | {str((study/"training.json").relative_to(ROOT))}, "Training ledger inventory")
        require({str(p.relative_to(ROOT)) for p in (study/"training").iterdir()} == expected_training, "Training directory inventory")
        training = {name: np.load(study/"training"/(name+".npy"), mmap_mode="r", allow_pickle=False)
                    for name in ("targets", "cell_seconds", "group_ids", "point", "cell")}
        ledger = read(study/"training.json")
        group_records = defaultdict(list)
        for record in records:
            group = record["dataset"]+":"+record["source_group"]
            require(record["fit_group"] == group, "Canonical group mismatch")
            group_records[group].append(record)
            for key in ("target", "reference"):
                require(freeze["inputs"][record[key]] == record[key+"_sha256"], "Unbound target/reference")
        require(Counter(g.split(":")[0] for g in group_records) == {"klangio": 81, "idmt": 64}, "Complete group inventory")
        for group, members in group_records.items():
            if group.startswith("klangio:"):
                require(len(members) == 2 and {r["channel"] for r in members} == {"line", "phone"}, "Paired channels separated")
            else:
                require(len(members) == 4 and {(r["channel"], r["tempo"]) for r in members}
                        == {(c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}, "Piece variants separated")
        require({r["group"]: r["members"] for r in ledger["groups"]}
                == {g: sorted(r["id"] for r in members) for g, members in group_records.items()}, "Prepared group membership")
        require({r["group"]: r["members"] for r in manifest["groups"]}
                == {g: sorted(r["id"] for r in members) for g, members in group_records.items()}, "Manifest group membership")
        context = read(study/"features/context.json")
        for key in CONTEXT:
            require(context[key] == manifest["external_context"][key], "Loaded original context mismatch")
        require(context["original_torch_loader_seed"] == 0 and context["shuffle_seed"] == manifest["shuffle_seed"] == 20261208, "Original extraction ordering/seeds")
        state = context["initial_model_state"]
        require(state["bytes"] == sum(np.dtype(dtype).itemsize*int(np.prod(shape)) for _, _, dtype, shape in state["entries"]), "State hash payload metadata")
        require(len(state["sha256"]) == 64, "Invalid recorded state SHA")
        phase = "independent_record_reconstruction"
        row_by_id = {r["id"]: r for r in ledger["records"]}
        require(len(row_by_id) == len(records), "Training record duplication")
        position = 0
        for record in sorted(records, key=lambda r: r["id"]):
            row = row_by_id[record["id"]]
            require(row["lo"] == position, "Training rows are not a complete ordered partition")
            completed.append(audit_record(record, study, context, extraction, training, row))
            position = row["hi"]
        observation_index = {r["id"]: r for r in observation["records"]}
        for audited in completed:
            observed = observation_index[audited["id"]]
            require(observed["events"] == audited["events"] and observed["zero_width_cells"] == 0
                    and observed["original_P_max_abs_delta"] == audited["P_max_abs_difference"], "Observation index summary differs")
        require(position == 38567 and all(len(x) == position for x in training.values()), "Prepared event count")
        require(sum(r["full_support_seconds"] == 0 for r in completed) == 26, "Original 26 zero-support records")
        require(targets["records"] == 418 and targets["events"] == observation["events"] == position
                and targets["groups"] == 145 and targets["fits_expected"] == 870 and observation["zero_width_cells"] == 0, "Completion denominators")
        for group in ledger["groups"]:
            mask = training["group_ids"] == group["group"]
            support = np.asarray(training["targets"][mask]).sum(axis=0)
            close(group["class_support_seconds"], support, "Group class support")
            close(group["event_support_seconds"], support.sum(), "Group target denominator")
            close(group["cell_seconds"], training["cell_seconds"][mask].sum(), "Group time denominator")
        require(len(ledger["leave_one_group_out"]) == 145, "LOGO support coverage")
        for item in ledger["leave_one_group_out"]:
            heldout = item["heldout_group"]
            require(item["training_groups"] == sorted(g for g in group_records if g != heldout), "LOGO full group exclusion")
            expected = np.sum([r["class_support_seconds"] for r in ledger["groups"] if r["group"] != heldout], axis=0)
            close(item["training_class_support_seconds"], expected, "LOGO class support")
            require(np.all(expected > 0), "LOGO training class unsupported")
        phase = "costs_and_final_bindings"
        stage_costs = {}
        for stage in ("prepare", "extract", "observe", "attach_targets"):
            timer = ROOT/"results/whole_change"/f"cell_identity_{stage}_time.txt"
            log = timer.with_name(timer.name.replace("_time.txt", ".log"))
            bind(timer); bind(log)
            stage_costs[stage] = {"timer": str(timer), "console_log": str(log), **parse_timer(timer)}
        storage = {name: {"artifacts": len(ledger), "bytes": sum((ROOT/key).stat().st_size for key in ledger)} for name, ledger in ledgers.items()}
        for path, signature in signatures.items():
            stat = Path(path).stat()
            require((stat.st_size, stat.st_mtime_ns) == signature, "Input/output changed during audit")
        require(sha(__file__) == source_hash, "Audit source changed during execution")
        save(output/"records.json", completed)
        save(output/"verified_hashes.json", hashes)
        result = {"status": "passed", "source_sha256": source_hash, "study_absolute": str(study),
                  "study_freeze_sha256": hashes[str(study/"freeze.json")], "manifest_sha256": freeze["manifest_sha256"],
                  "target_complete_sha256": hashes[str(study/"target_complete.json")],
                  "verified_hashes_sha256": sha(output/"verified_hashes.json"), "verified_hash_count": len(hashes),
                  "records_sha256": sha(output/"records.json"), "record_count": len(completed), "groups": len(group_records),
                  "events": position, "zero_full_support_records": 26, "storage": storage,
                  "costs": {"core_stages": stage_costs, "core_wall_seconds": sum(v["elapsed_seconds"] for v in stage_costs.values()),
                            "pre_execution_test_record": str(ROOT/freeze["test_record"]),
                            "nested_metadata": {"extraction": str(study/"extraction_complete.json"), "observation": str(study/"observations_complete.json"), "target": str(study/"target_complete.json")},
                            "audit_internal_seconds_before_output": time.perf_counter()-started,
                            "audit_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            "scope": "Four completed stages only; nested phases, pre-execution tests and this audit are not added to core wall. External audit GNU timer is separate."},
                  "scope": {"independent_deframe": True, "independent_direct_midpoint_integrals": True,
                            "shared_reference_normalizer": "chordrec.evaluate._normalize", "independent_target_overlap_integration": True,
                            "original_E_S_events_CSV_exact": True, "all_feature_payload_hashes": True,
                            "runtime_state_claims": "Bound checkpoint/source and saved per-record state hashes agree. No independent rehash of an in-memory model was possible without loading it.",
                            "no_network_or_feature_extraction": True, "no_fit_or_candidate_outcomes": True,
                            "numerical_integral_envelope": "max(1e-10,32*eps*(nframes+2)*(integral(abs(x))+duration*max(abs(x)))/cellwidth); validation only."}}
        save(output/"run.json", result)
        return result
    except Exception as error:
        save(output/"partial_records.json", completed)
        save(output/"verified_hashes_partial.json", hashes)
        save(output/"run.json", {"status": "failed", "source_sha256": source_hash, "study_absolute": str(study),
             "phase": phase, "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
             "completed_records": len(completed), "internal_seconds": time.perf_counter()-started,
             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "no_fit_or_candidate_outcomes": True})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = audit(args.study, args.output)
    print(json.dumps({key: result[key] for key in ("status", "record_count", "groups", "events")}))


if __name__ == "__main__":
    main()
