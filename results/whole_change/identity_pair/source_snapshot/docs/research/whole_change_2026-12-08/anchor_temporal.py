"""Freeze, observe, then annotate the fixed event-grid acoustic diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter, defaultdict
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "whole_change_2026-12-06"
PROTOCOL = HERE / "anchor_temporal_protocol.md"
DEFAULT = ROOT / "results/whole_change/anchor_temporal"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PRIOR))
from chordrec.model import LABELS

SR, FFT, HOP, EPS = 22050, 8192, 512, 1e-12
HALF = FFT / (2 * SR)
FEATURE_CONFIG = {"sample_rate": SR, "hop_length": HOP, "n_fft_long": FFT,
                  "midi_min": 36, "n_octaves": 5, "silence_db": -45.0}
VIEWS = ("full", "internal")
REPRESENTATIONS = ("raw", "projected")
POPULATIONS = {"original_development": 16, "original_confirmation_exposed": 16,
               "onset_confirmation_exposed": 24, "confirmation": 24,
               "constructed_exposed": 704, "idmt_128_exposed": 128,
               "klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 128}
CACHE_ROOTS = ("docs/datasets/klangio_gst/features", "docs/datasets/klangio_onset_mechanisms/features",
               "docs/datasets/klangio_complementarity/features", "results/whole_change/controlled/features",
               "results/whole_change/anchored_idmt/features", "results/whole_change/third_state_confirmation/features")
SYNC = "Recorded file clocks only; channel offset and drift are unknown. Equal duration and shared annotations do not establish acoustic alignment. No offset is estimated."


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


class Ledger:
    def __init__(self):
        self.hashes, self.seconds = {}, 0.0

    def track(self, path, expected=None):
        path = Path(path)
        tick = time.perf_counter()
        actual = digest(path)
        self.seconds += time.perf_counter() - tick
        name = relative(path)
        if (expected is not None and actual != expected) or (name in self.hashes and self.hashes[name] != actual):
            raise ValueError(f"Input hash changed: {name}")
        self.hashes[name] = actual
        return actual

    def document(self, path, expected=None):
        self.track(path, expected)
        return json.loads(Path(path).read_text())


def geometry(times, path, duration):
    times, path = np.asarray(times, dtype=float), np.asarray(path)
    if (times.ndim != 1 or path.shape != times.shape or not np.isfinite(duration) or duration <= 0
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.any(times < 0) or np.any(times >= duration)
            or not np.issubdtype(path.dtype, np.integer) or np.any(path < 0) or np.any(path >= 24)):
        raise ValueError("Invalid original event-grid geometry")
    ends = np.r_[times[1:], duration] if len(times) else np.empty(0)
    cuts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)] if len(path) else [0]
    runs, membership = [], np.empty(len(path), dtype=np.int64)
    for index, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        lo, hi = int(lo), int(hi)
        membership[lo:hi] = index
        runs.append({"run_index": index, "lo": lo, "hi": hi, "state": int(path[lo]),
                     "label": LABELS[path[lo]], "start": float(times[lo]), "end": float(ends[hi - 1]),
                     "start_edge": lo - 1 if lo else None, "end_edge": hi - 1 if hi < len(path) else None,
                     "internal_edges": list(range(lo, hi - 1))})
    abas = [{"run_index": i, "left_run": i - 1, "right_run": i + 1, "a": runs[i - 1]["label"],
             "b": runs[i]["label"], "start": runs[i]["start"], "end": runs[i]["end"],
             "start_edge": runs[i]["start_edge"], "end_edge": runs[i]["end_edge"],
             "internal_edges": runs[i]["internal_edges"]}
            for i in range(1, len(runs) - 1) if runs[i - 1]["state"] == runs[i + 1]["state"]]
    return {"prefix_seconds": float(times[0]) if len(times) else float(duration), "runs": runs, "abas": abas,
            "cell_run_index": membership, "ends": ends}


def frame_edges(times, duration):
    times = np.asarray(times, dtype=float)
    if not np.isfinite(duration) or duration <= 0 or times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or times[0] < 0 or times[-1] > duration:
        raise ValueError("Invalid frame centres")
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, duration]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Nonpositive frame support")
    return edges


def normalize_rows(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite extracted acoustic values")
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite acoustic norms")
    return np.divide(values, norms[:, None], out=np.zeros_like(values), where=norms[:, None] != 0), norms == 0


def pool_cells(frame_times, vectors, starts, duration, *, internal=False, dtype=np.float64, half_window=HALF):
    """Pool exact frame-cell intersections, retaining zero-frame denominator weight."""
    frame_times, starts = np.asarray(frame_times, float), np.asarray(starts, float)
    vectors = np.asarray(vectors, np.float64)
    edges = frame_edges(frame_times, duration)
    if vectors.ndim != 2 or vectors.shape[0] != len(frame_times) or not np.isfinite(vectors).all():
        raise ValueError("Invalid acoustic frame vectors")
    geometry(starts, np.zeros(len(starts), dtype=int), duration)
    means = np.zeros((len(starts), vectors.shape[1]), dtype=dtype)
    coverage, reasons = [], []
    frame_zero = np.all(vectors == 0, axis=1)
    ends = np.r_[starts[1:], duration] if len(starts) else []
    for i, (start, end) in enumerate(zip(starts, ends)):
        lo = max(0, np.searchsorted(edges, start, side="right") - 1)
        hi = min(len(frame_times), np.searchsorted(edges, end, side="left"))
        weights = np.maximum(0, np.minimum(edges[lo + 1:hi + 1], end) - np.maximum(edges[lo:hi], start))
        total = float(end - start)
        if not np.isclose(weights.sum(), total, atol=1e-10, rtol=1e-12):
            raise ValueError("Frame cells do not cover the event cell")
        inside = ((frame_times[lo:hi] - half_window >= start - EPS)
                  & (frame_times[lo:hi] + half_window <= end + EPS))
        selected = weights * inside if internal else weights
        retained = float(selected.sum())
        zero_weight = float(selected @ frame_zero[lo:hi])
        reason = "empty_internal_support" if retained == 0 else None
        if retained:
            average = selected @ vectors[lo:hi] / (retained if internal else total)
            norm = float(np.linalg.norm(average))
            if not np.isfinite(norm):
                raise ValueError("Nonfinite pooled acoustic vector")
            if norm == 0:
                reason = "zero_mean"
            else:
                means[i] = average / norm
        coverage.append({"frame_count": int(np.count_nonzero(selected)), "total_weight_seconds": total,
                         "retained_weight_seconds": retained, "retained_fraction": retained / total,
                         "zero_frame_weight_fraction": zero_weight / retained if retained else None,
                         "all_frame_zero_weight_fraction": float(weights @ frame_zero[lo:hi]) / total,
                         "nominal_crossing_weight_fraction": float(weights @ ~inside) / total})
        reasons.append(reason)
    return means, coverage, reasons


def midranks(values):
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    mask = np.isfinite(values)
    if np.any(mask):
        _, inverse, counts = np.unique(values[mask], return_inverse=True, return_counts=True)
        smaller = np.cumsum(counts) - counts
        result[mask] = (smaller[inverse] + counts[inverse] / 2) / int(mask.sum())
    return result


def distances(saved_vectors, cell_reasons):
    """Use persisted vector precision, including float32 roundoff, for cosine distance."""
    values = np.asarray(saved_vectors, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite persisted acoustic vectors")
    norms = np.linalg.norm(values, axis=1)
    out, reasons = np.full(max(0, len(values) - 1), np.nan), []
    for i in range(len(out)):
        missing = [f"{side}:{cell_reasons[j] or 'zero_mean'}" for side, j in (("left", i), ("right", i + 1))
                   if cell_reasons[j] is not None or norms[j] == 0]
        if missing:
            reasons.append(";".join(missing))
        else:
            out[i] = 1 - np.clip(np.dot(values[i], values[i + 1]) / (norms[i] * norms[i + 1]), -1, 1)
            reasons.append(None)
    return out, midranks(out), reasons


def paired_spearman(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.shape != right.shape:
        raise ValueError("Paired trajectories must use the identical complete source grid")
    mask = np.isfinite(left) & np.isfinite(right)
    result = {"total_edges": len(left), "finite_pairs": int(mask.sum()), "missing_pairs": int((~mask).sum()),
              "coverage": float(mask.mean()) if len(mask) else None, "correlation": None, "reason": None}
    if mask.sum() < 2:
        result["reason"] = "fewer_than_two_finite_pairs"
    else:
        x, y = midranks(left[mask]), midranks(right[mask])
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            result["reason"] = "zero_variance"
        else:
            result["correlation"] = float(np.corrcoef(x, y)[0, 1])
    return result


def quantiles(values):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    return {"total": len(values), "finite": len(finite), "missing": len(values) - len(finite),
            "q1": float(np.quantile(finite, .25, method="linear")) if len(finite) else None,
            "median": float(np.quantile(finite, .5, method="linear")) if len(finite) else None,
            "q3": float(np.quantile(finite, .75, method="linear")) if len(finite) else None}


def canonical_records(ledger):
    old_root = ROOT / "results/whole_change/third_state_exposed_r2"
    new_root = ROOT / "results/whole_change/third_state_confirmation"
    old = ledger.document(old_root / "manifest.json")["records"]
    new = ledger.document(new_root / "manifest.json")["records"]
    idmt = {r["id"]: r for r in ledger.document(ROOT / "results/whole_change/anchored_idmt/manifest.json")["records"]}
    renders = {r["id"]: r for r in ledger.document(ROOT / "results/whole_change/controlled/render_manifest.json")["clips"]}
    dataset_rows = {}
    for dataset in ("klangio_gst", "klangio_onset_mechanisms", "klangio_complementarity"):
        for row in ledger.document(ROOT / f"docs/datasets/{dataset}/manifest.json")["records"]:
            for channel in ("phone", "line"):
                if f"{channel}_audio" in row:
                    dataset_rows.setdefault((row["recording"], channel), []).append(row[f"{channel}_audio"])
    metadata = {}
    for population in list(POPULATIONS)[:4]:
        hashes = ledger.document(ROOT / f"results/complementary_evidence/{population}/inputs.json")
        for name, expected in hashes.items():
            if name.endswith("/metadata.json"):
                metadata[population, Path(name).parent.name] = ledger.document(ROOT / name, expected)
    records, evaluation = [], []
    for original, prior_root in [(r, old_root) for r in old] + [(r, new_root) for r in new]:
        is_old = prior_root == old_root
        pop = original["population"] if is_old else original["cohort"]
        ident = original["id"]
        row = {"id": ident, "population": pop, "source_group": original["source_group"] if is_old else original["group_id"],
               "channel": original["channel"], "piece_id": original.get("piece_id") or None,
               "tempo": original.get("tempo") or None, "duration": original["duration"] if is_old else original["duration_seconds"],
               "construction_source_pair": original["source_group"] if pop == "constructed_exposed" else None}
        if pop in list(POPULATIONS)[:4]:
            source = metadata[pop, ident]
            audio = relative(source["audio_path"])
            if audio not in dataset_rows.get((row["source_group"], row["channel"]), []):
                raise ValueError("Older Klangio dataset manifest and neural audio provenance disagree")
            row.update(dataset="klangio", audio=audio, audio_sha256=source["audio_sha256"])
        else:
            source = renders[ident] if pop == "constructed_exposed" else idmt[ident] if pop == "idmt_128_exposed" else original
            row.update(dataset="constructed" if pop == "constructed_exposed" else "idmt" if row["channel"] in ("acoustic_mic", "ibanez") else "klangio",
                       audio=source["audio"], audio_sha256=source["audio_sha256"])
        previous = prior_root / "evaluation/predictions" / ident
        row["evidence"] = original["arrays"] if is_old else relative(previous / "evidence.npz")
        evaluation.append({"id": ident, "reference": original["reference"] if is_old else relative(previous / "reference.csv"),
                           "old_isolated_actions": relative(previous / "isolated_actions.json"),
                           "old_metrics": relative(previous / "metrics.json"),
                           "old_observables": relative(previous / "observables_before_reference.json"),
                           "old_global_rows": relative(prior_root / "evaluation/per_record.json"),
                           "old_aba_diagnostics": relative(previous / "aba_diagnostics.json") if not is_old else None})
        records.append(row)
    return records, evaluation


def validate_records(records, expected=True):
    if len({r["id"] for r in records}) != len(records) or len({r["audio"] for r in records}) != len(records) or len({r["audio_sha256"] for r in records}) != len(records):
        raise ValueError("Duplicate ID, audio path or audio hash")
    if expected and Counter(r["population"] for r in records) != Counter(POPULATIONS):
        raise ValueError("The complete fixed exposed inventory is required")
    pairs = defaultdict(list)
    for row in records:
        if row["dataset"] == "klangio":
            pairs[row["source_group"]].append(row)
        row["counterpart_id"] = None
    for pair in pairs.values():
        if len(pair) != 2 or {r["channel"] for r in pair} != {"phone", "line"} or pair[0]["population"] != pair[1]["population"] or pair[0]["duration"] != pair[1]["duration"]:
            raise ValueError("Klangio pairing requires intact same-duration, same-population phone/line files")
        pair[0]["counterpart_id"], pair[1]["counterpart_id"] = pair[1]["id"], pair[0]["id"]
    if expected and len(pairs) != 81:
        raise ValueError("Expected all 81 nominal-clock Klangio pairs")
    return pairs


def read_projection(path):
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in ("times", "chroma", "rms", "duration", "tuning")}
    times, duration = values["times"], float(values["duration"])
    frame_edges(times, duration)
    if values["chroma"].shape != (12, len(times)) or values["rms"].shape != times.shape or any(not np.isfinite(v).all() for v in values.values()) or np.any(values["chroma"] < 0):
        raise ValueError("Invalid frozen projection cache")
    return values


def projection_aliases(records, ledger):
    wanted = {r["audio_sha256"] for r in records}
    candidates = defaultdict(list)
    for base in CACHE_ROOTS:
        for path in sorted((ROOT / base).glob("*/metadata.json")):
            metadata = json.loads(path.read_text())
            spec = metadata.get("specification", {})
            if spec.get("audio_sha256") not in wanted or spec.get("config") != FEATURE_CONFIG:
                continue
            ledger.track(path)
            archive = path.with_name("features.npz")
            ledger.track(archive, metadata["archive_sha256"])
            candidates[spec["audio_sha256"]].append({"archive": relative(archive), "metadata": relative(path)})
    for record in records:
        aliases = sorted(candidates[record["audio_sha256"]], key=lambda r: r["archive"])
        if not aliases:
            raise ValueError(f"No pre-existing fixed-configuration projection: {record['id']}")
        first = read_projection(ROOT / aliases[0]["archive"])
        if float(first["duration"]) != record["duration"]:
            raise ValueError("Projection and audio durations differ")
        for alias in aliases[1:]:
            other = read_projection(ROOT / alias["archive"])
            if any(not np.array_equal(first[key], other[key]) for key in first):
                raise ValueError("Duplicate projection caches disagree")
        record["projection_aliases"] = aliases
        record["projection"] = aliases[0]["archive"]


def source_paths():
    return [Path(__file__), HERE / "anchor_temporal_report.py", ROOT / "tests/test_anchor_temporal.py",
            ROOT / "tests/test_anchor_temporal_report.py", PROTOCOL,
            PRIOR / "episode_diagnostic.py", *sorted((ROOT / "chordrec").glob("*.py"))]


def prior_hashes(ledger):
    """Bind selected historical inputs to completed runs, not newly captured bytes."""
    known = {}
    def extend(mapping):
        for name, value in mapping.items():
            if name in known and known[name] != value:
                raise ValueError(f"Historical inventories disagree: {name}")
            known[name] = value
    for name in ("third_state_exposed_r2", "third_state_confirmation"):
        base = ROOT / "results/whole_change" / name
        run = ledger.document(base / "evaluation/run.json")
        frozen = ledger.document(base / "execution_freeze.json", run["execution_freeze_sha256"])
        ledger.track(base / "manifest.json", run["manifest_sha256"])
        if frozen["manifest_sha256"] != run["manifest_sha256"]:
            raise ValueError("Historical run and freeze use different manifests")
        artifacts = ledger.document(base / "evaluation/artifacts.json", run["artifact_manifest_sha256"])
        extend(frozen["inputs"])
        extend(artifacts)
    # These inventories bind old IDMT and new confirmation feature caches.
    for name in ("anchored_idmt", "third_state_confirmation"):
        path = ROOT / f"results/whole_change/{name}/evaluation/inputs.json"
        extend(ledger.document(path, known[relative(path)]))
    # The original controlled evaluator published an artifact inventory without
    # a run-level inventory digest. Retain that historical provenance boundary.
    base = ROOT / "results/whole_change/controlled/evaluation"
    artifacts = ledger.document(base / "artifacts.json")
    path = base / "inputs.json"
    extend(ledger.document(path, artifacts[relative(path)]))
    return known


def verify_projection(features, times, saved):
    from chordrec.complement_decode import projection_cells
    rebuilt = projection_cells(features, times)
    saved = np.asarray(saved, dtype=float)
    if rebuilt.shape != saved.shape or not np.isfinite(saved).all() or not np.allclose(rebuilt, saved, rtol=0, atol=1e-12):
        raise ValueError("Cached projection does not reproduce the historical event scores")
    return {"exact_equal": bool(np.array_equal(rebuilt, saved)),
            "max_abs_delta": float(np.max(np.abs(rebuilt - saved))) if saved.size else 0.0,
            "rtol": 0.0, "atol": 1e-12,
            "purpose": "Inherited R2 memory-layout verification only; no signal threshold."}


def prepare(study):
    started, ledger = time.perf_counter(), Ledger()
    if study.exists():
        raise FileExistsError("Use a new study directory; partial work is preserved")
    known = prior_hashes(ledger)
    records, evaluation = canonical_records(ledger)
    validate_records(records)
    projection_aliases(records, ledger)
    for record in records:
        ledger.track(ROOT / record["audio"], record["audio_sha256"])
        record["evidence_sha256"] = ledger.track(ROOT / record["evidence"], known[record["evidence"]])
        for alias in record["projection_aliases"]:
            alias["prior_inventory_bound"] = all(alias[key] in known for key in ("archive", "metadata"))
            alias["historical_frame_hash_status"] = "previous_inventory_verified" if alias["prior_inventory_bound"] else "unknown_not_previously_bound"
            for key in ("archive", "metadata"):
                if alias[key] in known:
                    ledger.track(ROOT / alias[key], known[alias[key]])
    evaluation_hashes = {}
    for record in evaluation:
        for key, value in record.items():
            if key != "id" and value and value not in evaluation_hashes:
                actual = digest(ROOT / value)  # opaque bytes only; no reference parsing
                if actual != known[value]:
                    raise ValueError(f"Historical evaluation artifact changed: {value}")
                evaluation_hashes[value] = actual
    references = {r["id"]: r["reference"] for r in evaluation}
    for record in records:
        if record["counterpart_id"] and evaluation_hashes[references[record["id"]]] != evaluation_hashes[references[record["counterpart_id"]]]:
            raise ValueError("Paired Klangio files no longer share the same saved reference bytes")
    sources = {relative(path): digest(path) for path in source_paths()}
    study.mkdir(parents=True)
    counts = Counter()
    for record in records:
        with np.load(ROOT / record["evidence"], allow_pickle=False) as arrays:
            times, path = arrays["times"].copy(), arrays["path_joint_model"].copy()
            if arrays["neural"].shape != (len(times), 24) or not np.isfinite(arrays["neural"]).all() or not np.array_equal(np.argmax(arrays["neural"], axis=1), path):
                raise ValueError("Original joint event path differs from neural argmax")
            record["projection_consistency"] = verify_projection(read_projection(ROOT / record["projection"]), times, arrays["projection"])
        structure = geometry(times, path, record["duration"])
        target = study / "grids" / f"{record['id']}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, times=times, path=path)
        record.update(grid=relative(target), event_count=len(times), prefix_seconds=structure["prefix_seconds"])
        ledger.track(target)
        counts.update(files=1, own_cells=len(times), own_edges=max(0, len(times) - 1), runs=len(structure["runs"]), abas=len(structure["abas"]))
        copies = 2 if record["counterpart_id"] else 1
        counts.update(grids=copies, cells=copies * len(times), edges=copies * max(0, len(times) - 1))
    expected = {"files": 1122, "own_cells": 43052, "own_edges": 41930, "runs": 9264, "abas": 2274,
                "grids": 1284, "cells": 66529, "edges": 65245}
    if dict(counts) != expected:
        raise ValueError(f"Frozen inventory geometry changed: {dict(counts)}")
    manifest = {"schema": "anchor_temporal_manifest_v1", "records": records, "evaluation_records": evaluation,
                "counts": expected, "feature_config": FEATURE_CONFIG, "synchronization": SYNC,
                "historical_frame_cache_limit": "Older Klangio frame-cache historical hashes are unknown. Current archive metadata SHA, audio/config and reconstruction of previously bound event P are verified; event P equality does not verify every historical frame. Current frame arrays are newly frozen for this diagnostic.",
                "all_material_exposed": True, "prediction_changes_permitted": False}
    save(study / "manifest.json", manifest)
    ledger.track(study / "manifest.json")
    for name, expected_hash in sources.items():
        target = study / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if digest(target) != expected_hash:
            raise ValueError("Source changed during preparation")
    save(study / "freeze.json", {"schema": "anchor_temporal_freeze_v1", "sources": sources,
         "acoustic_inputs": ledger.hashes, "evaluation_inputs": evaluation_hashes,
         "manifest_sha256": digest(study / "manifest.json"),
         "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "librosa", "soundfile", "soxr", "threadpoolctl")},
         "prepare_internal_seconds_before_final_write": time.perf_counter() - started,
         "ledger_hashing_seconds_nested": ledger.seconds,
         "python": sys.version,
         "historical_cache_boundary": "Klangio caches lack old inventory hashes: archive metadata SHA, audio/config and frozen event-P reproduction are checked. Controlled cache inputs have a historical artifact inventory without a run-level inventory digest. All evidence/reference/action files are bound to the completed R2/confirmation freeze or artifact inventories.",
         "cost_scope": "All preparation work is contained in the internal wall. Ledger hashing is a measured subset of I/O; source and evaluation digests also contribute to that wall. No raw acoustic extraction occurred; reference files were hashed as opaque inputs."})
    return dict(counts)


def check(study, *, evaluation=False):
    frozen = json.loads((study / "freeze.json").read_text())
    if frozen["schema"] != "anchor_temporal_freeze_v1":
        raise ValueError("Unknown diagnostic freeze")
    for mapping in (frozen["sources"], frozen["acoustic_inputs"], frozen["evaluation_inputs"] if evaluation else {}):
        for name, expected in mapping.items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Frozen input changed: {name}")
    for name, expected in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Frozen source snapshot changed")
    for name, version in frozen["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Package version changed: {name}")
    if digest(study / "manifest.json") != frozen["manifest_sha256"]:
        raise ValueError("Diagnostic manifest changed")
    return json.loads((study / "manifest.json").read_text()), frozen


def extract_raw(audio, expected_duration):
    import librosa
    import soundfile as sf
    costs = {}
    tick = time.perf_counter()
    samples, native = sf.read(audio, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all() or len(samples) / native != expected_duration:
        raise ValueError("Audio duration or finite-sample validation failed")
    y = samples.mean(axis=1)
    del samples
    costs["audio_read_and_channel_mean_seconds"] = time.perf_counter() - tick
    tick = time.perf_counter()
    if native != SR:
        y = librosa.resample(y, orig_sr=native, target_sr=SR, res_type="soxr_hq")
    costs["resampling_seconds"] = time.perf_counter() - tick
    tick = time.perf_counter()
    magnitude = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP, win_length=FFT,
                                   window="hann", center=True, pad_mode="constant"))
    if not np.isfinite(magnitude).all():
        raise ValueError("Nonfinite STFT extraction")
    times = np.arange(magnitude.shape[1], dtype=np.float64) * HOP / SR
    if times[-1] > expected_duration:
        beyond = times > expected_duration
        if native == SR or np.count_nonzero(beyond) != 1 or times[-1] - expected_duration > 1 / SR + EPS:
            raise ValueError("Unexpected out-of-duration STFT centre")
        times, magnitude = times[~beyond], magnitude[:, ~beyond]
    bins = np.flatnonzero((np.fft.rfftfreq(FFT, 1 / SR) >= 65) & (np.fft.rfftfreq(FFT, 1 / SR) <= 2095))
    if not np.array_equal(bins, np.arange(25, 779)):
        raise AssertionError("Fixed raw frequency band changed")
    raw, _ = normalize_rows(magnitude[bins].T)
    costs["stft_band_and_normalization_seconds"] = time.perf_counter() - tick
    return times, raw, costs


def endpoint_signals(structure, signal_data):
    output = []
    for run in structure["runs"]:
        endpoints = {}
        for key, data in signal_data.items():
            endpoints[key] = {}
            for label, index in (("start", run["start_edge"]), ("end", run["end_edge"])):
                endpoints[key][label] = ({"distance": None, "rank": None, "reason": "absent_adjacent_cell"}
                    if index is None else {"distance": data["distance"][index], "rank": data["rank"][index], "reason": data["reason"][index]})
        output.append({**run, "endpoint_signals": endpoints})
    return output


def observe(study):
    from threadpoolctl import threadpool_limits
    from scipy.fft import set_workers
    started, check_start = time.perf_counter(), time.perf_counter()
    manifest, _ = check(study)
    verification_seconds = time.perf_counter() - check_start
    destination = study / "acoustic"
    destination.mkdir(exist_ok=False)
    records = {row["id"]: row for row in manifest["records"]}
    grid_records, costs, hashes = [], [], {}
    with threadpool_limits(limits=1), set_workers(1):
        for measured in manifest["records"]:
            record_start = time.perf_counter()
            frame_times, raw, local = extract_raw(ROOT / measured["audio"], measured["duration"])
            tick = time.perf_counter()
            projected = read_projection(ROOT / measured["projection"])
            if not np.array_equal(frame_times, projected["times"]) or float(projected["duration"]) != measured["duration"]:
                raise ValueError("Raw and cached projection frame geometry differ")
            local["projection_cache_read_seconds"] = time.perf_counter() - tick
            local.update(grid_read_and_geometry_seconds=0.0, pooling_seconds=0.0, output_write_seconds=0.0, persisted_read_and_edge_seconds=0.0, output_hash_seconds=0.0)
            grid_ids = [measured["id"]] + ([measured["counterpart_id"]] if measured["counterpart_id"] else [])
            for grid_id in grid_ids:
                source = records[grid_id]
                tick = time.perf_counter()
                with np.load(ROOT / source["grid"], allow_pickle=False) as grid:
                    times, path = grid["times"].copy(), grid["path"].copy()
                structure = geometry(times, path, source["duration"])
                local["grid_read_and_geometry_seconds"] += time.perf_counter() - tick
                tick = time.perf_counter()
                arrays, coverage, reasons = {}, {}, {}
                for representation, frames in (("raw", raw), ("projected", projected["chroma"].T)):
                    for view in VIEWS:
                        key = f"{representation}_{view}"
                        arrays[key], coverage[key], reasons[key] = pool_cells(frame_times, frames, times, source["duration"],
                            internal=view == "internal", dtype=np.float32 if representation == "raw" else np.float64)
                local["pooling_seconds"] += time.perf_counter() - tick
                folder = destination / measured["id"]
                folder.mkdir(exist_ok=True)
                archive_path = folder / f"on_{grid_id}.npz"
                json_path = folder / f"on_{grid_id}.json"
                tick = time.perf_counter()
                np.savez_compressed(archive_path, **arrays)
                local["output_write_seconds"] += time.perf_counter() - tick
                del arrays
                tick = time.perf_counter()
                signals = {}
                with np.load(archive_path, allow_pickle=False) as saved:
                    for key in reasons:
                        values = saved[key]  # The persisted float32/float64 values define distances.
                        expected_dtype = np.float32 if key.startswith("raw_") else np.float64
                        if values.dtype != expected_dtype:
                            raise ValueError("Persisted vector precision changed")
                        distance, rank, missing = distances(values, reasons[key])
                        signals[key] = {"distance": distance, "rank": rank, "reason": missing}
                local["persisted_read_and_edge_seconds"] += time.perf_counter() - tick
                document = {"grid_id": grid_id, "measured_audio_id": measured["id"], "population": source["population"],
                            "source_group": source["source_group"], "own_grid": grid_id == measured["id"],
                            "duration": source["duration"], "prefix_seconds": structure["prefix_seconds"],
                            "times": times, "ends": structure["ends"], "path": path,
                            "cell_run_index": structure["cell_run_index"], "cell_reasons": reasons, "coverage": coverage,
                            "edge_times": times[1:], "edge_run_boundary": path[:-1] != path[1:], "signals": signals,
                            "runs": endpoint_signals(structure, signals), "abas": structure["abas"],
                            "synchronization": SYNC if measured["counterpart_id"] else "No cross-recording time pairing."}
                tick = time.perf_counter()
                save(json_path, document)
                local["output_write_seconds"] += time.perf_counter() - tick
                tick = time.perf_counter()
                for file in (archive_path, json_path):
                    hashes[relative(file)] = digest(file)
                local["output_hash_seconds"] += time.perf_counter() - tick
                grid_records.append({"grid_id": grid_id, "measured_audio_id": measured["id"],
                    "own_grid": grid_id == measured["id"], "cells": len(times), "edges": max(0, len(times) - 1),
                    "vectors": relative(archive_path), "metadata": relative(json_path)})
            record_wall = time.perf_counter() - record_start
            phase_total = sum(local.values())
            local.update(id=measured["id"], grids=len(grid_ids), frames=len(frame_times),
                         record_wall_seconds_nested=record_wall, measured_phase_seconds=phase_total,
                         remaining_record_overhead_seconds=record_wall - phase_total)
            costs.append(local)
            del raw, projected
            print(json.dumps({"stage": "observe", "completed_files": len(costs), "total_files": len(manifest["records"]),
                              "id": measured["id"], "record_wall_seconds": local["record_wall_seconds_nested"]}), flush=True)
    counts = {"files": len(costs), "grids": len(grid_records), "cells": sum(r["cells"] for r in grid_records),
              "edges": sum(r["edges"] for r in grid_records),
              "own_cells": sum(r["cells"] for r in grid_records if r["own_grid"]),
              "own_edges": sum(r["edges"] for r in grid_records if r["own_grid"])}
    if any(value != manifest["counts"][key] for key, value in counts.items()):
        raise AssertionError("Acoustic observation did not preserve all fixed grids")
    tick = time.perf_counter()
    check(study)
    verification_seconds += time.perf_counter() - tick
    save(destination / "costs.json", {"records": costs, "frozen_verification_seconds": verification_seconds,
         "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         "scope": "Record walls contain their nonoverlapping phases; hashing and writing are separate phases. Frozen verification includes hash I/O. No model or reference attachment. External GNU time is required for startup and final publication; do not add nested timers to their parent wall."})
    hashes[relative(destination / "costs.json")] = digest(destination / "costs.json")
    acoustic = {"schema": "anchor_temporal_acoustic_manifest_v1", "counts": counts, "grids": grid_records,
                "artifacts": hashes, "raw_bins": list(range(25, 779)), "views": list(VIEWS),
                "reference_or_old_action_contents_read": False}
    save(study / "acoustic_manifest.json", acoustic)
    save(study / "observation_complete.json", {"status": "complete", "counts": counts,
         "freeze_sha256": digest(study / "freeze.json"), "acoustic_manifest_sha256": digest(study / "acoustic_manifest.json"),
         "internal_seconds_before_marker_write": time.perf_counter() - started})
    return counts


def require_acoustic_complete(study):
    """Validate the complete immutable acoustic pass before any evaluation read."""
    marker = json.loads((study / "observation_complete.json").read_text())
    if marker.get("status") != "complete" or marker["freeze_sha256"] != digest(study / "freeze.json"):
        raise ValueError("Acoustic pass is incomplete or belongs to another freeze")
    if marker["acoustic_manifest_sha256"] != digest(study / "acoustic_manifest.json"):
        raise ValueError("Acoustic manifest changed")
    manifest = json.loads((study / "acoustic_manifest.json").read_text())
    if marker["counts"] != manifest["counts"] or manifest["reference_or_old_action_contents_read"] is not False:
        raise ValueError("Invalid acoustic completion barrier")
    actual = {relative(p) for p in (study / "acoustic").rglob("*") if p.is_file()}
    if actual != set(manifest["artifacts"]):
        raise ValueError("Acoustic artifact inventory is incomplete")
    for name, expected in manifest["artifacts"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Acoustic observation changed before annotation")
    frozen_manifest = json.loads((study / "manifest.json").read_text())
    if any(value != frozen_manifest["counts"][key] for key, value in manifest["counts"].items()):
        raise ValueError("Acoustic counts differ from the frozen inventory")
    return manifest


def annotate(study):
    from anchor_temporal_report import annotate as report
    return report(study)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "observe", "annotate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.stage == "check":
        manifest, _ = check(study)
        result = {"status": "passed", "counts": manifest["counts"]}
    else:
        result = globals()[args.stage](study)
    print(json.dumps(clean(result), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
