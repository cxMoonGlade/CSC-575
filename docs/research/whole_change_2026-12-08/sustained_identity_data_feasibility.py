"""Audit cached clocks, target support and folds without features or fitting."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
N13 = ROOT / "results/whole_change/grouped_identity"
N16 = ROOT / "results/whole_change/overlap_context"
N11 = ROOT / "results/whole_change/anchor_temporal"
DEFAULT = ROOT / "results/whole_change/sustained_identity_data_feasibility"
LABELS = [f"{root}:{quality}" for quality in ("maj", "min") for root in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")]
SCHEMES = ("inherited_event_cells", "proposed_dense_frame_cells", "proposed_native_selected_frame_cells")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def cells(edges, reference):
    result = np.zeros((len(edges) - 1, 24), np.float64)
    for start, end, label in reference:
        result[:, LABELS.index(label)] += np.maximum(0., np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
    return result


def support(target):
    return {"class_support_seconds": target.sum(axis=0).tolist(), "support_seconds": float(target.sum()),
            "rows": len(target), "zero_support_rows": int(np.count_nonzero(target.sum(axis=1) == 0)),
            "mixed_rows": int(np.count_nonzero(np.count_nonzero(target > 0, axis=1) > 1)),
            "positive_rows_per_class": np.count_nonzero(target > 0, axis=0).tolist()}


def header(archive, key):
    with zipfile.ZipFile(archive) as stream, stream.open(key + ".npy") as item:
        version = np.lib.format.read_magic(item)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, order, dtype = reader(item)
    return {"shape": list(shape), "fortran_order": bool(order), "dtype": str(dtype)}


def aggregate(records, scheme):
    totals = np.sum([r["target_schemes"][scheme]["class_support_seconds"] for r in records], axis=0) if records else np.zeros(24)
    groups = {}
    for record in records:
        groups.setdefault(record["fit_group"], np.zeros(24))
        groups[record["fit_group"]] += record["target_schemes"][scheme]["class_support_seconds"]
    return {"records": len(records), "groups": len(groups), "support_seconds": float(totals.sum()),
            "class_support_seconds": totals.tolist(), "zero_support_classes": [LABELS[k] for k in np.flatnonzero(totals == 0)],
            "positive_groups_per_class": [int(sum(v[k] > 0 for v in groups.values())) for k in range(24)],
            "zero_support_records": [r["id"] for r in records if r["target_schemes"][scheme]["support_seconds"] == 0],
            "zero_support_groups": sorted(g for g, v in groups.items() if v.sum() == 0),
            "rows": sum(r["target_schemes"][scheme]["rows"] for r in records),
            "zero_support_rows": sum(r["target_schemes"][scheme]["zero_support_rows"] for r in records),
            "mixed_rows": sum(r["target_schemes"][scheme]["mixed_rows"] for r in records)}


def run(output):
    started = time.perf_counter()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve previous feasibility outputs")
    inputs, hash_seconds = {}, 0.
    def track(path, expected=None):
        nonlocal hash_seconds
        tick = time.perf_counter()
        name = relative(path)
        actual = digest(path)
        hash_seconds += time.perf_counter() - tick
        if expected is not None and actual != expected:
            raise ValueError("Changed prior input: " + name)
        inputs[name] = actual
        return actual
    def document(path, expected=None):
        track(path, expected)
        return json.loads(Path(path).read_text())
    freeze16 = document(N16 / "freeze.json")
    manifest16 = document(N16 / "manifest.json", freeze16["manifest_sha256"])
    freeze13 = document(N13 / "freeze.json", freeze16["inputs"][relative(N13 / "freeze.json")])
    manifest13 = document(N13 / "manifest.json", freeze16["inputs"][relative(N13 / "manifest.json")])
    freeze11 = document(N11 / "freeze.json", freeze13["inputs"][relative(N11 / "freeze.json")])
    manifest11 = document(N11 / "manifest.json", freeze11["manifest_sha256"])
    replay_complete = document(N16 / "replay_complete.json")
    artifacts = document(N16 / "replay_artifacts.json", replay_complete["artifacts_sha256"])
    if not replay_complete["all_original_outputs_exact"] or replay_complete["freeze_sha256"] != inputs[relative(N16 / "freeze.json")]:
        raise ValueError("Unverified original replay geometry")
    original = {r["id"]: r for r in manifest13["records"] if r["role"] == "real_oof"}
    if set(original) != {r["id"] for r in manifest16["records"]} or len(original) != 418:
        raise ValueError("Need exactly all original natural files")
    for dataset in ("klangio", "idmt"):
        ordered = sorted((g for g in manifest13["groups"] if g["dataset"] == dataset),
                         key=lambda g: (hashlib.sha256(("20261208|" + g["group"]).encode()).hexdigest(), g["group"]))
        for j, g in enumerate(ordered):
            if g["fold"] != j % 5 or any(original[i]["fold"] != g["fold"] for i in g["members"]):
                raise ValueError("Original fold allocation changed")
    rows = []
    offsets = []
    for native in manifest16["records"]:
        old = original[native["id"]]
        duration = old["duration"]
        row = {k: old[k] for k in ("id", "dataset", "population", "source_group", "fit_group", "fold", "channel", "tempo", "duration", "event_count", "prefix_seconds", "prefix_support_seconds", "full_support_seconds")}
        reference = document(ROOT / old["reference"], freeze13["inputs"][old["reference"]])["reference"]
        track(ROOT / old["target"], freeze13["inputs"][old["target"]])
        with np.load(ROOT / old["target"], allow_pickle=False) as z:
            inherited = z["target_seconds"]
        for key in ("events", "frames"):
            track(ROOT / native["native"][key], native["native_sha256"][key])
        with np.load(ROOT / native["native"]["events"], allow_pickle=False) as z:
            times, indices = z["times"], z["indices"]
        with np.load(ROOT / native["native"]["frames"], allow_pickle=False) as z:
            frame_times = z["times"]
        if (len(times) != old["event_count"] or len(frame_times) != native["native_validation"]["frames"]
                or not np.array_equal(frame_times, np.arange(len(frame_times)) / 100.)
                or not np.array_equal(indices, np.rint(times * 100).astype(int)) or np.any(frame_times >= duration)):
            raise ValueError("Existing event/frame clocks differ")
        frame_edges = np.r_[0., (frame_times[:-1] + frame_times[1:]) / 2, duration]
        if np.any(np.diff(frame_edges) <= 0):
            raise ValueError("Proposed midpoint cells do not partition duration")
        dense = cells(frame_edges, reference)
        selected = np.zeros((len(times), 24))
        inside = indices < len(frame_times)
        if np.any(indices < 0):
            raise ValueError("Negative original index")
        selected[inside] = dense[indices[inside]]
        rebuild = cells(np.r_[times, duration], reference)
        if inherited.shape != rebuild.shape or not np.allclose(rebuild, inherited, rtol=0, atol=1e-9):
            raise ValueError("Inherited mixed targets changed")
        if not np.isclose(dense.sum(), old["full_support_seconds"], rtol=0, atol=1e-8):
            raise ValueError("Dense geometric support does not partition full reference")
        reproduction_path = N16 / "replay" / old["id"] / "reproduction.json"
        reproduction = document(reproduction_path, artifacts[relative(reproduction_path)])
        projection_path = ROOT / native["projection"]
        track(projection_path, freeze16["inputs"][native["projection"]])
        with np.load(projection_path, allow_pickle=False) as z:
            projection_times, projection_duration = z["times"], float(z["duration"])
        if projection_duration != duration or not np.array_equal(projection_times, np.arange(len(projection_times)) * 512 / 22050):
            raise ValueError("Cached projected-chroma clock differs")
        projection_header = header(projection_path, "chroma")
        if projection_header["shape"] != [12, len(projection_times)]:
            raise ValueError("Projected chroma is not the original 12-vector clock")
        offsets.extend((indices / 100 - times).tolist())
        row.update(target_schemes={SCHEMES[0]: support(inherited), SCHEMES[1]: support(dense), SCHEMES[2]: support(selected)},
                   geometry={"cropped_frames": len(frame_times), "raw_deframed_frames": native["native_validation"]["raw_frames"],
                             "original_segments": reproduction["segment_count"], "segment_feature_rows": reproduction["segment_count"] * 1001,
                             "resampled_samples": reproduction["actual_resampled_samples"], "padded_samples": reproduction["padded_samples"],
                             "native_duplicate_indices": len(indices) - len(set(indices.tolist())),
                             "native_indices_outside_cropped_frames": [{"event_index": int(j), "time": float(times[j]), "index": int(indices[j]), "sampled_frame_time": float(indices[j] / 100), "inherited_target_support_seconds": float(inherited[j].sum())} for j in np.flatnonzero(~inside)],
                             "sampled_frame_minus_event_seconds_min": float((indices / 100 - times).min()) if len(times) else None,
                             "sampled_frame_minus_event_seconds_max": float((indices / 100 - times).max()) if len(times) else None,
                             "native_events_past_last_projection_center": int(np.count_nonzero(indices / 100 > projection_times[-1])),
                             "dense_frames_past_last_projection_center": int(np.count_nonzero(frame_times > projection_times[-1])),
                             "projection_frames": len(projection_times), "projection_first_time": float(projection_times[0]),
                             "projection_last_time": float(projection_times[-1]), "projection_archive": native["projection"],
                             "projection_header": projection_header},
                   reference_geometry={"spans": len(reference), "first_start": reference[0][0] if reference else None,
                                       "last_end": reference[-1][1] if reference else None,
                                       "unsupported_seconds": duration - old["full_support_seconds"],
                                       "positive_gaps": sum(reference[i][0] > reference[i - 1][1] for i in range(1, len(reference))),
                                       "shortest_span_seconds": min((b - a for a, b, _ in reference), default=None)})
        rows.append(row)
    group_rows = []
    for group in manifest13["groups"]:
        members = [r for r in rows if r["fit_group"] == group["group"]]
        if {r["id"] for r in members} != set(group["members"]):
            raise ValueError("Original groups differ")
        group_rows.append({**group, "schemes": {name: aggregate(members, name) for name in SCHEMES}})
    summaries, folds = [], []
    for dataset in ("klangio", "idmt", "pooled"):
        subset = [r for r in rows if dataset == "pooled" or r["dataset"] == dataset]
        summaries.append({"dataset": dataset, "duration_seconds": sum(r["duration"] for r in subset),
                          "prefix_support_seconds": sum(r["prefix_support_seconds"] for r in subset),
                          "schemes": {name: aggregate(subset, name) for name in SCHEMES}})
        for fold in range(5):
            train, test = [r for r in subset if r["fold"] != fold], [r for r in subset if r["fold"] == fold]
            item = {"dataset": dataset, "fold": fold, "schemes": {}}
            for scheme in SCHEMES:
                a, b = aggregate(train, scheme), aggregate(test, scheme)
                item["schemes"][scheme] = {"train": a, "heldout": b,
                    "heldout_supported_classes_absent_in_train": [LABELS[k] for k in range(24) if b["class_support_seconds"][k] > 0 and a["class_support_seconds"][k] == 0]}
            folds.append(item)
    total_frames = sum(r["geometry"]["cropped_frames"] for r in rows)
    total_segment_rows = sum(r["geometry"]["segment_feature_rows"] for r in rows)
    total_raw_frames = sum(r["geometry"]["raw_deframed_frames"] for r in rows)
    fact_specs = [
        (HERE / "grouped_identity.py", [55, 111], "Direct code: namespace/seed/hash round-robin folds; old targets integrate the entire onset-to-next-onset cell, with mixed labels and no prefix loss."),
        (ROOT / "chordrec/strum_external.py", [155, 179], "Direct code: event score index is rint(native_time*100); exported frame centres are cropped strictly before audio duration; original native event intervals remain distinct from frame cells."),
        (ROOT / "chordrec/complement_decode.py", [13, 37], "Direct code: original event P is template scoring of duration-weighted means of normalized chroma over complete event cells; it is not instantaneous projected chroma."),
        (ROOT / "chordrec/projection.py", [22, 83], "Direct code: projected 12-chroma, unit column normalization, 22050Hz/512-hop/8192 centred Hann STFT and zero padding with resampling; defaults are confirmed by the old manifest config."),
        (ROOT / "chordrec/strum_data.py", [32, 92], "Direct code: major/minor spelling conversion; onset-held bounded references, leading/after-last-onset exclusion and whole gaps >2s excluded."),
        (ROOT / "chordrec/idmt.py", [19, 74], "Direct code: beat-held intervals; limited vocabulary conversion; ambiguous symbols unsupported, no extrapolation beyond first/last beats."),
        (ROOT / "docs/research/whole_change_2026-12-06/source_evidence/train_phone.pinned.py", [33, 95], "Direct pinned source: train split for optimization; named test split passed as validation and strum F1 checkpoint selection."),
        (ROOT.parent / "external/strumming-model/README.md", [44, 46], "Repository statement: released checkpoint synthetically pretrained then phone/pickup finetuned on Klangio corpus; not per-file training-history proof."),
        (ROOT / "docs/research/whole_change_2026-12-06/resource_audit.md", [1, 82], "Previously saved evidence audit read in full: unresolved acoustic-reference concerns and original paper exposure scope; no new listening or paper review here."),
    ]
    facts = []
    for path, lines, claim in fact_specs:
        facts.append({"path": relative(path), "sha256": track(path), "lines_inclusive": lines, "reading_depth": "Listed source section read directly; resource audit read in full.", "claim": claim})
    payload = {
        "schema": "sustained_identity_data_feasibility_v1", "status": "data_feasibility_only_no_experiment",
        "source_facts": facts, "class_order": LABELS, "records": rows, "groups": group_rows, "dataset_summaries": summaries, "fold_class_support": folds,
        "inventory": {"records": len(rows), "datasets": dict(Counter(r["dataset"] for r in rows)), "source_groups": len(group_rows),
                      "native_events": sum(r["event_count"] for r in rows), "cropped_frame_rows": total_frames,
                      "raw_deframed_frame_rows": total_raw_frames, "all_segment_frame_rows": total_segment_rows,
                      "original_segment_forward_calls": sum(r["geometry"]["original_segments"] for r in rows),
                      "duplicate_native_indices": sum(r["geometry"]["native_duplicate_indices"] for r in rows),
                      "outside_crop_native_events": sum(len(r["geometry"]["native_indices_outside_cropped_frames"]) for r in rows),
                      "native_sampling_offset_seconds_quantiles": np.quantile(offsets, [0,.25,.5,.75,1]).tolist()},
        "uncompressed_cache_estimates": {"units": "bytes; shape-based estimates, not measured extraction or compression",
            "selected_true_frame_768_float32": total_frames * 768 * 4, "raw_deframed_768_float32": total_raw_frames * 768 * 4,
            "all_original_segment_rows_768_float32": total_segment_rows * 768 * 4,
            "dense_chroma12_if_aligned_float64": total_frames * 12 * 8,
            "dense_target24_float64": total_frames * 24 * 8, "dense_target24_float32": total_frames * 24 * 4,
            "scope": "Excludes model loading, forward working memory, optimizer state/iterations, validation, IO and hash passes. 768 is the single source-audited proposed representation, not extracted here."},
        "target_geometry_status": {
            "inherited_event_cells": "Existing t_jc over [native_event_j,next_event), last to duration; feature sampled at rounded event frame. This assigns a mixture of future reference durations to one point.",
            "proposed_dense_frame_cells": "Feasibility definition only: original cropped 100Hz centres, boundaries at adjacent midpoints, first edge0 and last edge duration; overlap seconds per supported class. Gaps and unsupported labels contribute zero. No targets saved for fitting.",
            "proposed_native_selected_frame_cells": "Feasibility definition only: take the same dense target row at each frozen rounded native event index; outside cropped frame range remains a zero-support row, never a dropped event.",
            "prediction": "All branches would retain native event times/indices and initial N. Dense-training prefix support does not change that output convention.",
            "unresolved_training_weight_choice": "A common full-duration group denominator makes sparse total loss mass much smaller and changes effective regularization. Separate sampled-support normalization restores one unit per positive group but changes time/class sampling and the estimand. This must be frozen, not treated as merely more labels.",
            "zero_support": "Zero-support group data loss is zero; undefined means must not be treated as zero performance. Retain all records and all class/output channels.",
            "duplicate_native_indices": "This feasibility table retains each original event row, including repeated frame indices. The selected-frame target mass therefore repeats those frame cells; it is not a disjoint time coverage. A future supervision weighting must state this explicitly without silently deleting native output events.",
        },
        "projection_alignment": {"existing_config": manifest11["feature_config"], "native_hz": 100., "projection_hz": 22050/512,
            "no_interpolation_performed": True,
            "required_frozen_choice": "Define one common mapping from original projected-chroma centres to the neural frame/event sampling positions (nearest vs linear and endpoint handling remain undecided). Train and predict with that identical representation. Do not use old full-event P pooling as a point feature.",
            "window_semantics": "The projected observation spans a centred8192-sample window, approximately371.5ms; neural sampling alignment does not make their acoustic supports identical.",
            "historical_binding_limit": manifest11["historical_frame_cache_limit"]},
        "evidence_limits": [
            "All418 files are previously exposed development material; OOF groups prevent this new readout's direct heldout target fit, not old representation/corpus exposure or prior method-selection exposure.",
            "Klangio recorded-corpus exposure is documented; exact per-file historical checkpoint optimization membership is unknown. IDMT exclusion is supported by reported provenance, not a complete training-log audit.",
            "Continuous Klangio labels are a project hold-between-strums convention, not new acoustic verification. The4013/4028 source/reference concerns remain, and labels are not changed or filtered.",
            "IDMT beat annotation and coarse major/minor normalization do not newly certify precise acoustic chord boundaries or attacks.",
            "Dense frames within recordings are dependent; paired phone/line and IDMT instruments/tempi remain grouped. Filename groups do not establish independent performers.",
            "768local features remain pretrained nonlinear representations; dense supervision changes the target's temporal support, not just sample count, and no success is inferred from feasibility.",
            "No new audio, network forward, representation extraction, model fit, classifier, interpolation or decoding was performed."
        ]}
    output.mkdir(parents=True)
    save(output / "feasibility.json", payload)
    save(output / "input_hashes.json", inputs)
    save(output / "run.json", {"status": "complete", "script": relative(__file__), "script_sha256": digest(__file__),
        "input_hashes": relative(output / "input_hashes.json"), "input_hashes_sha256": digest(output / "input_hashes.json"),
        "feasibility_sha256": digest(output / "feasibility.json"), "inputs": len(inputs), "source_facts": len(facts),
        "hashing_seconds_nested": hash_seconds, "internal_seconds_before_run_write": time.perf_counter()-started,
        "cost_scope": "This formal cached data-feasibility calculation only; prior source/schema preview reads were not timed. External GNU time covers startup/final write. Old audio/checkpoint/full historical inventory not rehashed.",
        "new_forward_calls": 0, "model_fits": 0, "new_prediction_paths": 0, "numpy_version": np.__version__})
    print(json.dumps(payload["inventory"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    run(parser.parse_args().output)
