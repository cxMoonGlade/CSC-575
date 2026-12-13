"""Observe original overlapping contexts before attaching existing references."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STUDY = ROOT / "results/whole_change/overlap_context"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

EPS = 1e-9
JOIN_EPS = 1e-8
SR, FPS, SEGMENT, HOP, HALF = 16000, 100, 160000, 80000, 2304
CHOICES = ("keep_E", "support_P", "third", "shared_candidate", "third_from_agreement", "no_alternate")
EFFECTS = ("beneficial", "harmful", "equal_supported", "both_wrong", "unsupported")
GEOMETRY = ("no_alternate", "local_edge", "real_frontend_padding", "context_padding", "core")
MARGIN_BINS = ("low_E__low_P", "low_E__high_P", "high_E__low_P", "high_E__high_P")
EDGE_GROUPS = ("initial", "no_switch", "labelled_match", "timing_only", "stable_interior", "other")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def hash_paths(paths):
    return {relative(path): digest(path) for path in sorted(set(paths))}


def check_hashes(values):
    for name, expected in values.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed artifact: {name}")


def contexts_for_frame(global_frame, resampled_samples):
    """Map one original rounded frame into the unchanged segment geometry."""
    g, length = int(global_frame), int(resampled_samples)
    if g != global_frame or length != resampled_samples or g < 0 or length <= 0:
        raise ValueError("Expected a nonnegative integer frame and positive sample length")
    multiples = (length + SEGMENT - 1) // SEGMENT
    count = 2 * multiples - 1
    limit = 1001 if count == 1 else multiples * 1000
    if g >= limit:
        raise ValueError("Frame is outside original deframed output")
    views, dropped, selected = [], [], None
    for i in range(count):
        k = g - 500 * i
        if count > 1 and k == 1000:
            dropped.append(i)
        if not 0 <= k < (1001 if count == 1 else 1000):
            continue
        local_left, local_right = 160 * k - HALF, 160 * k + HALF
        real_left, real_right = 160 * g - HALF, 160 * g + HALF
        start = HOP * i
        valid = max(0, min(SEGMENT, length - start))
        keep_start, keep_end = ((0, 1001) if count == 1 else
                               (0, 750) if i == 0 else
                               (250, 1000) if i == count - 1 else (250, 750))
        view = {"segment": i, "local_frame": k,
                "local_complete": local_left >= 0 and local_right <= SEGMENT,
                "real_frontend_complete": real_left >= 0 and real_right <= length,
                "context_real_samples": valid, "context_padding_samples": SEGMENT - valid,
                "edge_distance_frames": min(k, 1000 - k),
                "retained": keep_start <= k < keep_end}
        views.append(view)
        if view["retained"]:
            if selected is not None:
                raise ValueError("More than one retained context")
            selected = view
    if selected is None or len(views) not in (1, 2):
        raise ValueError("Invalid original context coverage")
    alternate = next((v for v in views if not v["retained"]), None)
    if alternate is None:
        group = "no_alternate"
    elif not all(v["local_complete"] for v in views):
        group = "local_edge"
    elif not selected["real_frontend_complete"]:
        group = "real_frontend_padding"
    elif any(v["context_padding_samples"] for v in views):
        group = "context_padding"
    else:
        group = "core"
    seams = [750 + 500 * i for i in range(max(0, count - 1))]
    return {"global_frame": g, "segment_count": count, "selected": selected,
            "alternate": alternate, "views": views, "dropped_endpoint_views": dropped,
            "geometry_group": group, "core": group == "core",
            "seam_distance_frames": min(abs(g - value) for value in seams) if seams else None}


def choice_relation(a, b, z):
    if z is None:
        return "no_alternate"
    if a == b:
        return "shared_candidate" if z == a else "third_from_agreement"
    return "keep_E" if z == a else "support_P" if z == b else "third"


def verify_segment_geometry(segment_arrays):
    e, s = segment_arrays["chords_output"], segment_arrays["reg_strums_output"]
    length = int(segment_arrays["actual_resampled_samples"])
    count = 2 * ((length + SEGMENT - 1) // SEGMENT) - 1
    if e.shape != (count, 1001, 24) or s.shape != (count, 1001, 3):
        raise ValueError("Segment output dimensions differ from the original model")
    if not np.isfinite(e).all() or not np.isfinite(s).all():
        raise ValueError("Nonfinite segment outputs")
    if int(segment_arrays["padded_samples"]) != ((length + SEGMENT - 1) // SEGMENT) * SEGMENT:
        raise ValueError("Padding differs from the original whole-segment convention")
    starts = np.arange(count) * HOP
    indices = np.arange(count)[:, None] * 500 + np.arange(1001)[None, :]
    mask = np.zeros((count, 1001), dtype=bool)
    for i in range(count):
        start, end = ((0, 1001) if count == 1 else (0, 750) if i == 0 else
                      (250, 1000) if i == count - 1 else (250, 750))
        mask[i, start:end] = True
    for key, expected in (("segment_starts_samples", starts), ("global_frame_indices", indices), ("retained_mask", mask)):
        if not np.array_equal(segment_arrays[key], expected):
            raise ValueError(f"Incorrect stored segment geometry: {key}")
    return length, count


def observe_record(record, segment_arrays, native):
    length, count = verify_segment_geometry(segment_arrays)
    times, indices = native["events"]["times"], native["events"]["indices"]
    e, p = native["evidence"]["neural"], native["evidence"]["projection"]
    if (e.shape != (len(times), 24) or p.shape != e.shape or len(indices) != len(times)
            or not np.isfinite(e).all() or not np.isfinite(p).all()
            or not np.array_equal(times, native["evidence"]["times"])
            or not np.array_equal(indices, np.rint(times * FPS).astype(int))
            or not np.array_equal(e, native["events"]["chord_scores"])):
        raise ValueError("Original native event/evidence alignment differs")
    a, b = np.argmax(e, axis=1), np.argmax(p, axis=1)
    if not np.array_equal(a, native["evidence"]["path_joint_model"]):
        raise ValueError("Original path is not the retained event argmax")
    selected_e, alternate_e = np.zeros_like(e), np.zeros_like(e)
    selected_s, alternate_s = np.zeros((len(times), 3)), np.zeros((len(times), 3))
    available = np.zeros(len(times), dtype=bool)
    rows = []
    frame_count = len(native["frames"]["times"])
    for j, (timestamp, g) in enumerate(zip(times, indices)):
        geometry = contexts_for_frame(int(g), length)
        sel, alt = geometry["selected"], geometry["alternate"]
        selected_e[j] = segment_arrays["chords_output"][sel["segment"], sel["local_frame"]]
        selected_s[j] = segment_arrays["reg_strums_output"][sel["segment"], sel["local_frame"]]
        if (not np.array_equal(selected_e[j], e[j]) or
                not np.array_equal(selected_s[j], native["raw"]["reg_strums_output"][g])):
            raise ValueError("Retained segment does not reproduce the native readout")
        z = None
        if alt is not None:
            available[j] = True
            alternate_e[j] = segment_arrays["chords_output"][alt["segment"], alt["local_frame"]]
            alternate_s[j] = segment_arrays["reg_strums_output"][alt["segment"], alt["local_frame"]]
            z = int(np.argmax(alternate_e[j]))
        aa, bb = int(a[j]), int(b[j])
        row = {"id": record["id"], "dataset": record["dataset"], "population": record["population"],
               "source_group": record["source_group"], "channel": record["channel"],
               "event_index": j, "time": float(timestamp), "global_frame": int(g),
               "frame_outside_true_crop": int(g) >= frame_count,
               "a": aa, "b": bb, "z": z, "source_disagreement": aa != bb,
               "choice_relation": choice_relation(aa, bb, z),
               "dE": float(e[j, aa] - e[j, bb]), "dP": float(p[j, bb] - p[j, aa]),
               "alternate_b_minus_a": float(alternate_e[j, bb] - alternate_e[j, aa]) if alt else None,
               "selected_top_ties": int(np.sum(e[j] == e[j].max())),
               "projection_top_ties": int(np.sum(p[j] == p[j].max())),
               "alternate_top_ties": int(np.sum(alternate_e[j] == alternate_e[j].max())) if alt else None,
               "selected_segment": sel["segment"], "selected_local_frame": sel["local_frame"],
               "alternate_segment": alt["segment"] if alt else None,
               "alternate_local_frame": alt["local_frame"] if alt else None,
               "selected_local_complete": sel["local_complete"],
               "alternate_local_complete": alt["local_complete"] if alt else None,
               "real_frontend_complete": sel["real_frontend_complete"],
               "selected_context_padding_samples": sel["context_padding_samples"],
               "alternate_context_padding_samples": alt["context_padding_samples"] if alt else None,
               "geometry_group": geometry["geometry_group"], "core": geometry["core"],
               "dropped_endpoint_views": geometry["dropped_endpoint_views"],
               "seam_distance_frames": geometry["seam_distance_frames"],
               "initial": j == 0, "original_label_switch": j > 0 and a[j] != a[j - 1]}
        row["original_label_switch"] = bool(row["original_label_switch"])
        rows.append(row)
    arrays = {"times": times, "indices": indices, "a": a, "b": b, "E": e, "P": p,
              "selected_E": selected_e, "alternate_E": alternate_e, "alternate_available": available,
              "selected_strum": selected_s, "alternate_strum": alternate_s,
              "resampled_samples": length, "segment_count": count}
    return arrays, rows


def fixed_cutpoints(rows):
    datasets = sorted({row["dataset"] for row in rows})
    result = {}
    for dataset in datasets:
        selected = [r for r in rows if r["dataset"] == dataset and r["source_disagreement"]]
        result[dataset] = {"events": len(selected),
                           "dE": float(np.median([r["dE"] for r in selected])) if selected else None,
                           "dP": float(np.median([r["dP"] for r in selected])) if selected else None}
    return {"datasets": result, "scope": "All original source-disagreement native events; no target values read",
            "tie_rule": "Values equal to a median remain in the low cell", "cutpoint_method": "numpy.median"}


def margin_bin(row, cutpoints):
    if not row["source_disagreement"]:
        return "source_agreement"
    cut = cutpoints["datasets"][row["dataset"]]
    if cut["dE"] is None or cut["dP"] is None:
        raise ValueError("Missing cutpoint for a source disagreement")
    return ("high_E" if row["dE"] > cut["dE"] else "low_E") + "__" + (
        "high_P" if row["dP"] > cut["dP"] else "low_P")


def join_old_times(rows, values):
    times = np.asarray([r["time"] for r in rows])
    result = []
    for value in values:
        exact = np.flatnonzero(times == value)
        indices = exact if len(exact) else np.flatnonzero(np.abs(times - value) <= JOIN_EPS)
        if len(indices) != 1:
            raise ValueError("Old prediction edge cannot be uniquely joined to its original native event")
        result.append(int(indices[0]))
    if len(set(result)) != len(result):
        raise ValueError("Repeated old prediction edge identity")
    return result


def annotate_rows(event_rows, target_seconds, reference_info):
    targets = np.asarray(target_seconds, dtype=float)
    if (targets.shape != (len(event_rows), 24) or not np.isfinite(targets).all()
            or np.any(targets < 0)):
        raise ValueError("Malformed full mixed-cell target array")
    if any(row["id"] != reference_info["id"] for row in event_rows):
        raise ValueError("Reference and original event identities differ")
    metrics = reference_info["old_joint_metrics"]
    label_ids = join_old_times(event_rows, [p["prediction_time"] for p in metrics["change_pairs"]])
    timing_ids = join_old_times(event_rows, [p["prediction_time"] for p in metrics["boundary_pairs"]])
    stable_ids = join_old_times(event_rows, metrics["stable_switch_times"])
    labelled = dict(zip(label_ids, metrics["change_pairs"]))
    timing = dict(zip(timing_ids, metrics["boundary_pairs"]))
    if len(labelled) != metrics["change_matches"] or len(timing) != metrics["boundary_matches"] or len(stable_ids) != metrics["stable_switches"]:
        raise ValueError("Existing edge counts do not match their stored traces")
    output = []
    for j, observed in enumerate(event_rows):
        row = dict(observed)
        support = float(targets[j].sum())
        ta, tb = float(targets[j, row["a"]]), float(targets[j, row["b"]])
        tz = float(targets[j, row["z"]]) if row["z"] is not None else None
        gain = tb - ta
        effect = ("unsupported" if support == 0 else "both_wrong" if ta == 0 and tb == 0 else
                  "beneficial" if gain > EPS else "harmful" if gain < -EPS else "equal_supported")
        row.update(target_support_seconds=support, t_a=ta, t_b=tb, t_z=tz,
                   gain_seconds=gain, effect=effect,
                   labelled_match=j in labelled, timing_match=j in timing, stable_switch=j in stable_ids,
                   old_labelled_identity=labelled.get(j), old_timing_identity=timing.get(j))
        row["edge_group"] = ("initial" if row["initial"] else "no_switch" if not row["original_label_switch"] else
                             "labelled_match" if row["labelled_match"] else "timing_only" if row["timing_match"] else
                             "stable_interior" if row["stable_switch"] else "other")
        output.append(row)
    return output


def aggregate_group(group):
    n = len(group)
    effects = {name: sum(r["effect"] == name for r in group) for name in EFFECTS}
    pos = sum(max(r["gain_seconds"], 0.) for r in group)
    neg = sum(min(r["gain_seconds"], 0.) for r in group)
    return {"events": n, "records": len({r["id"] for r in group}),
            "source_groups": len({r["source_group"] for r in group}), "effect_counts": effects,
            "target_support_seconds": sum(r["target_support_seconds"] for r in group),
            "positive_gain_seconds": pos, "negative_gain_seconds": neg,
            "beneficial_fraction_among_nonzero_effects": effects["beneficial"] / (effects["beneficial"] + effects["harmful"])
            if effects["beneficial"] + effects["harmful"] else None,
            "original_labelled_match_events": sum(r["labelled_match"] for r in group),
            "original_timing_match_events": sum(r["timing_match"] for r in group),
            "original_stable_switch_events": sum(r["stable_switch"] for r in group),
            "dE_quartiles": np.quantile([r["dE"] for r in group], [.25, .5, .75], method="linear").tolist() if n else None,
            "dP_quartiles": np.quantile([r["dP"] for r in group], [.25, .5, .75], method="linear").tolist() if n else None}


def summarize(rows, cutpoints):
    """Report fixed strata without selecting a view, class, threshold or path."""
    output, coverage = [], []
    datasets = sorted({r["dataset"] for r in rows})
    for dataset in datasets:
        data = [r for r in rows if r["dataset"] == dataset]
        for name in GEOMETRY:
            group = [r for r in data if r["geometry_group"] == name]
            coverage.append({"dataset": dataset, "geometry_group": name, **aggregate_group(group)})
        for support in ("all", "core"):
            supported = data if support == "all" else [r for r in data if r["core"]]
            for disagreement in (False, True):
                population = [r for r in supported if r["source_disagreement"] == disagreement]
                for choice in CHOICES:
                    group = [r for r in population if r["choice_relation"] == choice]
                    output.append({"level": "dataset", "dataset": dataset, "support": support,
                                   "source_disagreement": disagreement, "choice_relation": choice, **aggregate_group(group)})
                    if disagreement:
                        for cell in MARGIN_BINS:
                            members = [r for r in group if margin_bin(r, cutpoints) == cell]
                            output.append({"level": "margin_cell", "dataset": dataset, "support": support,
                                           "source_disagreement": True, "choice_relation": choice,
                                           "margin_cell": cell, **aggregate_group(members)})
                        for edge in EDGE_GROUPS:
                            members = [r for r in group if r["edge_group"] == edge]
                            output.append({"level": "original_edge", "dataset": dataset, "support": support,
                                           "source_disagreement": True, "choice_relation": choice,
                                           "edge_group": edge, **aggregate_group(members)})
    groups = defaultdict(list)
    for row in rows:
        for support in ("all", "core") if row["core"] else ("all",):
            groups[(row["dataset"], row["source_group"], support,
                    row["source_disagreement"], row["choice_relation"])].append(row)
    group_rows = [{"dataset": d, "source_group": g, "support": s, "source_disagreement": diff,
                   "choice_relation": c, **aggregate_group(values)} for (d, g, s, diff, c), values in sorted(groups.items())]
    return {"rows": output, "coverage": coverage, "group_rows": group_rows, "cutpoints": cutpoints,
            "scope": "Descriptive exposed-source events; gain is an isolated candidate coverage difference, not a decoded path improvement."}


def observe(study=STUDY):
    from overlap_context_replay import completed_replay, load_native
    started = time.perf_counter()
    manifest, marker = completed_replay(study)
    pre_validation_seconds = time.perf_counter() - started
    folder = study / "observations"
    folder.mkdir()
    all_rows, costs, artifacts = [], [], []
    records = {r["id"]: r for r in manifest["records"]}
    for ident in manifest["processing_order"]:
        record = records[ident]
        start = time.perf_counter()
        native = load_native(record)
        path = study / "replay" / ident / "segment_outputs.npz"
        with np.load(path, allow_pickle=False) as data:
            segments = {key: data[key] for key in data.files}
        arrays, rows = observe_record(record, segments, native)
        array_path, row_path = folder / (ident + ".npz"), folder / (ident + ".json")
        np.savez_compressed(array_path, **arrays)
        save(row_path, rows)
        artifacts.extend([array_path, row_path])
        all_rows.extend(rows)
        costs.append({"id": ident, "events": len(rows), "seconds_including_load_and_write": time.perf_counter() - start})
    cutpoints = fixed_cutpoints(all_rows)
    if len(all_rows) != sum(record["event_count"] for record in records.values()):
        raise ValueError("Observation count differs from the frozen original event inventory")
    save(folder / "cutpoints.json", cutpoints)
    artifacts.append(folder / "cutpoints.json")
    save(study / "observations_complete.json", {"records": len(records), "events": len(all_rows),
                                               "input_replay_complete_sha256": digest(study / "replay_complete.json"),
                                               "freeze_sha256": digest(study / "freeze.json"),
                                               "artifacts": hash_paths(artifacts), "costs": costs,
                                               "pre_validation_seconds_nested": pre_validation_seconds,
                                               "wall_seconds": time.perf_counter() - started,
                                               "reference_or_target_contents_read": False})
    print(json.dumps({"observed_records": len(records), "observed_events": len(all_rows)}), flush=True)


def completed_observations(study=STUDY):
    from overlap_context_replay import completed_replay
    manifest, _ = completed_replay(study)
    marker = read(study / "observations_complete.json")
    expected = {relative(study / "observations" / (r["id"] + ext)) for r in manifest["records"] for ext in (".npz", ".json")}
    expected.add(relative(study / "observations/cutpoints.json"))
    actual = {relative(path) for path in (study / "observations").rglob("*") if path.is_file()}
    if (set(marker["artifacts"]) != expected or actual != expected or marker["records"] != len(manifest["records"])
            or marker["events"] != sum(r["event_count"] for r in manifest["records"])
            or marker["reference_or_target_contents_read"] is not False
            or marker["freeze_sha256"] != digest(study / "freeze.json")
            or marker["input_replay_complete_sha256"] != digest(study / "replay_complete.json")):
        raise ValueError("Observation completion marker is inconsistent")
    check_hashes(marker["artifacts"])
    return manifest, marker


def annotate(study=STUDY):
    started = time.perf_counter()
    manifest, marker = completed_observations(study)
    frozen_inputs = read(study / "freeze.json")["inputs"]
    source_manifest = ROOT / "results/whole_change/grouped_identity/manifest.json"
    source_freeze = ROOT / "results/whole_change/grouped_identity/freeze.json"
    check_hashes({relative(path): frozen_inputs[relative(path)] for path in (source_manifest, source_freeze)})
    original = {r["id"]: r for r in read(source_manifest)["records"] if r["role"] == "real_oof"}
    bound = read(source_freeze)["inputs"]
    if set(original) != {r["id"] for r in manifest["records"]}:
        raise ValueError("Natural reference inventory differs")
    inputs = hash_paths([source_manifest, source_freeze, study / "observations_complete.json"])
    targets = {r[key]: bound[r[key]] for r in original.values() for key in ("target", "reference")}
    if any(frozen_inputs.get(name) != expected for name, expected in targets.items()):
        raise ValueError("Targets and references were not bound by the current experiment freeze")
    check_hashes(targets)
    inputs.update(targets)
    observations = {}
    for record in manifest["records"]:
        observed = read(study / "observations" / (record["id"] + ".json"))
        if (len(observed) != record["event_count"] or
                any(row["id"] != record["id"] or row["event_index"] != j for j, row in enumerate(observed))):
            raise ValueError("Observed events differ from their frozen recording and original order")
        observations[record["id"]] = observed
    pre_validation_seconds = time.perf_counter() - started
    folder = study / "annotations"
    folder.mkdir()
    rows, costs, artifacts = [], [], []
    for record in manifest["records"]:
        start = time.perf_counter()
        old = original[record["id"]]
        observed = observations[record["id"]]
        with np.load(ROOT / old["target"], allow_pickle=False) as data:
            target = data["target_seconds"]
        reference = read(ROOT / old["reference"])
        annotated = annotate_rows(observed, target, reference)
        path = folder / (record["id"] + ".json")
        save(path, annotated)
        artifacts.append(path)
        rows.extend(annotated)
        costs.append({"id": record["id"], "seconds_including_io": time.perf_counter() - start})
    cutpoints = read(study / "observations/cutpoints.json")
    summary = summarize(rows, cutpoints)
    save(folder / "summaries.json", summary)
    artifacts.append(folder / "summaries.json")
    save(study / "annotation_complete.json", {"records": len(manifest["records"]), "events": len(rows),
                                             "inputs": inputs, "artifacts": hash_paths(artifacts), "costs": costs,
                                             "pre_validation_seconds_nested": pre_validation_seconds,
                                             "wall_seconds": time.perf_counter() - started,
                                             "new_prediction_paths": False, "learner_fitted": False})
    print(json.dumps({"annotated_records": len(manifest["records"]), "annotated_events": len(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("observe", "annotate"))
    parser.add_argument("--study", type=Path, default=STUDY)
    args = parser.parse_args()
    globals()[args.stage](args.study.resolve())


if __name__ == "__main__":
    main()
