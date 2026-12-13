"""Freeze and inspect four fixed ordered-pair scores; never decode a path."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from anchor_temporal import clean, digest, geometry, quantiles, save
from chordrec.model import LABELS, chord_templates
from chordrec.strum_metrics import _inside

PROTOCOL = HERE / "identity_pair_protocol.md"
DEFAULT = ROOT / "results/whole_change/identity_pair"
ANCHOR = ROOT / "results/whole_change/anchor_temporal"
SCORES = ("N", "S", "R", "Q")
CATEGORIES = ("matched_reference_change", "stable_interior", "unmatched_nonstable", "outside_reference")
EPS = 1e-12
STAY = np.eye(24, dtype=bool)


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_hashes(hashes):
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Previously bound input changed: {name}")


def template_geometry():
    templates = chord_templates()
    incidence = (templates > 0).astype(np.int64)
    if not np.array_equal(templates, incidence / np.sqrt(3)):
        raise ValueError("The fixed equal-weight unit triad templates changed")
    differences = incidence[None, :, :] - incidence[:, None, :]
    squared_norms = np.sum((templates[None, :, :] - templates[:, None, :]) ** 2, axis=2)
    by_difference = defaultdict(list)
    for a in range(24):
        for b in range(24):
            by_difference[tuple(differences[a, b])].append([a, b])
    mapping, groups = np.empty((24, 24), int), []
    for index, (difference, pairs) in enumerate(sorted(by_difference.items())):
        for a, b in pairs:
            mapping[a, b] = index
        groups.append({"group_id": index, "integer_incidence_difference": list(difference), "pairs": pairs})
    return {"labels": list(LABELS[:24]), "squared_norms": squared_norms,
            "pair_to_group": mapping, "groups": groups, "epsilon": EPS}


def pair_scores(neural, projection, squared_norms=None):
    """All matrices use row=before and column=after; stays are included."""
    neural, projection = np.asarray(neural, np.float64), np.asarray(projection, np.float64)
    if neural.ndim != 2 or neural.shape[1:] != (24,) or projection.shape != neural.shape or not np.isfinite(neural).all() or not np.isfinite(projection).all():
        raise ValueError("Expected matching finite event-by-24 original scores")
    if squared_norms is None:
        squared_norms = template_geometry()["squared_norms"]
    squared_norms = np.asarray(squared_norms, np.float64)
    if squared_norms.shape != (24, 24) or not np.isfinite(squared_norms).all():
        raise ValueError("Invalid fixed template geometry")
    delta = np.diff(projection, axis=0)
    result = {"N": neural[:-1, :, None] + neural[1:, None, :],
              "S": projection[:-1, :, None] + projection[1:, None, :]}
    result["R"] = delta[:, None, :] - delta[:, :, None]
    result["Q"] = 2 * result["R"] - squared_norms[None, :, :]
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite pair-score arithmetic")
    return result


def alias_spreads(matrices, groups):
    maximum = {"R": 0.0, "Q": 0.0}
    for group in groups:
        pairs = group["pairs"]
        if len(pairs) < 2:
            continue
        a, b = np.asarray(pairs).T
        for name in maximum:
            values = matrices[name][:, a, b]
            spread = float(np.max(np.ptp(values, axis=1))) if len(values) else 0.0
            maximum[name] = max(maximum[name], spread)
            if spread > EPS:
                raise ValueError("Structurally identical template differences have inconsistent scores")
    return maximum


def score_summary(matrix):
    matrix = np.asarray(matrix, np.float64)
    if matrix.shape != (24, 24) or not np.isfinite(matrix).all():
        raise ValueError("Expected one finite 24-by-24 score matrix")
    maximum = float(np.max(matrix))
    top = matrix >= maximum - EPS
    change, stay = float(np.max(matrix[~STAY])), float(np.max(matrix[STAY]))
    kind = "strict_change" if change > stay + EPS else "strict_stay" if stay > change + EPS else "tie"
    return {"maximum": maximum, "maximum_change": change, "maximum_stay": stay,
            "change_minus_stay": change - stay, "preference": kind,
            "top_size": int(top.sum()), "top_change_count": int(top[~STAY].sum()),
            "top_stay_count": int(top[STAY].sum())}, top


def rank_pair(matrix, pair):
    if pair is None:
        return {"target_score": None, "best_rank": None, "worst_rank": None,
                "target_in_top": None, "unique_correct": None}
    a, b = pair
    if not (isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)) and 0 <= a < 24 and 0 <= b < 24):
        raise ValueError("Invalid target pair")
    value = float(matrix[a, b])
    top = matrix >= np.max(matrix) - EPS
    return {"target_score": value, "best_rank": 1 + int(np.count_nonzero(matrix > value + EPS)),
            "worst_rank": int(np.count_nonzero(matrix >= value - EPS)),
            "target_in_top": bool(top[a, b]), "unique_correct": bool(top[a, b] and top.sum() == 1)}


def read_evidence(path, duration):
    with np.load(path, allow_pickle=False) as saved:
        result = {name: saved[key].copy() for name, key in
                  (("times", "times"), ("neural", "neural"), ("projection", "projection"), ("path", "path_joint_model"))}
    result["times"] = np.asarray(result["times"], np.float64)
    for key in ("neural", "projection"):
        result[key] = np.asarray(result[key], np.float64)
        if result[key].shape != (len(result["times"]), 24) or not np.isfinite(result[key]).all():
            raise ValueError("Invalid original event scores")
    geometry(result["times"], result["path"], duration)
    if not np.array_equal(result["path"], np.argmax(result["neural"], axis=1)):
        raise ValueError("Original neural path is not the saved event argmax")
    return result


def source_paths():
    return [Path(__file__), PROTOCOL, ROOT / "tests/test_identity_pair_diagnostic.py",
            HERE / "anchor_temporal.py", HERE / "template_difference_geometry.py", HERE / "template_difference_derivation.md",
            *sorted((ROOT / "chordrec").glob("*.py"))]


def prepare(study, anchor=ANCHOR):
    started = time.perf_counter()
    if study.exists():
        raise FileExistsError("Use a new directory; partial work must be retained")
    origin = read_json(anchor / "manifest.json")
    old_freeze = read_json(anchor / "freeze.json")
    completed = read_json(anchor / "annotation_complete.json")
    if completed.get("status") != "complete" or digest(anchor / "freeze.json") != completed["freeze_sha256"] or digest(anchor / "manifest.json") != old_freeze["manifest_sha256"]:
        raise ValueError("The completed temporal diagnostic has invalid provenance")
    if len(origin["records"]) != 1122 or completed["counts"]["records"] != 1122 or completed["counts"]["own_edges"] != 41930 or completed["counts"]["zero_support_records"] != 26:
        raise ValueError("The entire fixed exposed inventory is required")
    inputs = {relative(anchor / name): digest(anchor / name) for name in ("manifest.json", "freeze.json", "annotation_complete.json")}
    evidence_inputs, annotation_inputs, records = {}, {}, []
    counts = Counter()
    for original in origin["records"]:
        name = original["evidence"]
        expected = original["evidence_sha256"]
        if expected != old_freeze["acoustic_inputs"][name]:
            raise ValueError("Original evidence is not bound to the prior freeze")
        evidence_inputs[name] = expected
        annotation = relative(anchor / "annotations/records" / f"{original['id']}.json")
        annotation_inputs[annotation] = completed["artifacts"][annotation]
        record = {key: original[key] for key in ("id", "population", "dataset", "source_group", "channel", "piece_id", "tempo", "construction_source_pair", "duration", "audio_sha256", "evidence", "evidence_sha256")}
        record.update(annotation=annotation, annotation_sha256=annotation_inputs[annotation])
        records.append(record)
    if len({r["id"] for r in records}) != len(records) or len(evidence_inputs) != len(records) or len(annotation_inputs) != len(records):
        raise ValueError("Duplicate record, evidence or annotation")
    tick = time.perf_counter()
    verify_hashes(evidence_inputs)
    verify_hashes(annotation_inputs)  # Opaque bytes: targets remain unread.
    input_hash_seconds = time.perf_counter() - tick
    for record in records:
        arrays = read_evidence(ROOT / record["evidence"], record["duration"])
        record["event_count"] = len(arrays["times"])
        record["prefix_seconds"] = float(arrays["times"][0]) if len(arrays["times"]) else record["duration"]
        counts.update(records=1, events=record["event_count"], edges=max(0, record["event_count"] - 1))
    if dict(counts) != {"records": 1122, "events": 43052, "edges": 41930}:
        raise ValueError("The original own-grid inventory changed")
    for name in ("result.json", "cost.json"):
        path = ROOT / "results/whole_change/template_difference_geometry" / name
        inputs[relative(path)] = digest(path)
    path = ROOT / "results/whole_change/template_difference_geometry_process_time.txt"
    inputs[relative(path)] = digest(path)
    sources = {relative(path): digest(path) for path in source_paths()}
    study.mkdir(parents=True)
    save(study / "template_geometry.json", template_geometry())
    manifest = {"schema": "identity_pair_manifest_v1", "records": records, "counts": dict(counts),
                "zero_support_records": 26, "expected_old_action_cases": 37,
                "population_counts": dict(Counter(r["population"] for r in records)),
                "all_material_exposed": True, "input_scope": "Original linear event P and neural E only; no renormalized temporal vectors or new audio features."}
    save(study / "manifest.json", manifest)
    for name in ("manifest.json", "template_geometry.json"):
        inputs[relative(study / name)] = digest(study / name)
    for name, expected in sources.items():
        target = study / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if digest(target) != expected:
            raise ValueError("Source changed during preparation")
    save(study / "freeze.json", {"schema": "identity_pair_freeze_v1", "sources": sources,
         "inputs": inputs, "evidence_inputs": evidence_inputs, "annotation_inputs": annotation_inputs,
         "source_annotation_complete_sha256": digest(anchor / "annotation_complete.json"),
         "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
         "python": sys.version, "input_hash_seconds_nested": input_hash_seconds,
         "internal_seconds_before_freeze_write": time.perf_counter() - started,
         "scope": "Preparation verifies existing cached evidence and opaque annotation hashes. No score observation, reference parsing, model inference or acoustic extraction."})
    return dict(counts)


def check(study, *, annotations=False):
    frozen = read_json(study / "freeze.json")
    if frozen["schema"] != "identity_pair_freeze_v1":
        raise ValueError("Unknown diagnostic freeze")
    for hashes in (frozen["sources"], frozen["inputs"], frozen["evidence_inputs"], frozen["annotation_inputs"] if annotations else {}):
        verify_hashes(hashes)
    for name, expected in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Frozen source snapshot changed")
    for name, version in frozen["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Package version changed")
    return read_json(study / "manifest.json"), frozen


def observe(study):
    started = time.perf_counter()
    manifest, _ = check(study)
    precheck_seconds = time.perf_counter() - started
    destination = study / "observations"
    destination.mkdir(exist_ok=False)
    templates = read_json(study / "template_geometry.json")
    files, costs, index = {}, [], []
    total_edges = 0
    for record in manifest["records"]:
        local_start = tick = time.perf_counter()
        arrays = read_evidence(ROOT / record["evidence"], record["duration"])
        local = {"id": record["id"], "input_read_and_validation_seconds": time.perf_counter() - tick}
        tick = time.perf_counter()
        matrices = pair_scores(arrays["neural"], arrays["projection"], templates["squared_norms"])
        spreads = alias_spreads(matrices, templates["groups"])
        rows, top_masks = [], np.empty((4, max(0, len(arrays["times"]) - 1), 24, 24), bool)
        for edge in range(max(0, len(arrays["times"]) - 1)):
            pair = arrays["path"][edge:edge + 2].tolist()
            scores = {}
            for j, name in enumerate(SCORES):
                scores[name], top_masks[j, edge] = score_summary(matrices[name][edge])
                scores[name]["joint_pair_ranking"] = rank_pair(matrices[name][edge], pair)
            r = matrices["R"][edge]
            positive, negative = int(np.count_nonzero(r[~STAY] > EPS)), int(np.count_nonzero(r[~STAY] < -EPS))
            zero = int(np.count_nonzero(np.abs(r[~STAY]) <= EPS))
            if positive != negative or positive + negative + zero != 552 or positive > 276:
                raise AssertionError("Relative-score antisymmetry check failed")
            rows.append({"edge_index": edge, "time": float(arrays["times"][edge + 1]),
                         "joint_pair": pair, "original_edge_type": "internal" if pair[0] == pair[1] else "run_boundary",
                         "scores": scores, "R_offdiagonal_counts": {"positive": positive, "negative": negative, "numerical_zero": zero}})
        local["pair_scores_and_summaries_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        folder = destination / record["id"]
        folder.mkdir()
        archive, metadata = folder / "evidence.npz", folder / "edges.json"
        np.savez_compressed(archive, **arrays, delta=np.diff(arrays["projection"], axis=0), top_masks=top_masks)
        save(metadata, {"id": record["id"], "score_order": list(SCORES), "edges": rows,
                        "alias_max_spread": spreads, "reference_contents_read": False})
        local["output_write_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        for path in (archive, metadata):
            files[relative(path)] = digest(path)
        local["output_hash_seconds"] = time.perf_counter() - tick
        local["internal_record_seconds_nested"] = time.perf_counter() - local_start
        costs.append(local)
        index.append({"id": record["id"], "events": len(arrays["times"]), "edges": len(rows),
                      "archive": relative(archive), "metadata": relative(metadata)})
        total_edges += len(rows)
    if len(index) != manifest["counts"]["records"] or total_edges != manifest["counts"]["edges"]:
        raise ValueError("The observation pass omitted original edges")
    tick = time.perf_counter()
    check(study)
    postcheck_seconds = time.perf_counter() - tick
    save(destination / "costs.json", {"records": costs, "precheck_seconds": precheck_seconds,
         "postcheck_seconds": postcheck_seconds, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         "scope": "Record wall includes its phases; pre/post checks include hash I/O. Cached score diagnostic only. External GNU time includes startup and final publication."})
    files[relative(destination / "costs.json")] = digest(destination / "costs.json")
    save(study / "observation_complete.json", {"status": "complete", "counts": manifest["counts"],
         "freeze_sha256": digest(study / "freeze.json"), "records": index, "artifacts": files,
         "reference_contents_read": False, "internal_seconds_before_marker_write": time.perf_counter() - started})
    return manifest["counts"]


def completed_observations(study):
    marker = read_json(study / "observation_complete.json")
    if marker.get("status") != "complete" or marker["reference_contents_read"] is not False or marker["freeze_sha256"] != digest(study / "freeze.json"):
        raise ValueError("A complete frozen acoustic-only score pass is required")
    actual = {relative(p) for p in (study / "observations").rglob("*") if p.is_file()}
    if actual != set(marker["artifacts"]):
        raise ValueError("Observation artifact inventory changed")
    verify_hashes(marker["artifacts"])
    manifest = read_json(study / "manifest.json")
    expected = {r["id"]: r for r in manifest["records"]}
    actual_ids = [r["id"] for r in marker["records"]]
    if (marker["counts"] != manifest["counts"] or len(actual_ids) != len(set(actual_ids))
            or len(actual_ids) != manifest["counts"]["records"] or set(actual_ids) != set(expected)):
        raise ValueError("Incomplete observation coverage")
    for record in marker["records"]:
        events = expected[record["id"]]["event_count"]
        if record["events"] != events or record["edges"] != max(0, events - 1):
            raise ValueError("Observation record event/edge counts differ from the frozen manifest")
        for key, filename in (("archive", "evidence.npz"), ("metadata", "edges.json")):
            path = relative(study / "observations" / record["id"] / filename)
            if record[key] != path or path not in marker["artifacts"]:
                raise ValueError("Observation record does not name its own bound artifacts")
    if any(sum(r[key] for r in marker["records"]) != manifest["counts"][key] for key in ("events", "edges")):
        raise ValueError("Observation index does not sum to the frozen totals")
    return marker


def cell_coverage(reference, start, end, label):
    duration = float(end - start)
    if duration <= 0:
        raise ValueError("Nonpositive event-cell duration")
    supported = sum(max(0.0, min(end, b) - max(start, a)) for a, b, _ in reference)
    target = None if label is None else sum(max(0.0, min(end, b) - max(start, a)) for a, b, c in reference if c == label)
    if supported > duration + 1e-9:
        raise ValueError("Overlapping reference support")
    return {"start": float(start), "end": float(end), "duration_seconds": duration,
            "target_label": label, "target_label_seconds": target,
            "target_label_fraction": target / duration if target is not None else None,
            "scoreable_seconds": supported, "scoreable_fraction": supported / duration}


def edge_targets(annotation, times, path, duration):
    """Reuse all-edge reference assignments; never rematch or select windows."""
    attached = annotation["reference_attachment"]
    reference = attached["normalized_reference"]
    categories = attached["edge_categories"]
    if len(categories) != max(0, len(times) - 1) or any(c not in CATEGORIES for c in categories):
        raise ValueError("Reference categories do not cover the original event grid")
    previous_end = 0.0
    for a, b, label in reference:
        if not np.isfinite([a, b]).all() or a < previous_end or not 0 <= a < b <= duration or label not in LABELS[:24]:
            raise ValueError("Invalid normalized reference intervals")
        previous_end = b
    changes = {}
    for change in attached["reference_changes"]:
        index = change["matched_event_edge_index"]
        if index is None:
            continue
        if index in changes or not 0 <= index < len(categories) or change["matched_event_time"] != float(times[index + 1]) or categories[index] != "matched_reference_change":
            raise ValueError("Saved reference matching disagrees with the event grid")
        changes[index] = change
    structure = geometry(times, path, duration)
    ends = structure["ends"]
    rows = []
    for edge, category in enumerate(categories):
        target, change, labels = None, None, [None, None]
        if category == "matched_reference_change":
            change = changes[edge]
            labels = change["reference_id"][1:]
            if attached["edge_reference_times"][edge] != change["reference_id"][0]:
                raise ValueError("Reference identity timestamp mismatch")
        elif category == "stable_interior":
            labels_at_edge = [label for a, b, label in reference if b - a > .2 and _inside(float(times[edge + 1]), [(a + .1, b - .1)])]
            if len(labels_at_edge) != 1:
                raise ValueError("A saved stable interior lacks a unique supported label")
            labels = labels_at_edge * 2
        if labels[0] is not None:
            target = [LABELS.index(label) for label in labels]
        original_pair = [int(path[edge]), int(path[edge + 1])]
        rows.append({"edge_index": edge, "time": float(times[edge + 1]), "reference_category": category,
            "target_pair": target, "target_labels": labels if target is not None else None,
            "reference_id": change["reference_id"] if change else None,
            "original_labelled_identity_matched": change["original_labelled_identity_matched"] if change else None,
            "original_timing_identity_matched": change["original_timing_identity_matched"] if change else None,
            "joint_pair": original_pair, "joint_labels": [LABELS[i] for i in original_pair],
            "joint_before_matches_target": original_pair[0] == target[0] if target is not None else None,
            "joint_after_matches_target": original_pair[1] == target[1] if target is not None else None,
            "original_edge_type": "internal" if original_pair[0] == original_pair[1] else "run_boundary",
            "before_run_index": int(structure["cell_run_index"][edge]),
            "after_run_index": int(structure["cell_run_index"][edge + 1]),
            "left_cell": cell_coverage(reference, times[edge], ends[edge], labels[0]),
            "right_cell": cell_coverage(reference, times[edge + 1], ends[edge + 1], labels[1])})
    return rows, structure


def compare_scores(row, other):
    q, baseline = row["scores"]["Q"], row["scores"][other]
    known = row["target_pair"] is not None
    return {"best_rank_delta": q["best_rank"] - baseline["best_rank"] if known else None,
            "worst_rank_delta": q["worst_rank"] - baseline["worst_rank"] if known else None,
            "Q_in_top": q["target_in_top"], "other_in_top": baseline["target_in_top"],
            "Q_unique": q["unique_correct"], "other_unique": baseline["unique_correct"],
            "top_size_delta": q["top_size"] - baseline["top_size"],
            "preference_transition": baseline["preference"] + "_to_" + q["preference"]}


def summaries(records, rows):
    groups = {}
    for record in records:
        for scope, group in (("population", record["population"]), ("record", record["id"]), ("source_group", record["source_group"])):
            for edge_type in ("internal", "run_boundary"):
                for category in CATEGORIES:
                    groups.setdefault((scope, record["population"], group, edge_type, category), [])
    for row in rows:
        for scope, group in (("population", row["population"]), ("record", row["id"]), ("source_group", row["source_group"])):
            groups[scope, row["population"], group, row["original_edge_type"], row["reference_category"]].append(row)
    output = []
    for keys, values in sorted(groups.items()):
        known = [r for r in values if r["target_pair"] is not None]
        result = dict(zip(("scope", "population", "group", "original_edge_type", "reference_category"), keys))
        result.update(total=len(values), target_known=len(known), target_missing=len(values) - len(known), scores={}, comparisons={})
        for name in SCORES:
            all_scores = [r["scores"][name] for r in values]
            targets = [r["scores"][name] for r in known]
            top_count = sum(r["target_in_top"] for r in targets)
            unique = sum(r["unique_correct"] for r in targets)
            result["scores"][name] = {"top_set_coverage_count": top_count, "unique_correct_count": unique,
                "ambiguous_correct_count": top_count - unique, "excluded_target_count": len(targets) - top_count,
                "top_set_coverage_fraction": top_count / len(targets) if targets else None,
                "unique_correct_fraction": unique / len(targets) if targets else None,
                "best_rank": quantiles([r["best_rank"] for r in all_scores]),
                "worst_rank": quantiles([r["worst_rank"] for r in all_scores]),
                "top_size": quantiles([r["top_size"] for r in all_scores]),
                "strict_change": sum(r["preference"] == "strict_change" for r in all_scores),
                "strict_stay": sum(r["preference"] == "strict_stay" for r in all_scores),
                "tie": sum(r["preference"] == "tie" for r in all_scores)}
        for other in ("R", "S", "N"):
            all_compared = [r["comparisons"][other] for r in values]
            compared = [r["comparisons"][other] for r in known]
            item = {"best_rank_delta": quantiles([r["best_rank_delta"] for r in all_compared]),
                    "worst_rank_delta": quantiles([r["worst_rank_delta"] for r in all_compared]),
                    "top_size_delta": quantiles([r["top_size_delta"] for r in all_compared]),
                    "preference_transitions": dict(Counter(r["preference_transition"] for r in all_compared))}
            for rank in ("best", "worst"):
                delta = [r[f"{rank}_rank_delta"] for r in compared]
                item.update({f"{rank}_improved": sum(x < 0 for x in delta), f"{rank}_unchanged": sum(x == 0 for x in delta), f"{rank}_worsened": sum(x > 0 for x in delta)})
            for q_value, other_value, label in ((True, False, "Q_only"), (False, True, "other_only"), (True, True, "both"), (False, False, "neither")):
                item[label + "_top"] = sum(r["Q_in_top"] == q_value and r["other_in_top"] == other_value for r in compared)
                item[label + "_unique"] = sum(r["Q_unique"] == q_value and r["other_unique"] == other_value for r in compared)
            result["comparisons"][other] = item
        result["cell_coverage"] = {side: {name: quantiles([r[side][name] for r in values])
            for name in ("target_label_seconds", "target_label_fraction", "scoreable_seconds", "scoreable_fraction")}
            for side in ("left_cell", "right_cell")}
        result["joint_before_matches_target"] = {"correct": sum(r["joint_before_matches_target"] for r in known),
                                                   "wrong": sum(not r["joint_before_matches_target"] for r in known)}
        output.append(result)
    return output


def annotate(study):
    started = time.perf_counter()
    marker = completed_observations(study)  # Must precede any annotation-content read.
    manifest, _ = check(study, annotations=True)
    precheck_seconds = time.perf_counter() - started
    destination = study / "annotations"
    destination.mkdir(exist_ok=False)
    templates = read_json(study / "template_geometry.json")
    observed = {r["id"]: r for r in marker["records"]}
    files, costs, all_rows = {}, [], []
    zero_support = old_action_cases = 0
    for record in manifest["records"]:
        local_start = tick = time.perf_counter()
        source = observed[record["id"]]
        metadata = read_json(ROOT / source["metadata"])
        with np.load(ROOT / source["archive"], allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in ("times", "neural", "projection", "path", "top_masks", "delta")}
        annotation = read_json(ROOT / record["annotation"])
        if any(annotation[k] != record[k] for k in ("id", "population", "source_group")):
            raise ValueError("Annotation record identity changed")
        local = {"id": record["id"], "input_read_seconds": time.perf_counter() - tick}
        tick = time.perf_counter()
        matrices = pair_scores(arrays["neural"], arrays["projection"], templates["squared_norms"])
        rows, structure = edge_targets(annotation, arrays["times"], arrays["path"], record["duration"])
        if len(rows) != len(metadata["edges"]) or not np.array_equal(arrays["delta"], np.diff(arrays["projection"], axis=0)):
            raise ValueError("Saved observations changed event geometry")
        for i, row in enumerate(rows):
            original = metadata["edges"][i]
            if any(original[key] != row[key] for key in ("edge_index", "time", "joint_pair", "original_edge_type")):
                raise ValueError("Reference attachment changed a score observation")
            row.update(id=record["id"], population=record["population"], source_group=record["source_group"], scores={})
            for j, name in enumerate(SCORES):
                observable, top = score_summary(matrices[name][i])
                if not np.array_equal(top, arrays["top_masks"][j, i]) or any(observable[k] != original["scores"][name][k] for k in observable):
                    raise ValueError("Reference attachment changed pair scores or top sets")
                row["scores"][name] = {**original["scores"][name], **rank_pair(matrices[name][i], row["target_pair"])}
            row["R_offdiagonal_counts"] = original["R_offdiagonal_counts"]
            row["comparisons"] = {other: compare_scores(row, other) for other in ("R", "S", "N")}
        action_groups = defaultdict(list)
        retained = ("method", "run_index", "a", "b", "c", "operation", "correct_seconds_delta", "stable_switches_delta",
                    "labelled_matches_delta", "timing_matches_delta", "labelled_identities_preserved", "timing_identities_preserved",
                    "labelled_trace", "timing_trace")
        for action in annotation["old_isolated_actions"]:
            action_groups[action["run_index"]].append({k: action[k] for k in retained if k in action})
        zero_support += int(annotation["reference_attachment"]["zero_reference_support"])
        old_action_cases += len(action_groups)
        all_rows.extend(rows)
        local["reference_attachment_and_rank_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        path = destination / "records" / f"{record['id']}.json"
        save(path, {"id": record["id"], "population": record["population"], "source_group": record["source_group"],
             "edges": rows, "runs": structure["runs"], "old_action_cases": dict(action_groups),
             "zero_reference_support": annotation["reference_attachment"]["zero_reference_support"],
             "annotation_source": record["annotation"], "annotation_sha256": record["annotation_sha256"]})
        local["output_write_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        files[relative(path)] = digest(path)
        local["output_hash_seconds"] = time.perf_counter() - tick
        local["internal_record_seconds_nested"] = time.perf_counter() - local_start
        costs.append(local)
    if len(all_rows) != manifest["counts"]["edges"] or zero_support != manifest["zero_support_records"] or old_action_cases != manifest["expected_old_action_cases"]:
        raise ValueError("Annotation omitted edges, zero-support records or old action cases")
    tick = time.perf_counter()
    summary = summaries(manifest["records"], all_rows)
    summary_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    save(destination / "summaries.json", summary)
    summary_write_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    files[relative(destination / "summaries.json")] = digest(destination / "summaries.json")
    summary_hash_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    completed_observations(study)
    check(study, annotations=True)
    postcheck_seconds = time.perf_counter() - tick
    save(destination / "costs.json", {"records": costs, "precheck_seconds": precheck_seconds, "postcheck_seconds": postcheck_seconds,
         "summary_seconds": summary_seconds, "summary_write_seconds": summary_write_seconds,
         "summary_hash_seconds": summary_hash_seconds, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         "scope": "Record wall contains its phases. Pre/post validation includes hash I/O; GNU time includes startup and final publication. No new prediction, model inference or acoustic extraction."})
    files[relative(destination / "costs.json")] = digest(destination / "costs.json")
    counts = {**manifest["counts"], "target_known": sum(r["target_pair"] is not None for r in all_rows),
              "target_missing": sum(r["target_pair"] is None for r in all_rows), "zero_support_records": zero_support,
              "old_action_cases": old_action_cases}
    save(study / "annotation_complete.json", {"status": "complete", "counts": counts, "artifacts": files,
         "freeze_sha256": digest(study / "freeze.json"), "observation_complete_sha256": digest(study / "observation_complete.json"),
         "internal_seconds_before_marker_write": time.perf_counter() - started,
         "scope": "All four fixed pair-score explanations; no selected decoder or edited path."})
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "observe", "annotate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--anchor", type=Path, default=ANCHOR)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.stage == "prepare":
        result = prepare(study, args.anchor.resolve())
    elif args.stage == "check":
        manifest, _ = check(study)
        result = {"status": "passed", "counts": manifest["counts"]}
    else:
        result = globals()[args.stage](study)
    print(json.dumps(clean(result), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
