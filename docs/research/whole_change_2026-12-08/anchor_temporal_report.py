"""Attach references after the completed acoustic pass; make fixed summaries."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import resource
import time
import numpy as np

from anchor_temporal import (ROOT, REPRESENTATIONS, VIEWS, SYNC, check, digest, geometry,
                            paired_spearman, quantiles, relative, require_acoustic_complete, save)


REFERENCE_CATEGORIES = ("matched_reference_change", "stable_interior", "unmatched_nonstable", "outside_reference")


def attach_reference(times, structure, reference, duration, original_metrics=None):
    """Match the entire event grid independently of acoustic support or labels."""
    from chordrec.regions import merge
    from chordrec.strum_metrics import _chord_reference, _events, _inside, _change_scores
    reference = _chord_reference(reference, duration)
    spans = merge([(a, b) for a, b, _ in reference])
    events = _events(reference)
    edges = np.asarray(times, float)[1:]
    timing = _change_scores(events, [(float(t), None, None) for t in edges], spans, .1, False)
    matched = {p["prediction_time"]: p["reference_time"] for p in timing["pairs"]}
    reverse = {p["reference_time"]: p["prediction_time"] for p in timing["pairs"]}
    edge_indices = {float(t): i for i, t in enumerate(edges)}
    labelled_ids = ({(p["reference_time"], p["before"], p["after"])
                     for p in original_metrics["change_pairs"]} if original_metrics is not None else None)
    timing_ids = ({p["reference_time"] for p in original_metrics["boundary_pairs"]}
                  if original_metrics is not None else None)
    stable = [(a + .1, b - .1) for a, b, _ in reference if b - a > .2]
    categories = ["matched_reference_change" if t in matched else "stable_interior" if _inside(t, stable)
                  else "unmatched_nonstable" if _inside(t, spans) else "outside_reference" for t in edges]
    changes = []
    for index, (t, before, after) in enumerate(events):
        inside = [r["run_index"] for r in structure["runs"] if r["start"] < t < r["end"]]
        edge_index = edge_indices.get(reverse.get(t))
        edge_type = None if edge_index is None else (
            "internal" if structure["cell_run_index"][edge_index] == structure["cell_run_index"][edge_index + 1]
            else "run_boundary")
        changes.append({"reference_id": [t, before, after], "reference_index": index,
                        "inside_unchanged_run": inside[0] if inside else None,
                        "matched_event_time": reverse.get(t), "matched": t in reverse,
                        "matched_event_edge_index": edge_index, "matched_event_edge_type": edge_type,
                        "original_labelled_identity_matched": (t, before, after) in labelled_ids if labelled_ids is not None else None,
                        "original_timing_identity_matched": t in timing_ids if timing_ids is not None else None})
    return {"normalized_reference": reference, "scoreable_seconds": sum(b - a for a, b, _ in reference),
            "zero_reference_support": not reference, "edge_categories": categories,
            "edge_reference_times": [matched.get(float(t)) for t in edges],
            "timing_all_event_edges": timing, "reference_changes": changes,
            "unmatched_reference_changes": [r["reference_id"] for r in changes if not r["matched"]],
            "inside_run_scope": "Geometric location only; ordinary timing error also places matched changes inside a run. Use the original identity flags and matched edge type to distinguish missed changes."}


def edge_rows(record, acoustic, attached):
    """Own-grid distributions preserve geometry and both cells' coverage."""
    if not acoustic["own_grid"] or acoustic["grid_id"] != acoustic["measured_audio_id"]:
        raise ValueError("Population distributions are defined on own grids only")
    output = []
    for key, signal in acoustic["signals"].items():
        representation, view = key.split("_")
        coverage = acoustic["coverage"][key]
        for i, t in enumerate(acoustic["edge_times"]):
            left, right = coverage[i], coverage[i + 1]
            output.append({"id": record["id"], "population": record["population"], "source_group": record["source_group"],
                "representation": representation, "view": view, "edge_index": i, "time": t,
                "original_edge_type": "run_boundary" if acoustic["edge_run_boundary"][i] else "internal",
                "reference_category": attached["edge_categories"][i], "reference_time": attached["edge_reference_times"][i],
                "distance": signal["distance"][i], "rank": signal["rank"][i], "reason": signal["reason"][i],
                "left_support_fraction": left["retained_fraction"], "right_support_fraction": right["retained_fraction"],
                "left_zero_frame_fraction": left["zero_frame_weight_fraction"], "right_zero_frame_fraction": right["zero_frame_weight_fraction"],
                "left_crossing_fraction": left["nominal_crossing_weight_fraction"], "right_crossing_fraction": right["nominal_crossing_weight_fraction"],
                "crossing_support": left["nominal_crossing_weight_fraction"] > 0 or right["nominal_crossing_weight_fraction"] > 0})
    return output


def distribution_summaries(records, rows):
    """Fixed own-grid cross-tabs, retaining every zero denominator."""
    groups = {}
    for record in records:
        for scope, group in (("population", record["population"]), ("record", record["id"]), ("source_group", record["source_group"])):
            for representation in REPRESENTATIONS:
                for view in VIEWS:
                    for edge_type in ("run_boundary", "internal"):
                        for category in REFERENCE_CATEGORIES:
                            groups.setdefault((scope, record["population"], group, representation, view, edge_type, category), [])
    for row in rows:
        for scope, group in (("population", row["population"]), ("record", row["id"]), ("source_group", row["source_group"])):
            groups[(scope, row["population"], group, row["representation"], row["view"], row["original_edge_type"], row["reference_category"])].append(row)
    output = []
    for keys, values in sorted(groups.items()):
        item = dict(zip(("scope", "population", "group", "representation", "view", "original_edge_type", "reference_category"), keys))
        item.update(total=len(values), crossing_support_count=sum(r["crossing_support"] for r in values),
                    distance=quantiles([r["distance"] for r in values]), rank=quantiles([r["rank"] for r in values]),
                    missing_reasons=dict(Counter(r["reason"] for r in values if r["reason"] is not None)))
        for name in ("left_support_fraction", "right_support_fraction", "left_zero_frame_fraction", "right_zero_frame_fraction"):
            item[name] = quantiles([r[name] for r in values])
        output.append(item)
    return output


def annotate(study):
    started = time.perf_counter()
    # Ordering is deliberate: neither reference contents nor prior outcomes may
    # be loaded until the full, hashed acoustic pass is verified.
    acoustic_manifest = require_acoustic_complete(study)
    manifest, frozen = check(study, evaluation=True)
    validation_seconds = time.perf_counter() - started
    destination = study / "annotations"
    destination.mkdir(exist_ok=False)
    from chordrec.run import read_intervals
    from episode_diagnostic import classify
    evaluations = {r["id"]: r for r in manifest["evaluation_records"]}
    grids = {(r["grid_id"], r["measured_audio_id"]): r for r in acoustic_manifest["grids"]}
    global_rows, rows, paired, artifacts, record_costs = {}, [], [], {}, []
    run_count = aba_count = zero_support_records = 0
    attachment_seconds = output_seconds = hashing_seconds = 0.0
    for record in manifest["records"]:
        tick = time.perf_counter()
        ident, evaluation = record["id"], evaluations[record["id"]]
        own = json.loads((ROOT / grids[ident, ident]["metadata"]).read_text())
        with np.load(ROOT / record["grid"], allow_pickle=False) as arrays:
            times, path = arrays["times"], arrays["path"]
        structure = geometry(times, path, record["duration"])
        metrics = json.loads((ROOT / evaluation["old_metrics"]).read_text())
        attached = attach_reference(times, structure, read_intervals(ROOT / evaluation["reference"]),
                                    record["duration"], metrics["joint_model"])
        actions = json.loads((ROOT / evaluation["old_isolated_actions"]).read_text())
        observables = json.loads((ROOT / evaluation["old_observables"]).read_text())
        global_path = evaluation["old_global_rows"]
        if global_path not in global_rows:
            index = defaultdict(list)
            for row in json.loads((ROOT / global_path).read_text()):
                index[row["id"]].append(row)
            global_rows[global_path] = index
        episodes = []
        for aba in structure["abas"]:
            item = {**aba, **classify({**aba, "before": aba["a"], "after": aba["b"], "is_aba": True},
                                     metrics["joint_model"], attached["normalized_reference"])}
            item["start_reference_category"] = attached["edge_categories"][aba["start_edge"]]
            item["end_reference_category"] = attached["edge_categories"][aba["end_edge"]]
            episodes.append(item)
        run_rows = []
        for run in own["runs"]:
            item = dict(run)
            for which in ("start", "end"):
                index = run[f"{which}_edge"]
                item[f"{which}_reference_category"] = attached["edge_categories"][index] if index is not None else None
                item[f"{which}_reference_time"] = attached["edge_reference_times"][index] if index is not None else None
            item["internal_reference_changes"] = [r for r in attached["reference_changes"] if r["inside_unchanged_run"] == run["run_index"]]
            run_rows.append(item)
        local_rows = edge_rows(record, own, attached)
        rows.extend(local_rows)
        run_count += len(run_rows)
        aba_count += len(episodes)
        zero_support_records += int(attached["zero_reference_support"])
        paired_rows = []
        if record["counterpart_id"]:
            other = json.loads((ROOT / grids[ident, record["counterpart_id"]]["metadata"]).read_text())
            if own["edge_times"] != other["edge_times"]:
                raise ValueError("Paired comparison changed source-grid edge times")
            for key in own["signals"]:
                representation, view = key.split("_")
                paired_rows.append({"population": record["population"], "source_group": record["source_group"],
                    "grid_id": ident, "first_audio_id": ident, "second_audio_id": record["counterpart_id"],
                    "representation": representation, "view": view, "synchronization": SYNC,
                    **paired_spearman(own["signals"][key]["rank"], other["signals"][key]["rank"])})
        paired.extend(paired_rows)
        local = {"id": ident, "population": record["population"], "source_group": record["source_group"],
                 "reference_attachment": attached, "runs": run_rows, "abas": episodes, "own_edges": local_rows,
                 "old_isolated_actions": actions, "old_observables": observables,
                 "old_method_metrics_and_identity_traces": global_rows[global_path][ident],
                 "old_aba_diagnostics": json.loads((ROOT / evaluation["old_aba_diagnostics"]).read_text()) if evaluation["old_aba_diagnostics"] else None,
                 "paired_source_grid_correlations": paired_rows}
        elapsed = time.perf_counter() - tick
        attachment_seconds += elapsed
        target = destination / "records" / f"{ident}.json"
        tick = time.perf_counter()
        save(target, local)
        output_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[relative(target)] = digest(target)
        hashing_seconds += time.perf_counter() - tick
        record_costs.append({"id": ident, "reference_attachment_and_pairing_seconds": elapsed})
    tick = time.perf_counter()
    summary = distribution_summaries(manifest["records"], rows)
    summary_seconds = time.perf_counter() - tick
    if len(rows) != manifest["counts"]["own_edges"] * 4 or len(paired) != sum(bool(r["counterpart_id"]) for r in manifest["records"]) * 4:
        raise ValueError("Incomplete fixed annotation summaries")
    if run_count != manifest["counts"]["runs"] or aba_count != manifest["counts"]["abas"]:
        raise ValueError("Annotation omitted an original run or excursion")
    by_performance = defaultdict(list)
    for row in paired:
        by_performance[row["source_group"]].append(row)
    for name, content in (("distribution_summaries.json", summary), ("paired_correlations.json", paired),
                          ("paired_by_performance.json", dict(by_performance))):
        tick = time.perf_counter()
        save(destination / name, content)
        output_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[relative(destination / name)] = digest(destination / name)
        hashing_seconds += time.perf_counter() - tick
    counts = {"records": len(manifest["records"]), "own_edges": len(rows) // 4, "edge_signal_rows": len(rows),
              "paired_source_grid_signal_rows": len(paired), "paired_performances": len(by_performance),
              "original_runs": run_count, "original_abas": aba_count, "zero_support_records": zero_support_records}
    tick = time.perf_counter()
    require_acoustic_complete(study)
    check(study, evaluation=True)
    post_validation_seconds = time.perf_counter() - tick
    save(destination / "costs.json", {"pre_validation_hash_io_seconds": validation_seconds,
        "post_validation_hash_io_seconds": post_validation_seconds,
        "reference_attachment_and_pairing_seconds": attachment_seconds, "records": record_costs,
        "summary_seconds": summary_seconds, "output_write_seconds": output_seconds,
        "output_hash_seconds": hashing_seconds, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "scope": "Nonoverlapping phases, except per-record attachment times nested in the attachment total. Both validation passes include hash I/O. Final cost-file writing/hashing and completion publication are outside phase sums; the marker includes their earlier parts and external GNU time covers the whole command. These are diagnostic costs, not method runtimes."})
    artifacts[relative(destination / "costs.json")] = digest(destination / "costs.json")
    save(study / "annotation_complete.json", {"status": "complete", "counts": counts,
         "freeze_sha256": digest(study / "freeze.json"), "artifacts": artifacts,
         "acoustic_manifest_sha256": digest(study / "acoustic_manifest.json"),
         "internal_seconds_before_marker_write": time.perf_counter() - started,
         "interpretation": "Descriptive diagnostic on exposed material; no new predictions, selectors, thresholds or annotation corrections."})
    return counts

