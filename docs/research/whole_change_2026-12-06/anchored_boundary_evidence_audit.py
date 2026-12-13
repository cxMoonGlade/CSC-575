"""Trace saved boundary losses and all selected centres; do not run a decoder."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/whole_change/anchored_boundary_evidence_audit.json"
sys.path.insert(0, str(ROOT))
from chordrec.run import read_intervals
from chordrec.strum_metrics import _chord_reference, _events


def main():
    inputs = {}

    def remember(path):
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def read(path):
        return json.loads(remember(path).read_text())

    remember(Path(__file__))
    exposed = read(ROOT / "results/whole_change/anchored_exposed/per_recording.json")
    frozen = read(HERE / "anchored_exposed_freeze.json")
    source = {(r["population"], r["id"]): ROOT / r["folder"] for r in frozen["records"]}
    idmt_root = ROOT / "results/whole_change/anchored_idmt/evaluation"
    idmt_rows = read(idmt_root / "per_record.json")
    idmt_index = {(r["id"], r["method"]): r for r in idmt_rows}
    idmt_checks = read(idmt_root / "checks.json")
    pools = {
        "klangio_40_exposed": [(r, r["original"], r["edited"]) for r in exposed
                               if r["population"] != "constructed_exposed"],
        "constructed_704_exposed": [(r, r["original"], r["edited"]) for r in exposed
                                    if r["population"] == "constructed_exposed"],
        "idmt_128_exposed": [(r, idmt_index[r["id"], "joint_model"],
                               idmt_index[r["id"], "anchored_excursion"]) for r in idmt_checks],
    }
    selected_rows, summary = [], []
    for pool, records in pools.items():
        total = {"pool": pool, "files": len(records), "selected_centres": 0,
                 "boundary_matches_original": sum(a["boundary_matches"] for _, a, _ in records),
                 "boundary_matches_edited": sum(b["boundary_matches"] for _, _, b in records),
                 "boundary_reference_count": sum(a["boundary_reference_count"] for _, a, _ in records),
                 "lost_reference_identities": [], "new_reference_identities": [],
                 "reference_identities_with_reassigned_prediction": []}
        for identity, original, edited in records:
            old = {p["reference_time"]: p for p in original["boundary_pairs"]}
            new = {p["reference_time"]: p for p in edited["boundary_pairs"]}
            lost, gained = old.keys() - new.keys(), new.keys() - old.keys()
            total["lost_reference_identities"].extend(
                {"id": identity["id"], **old[t]} for t in sorted(lost))
            total["new_reference_identities"].extend(
                {"id": identity["id"], **new[t]} for t in sorted(gained))
            total["reference_identities_with_reassigned_prediction"].extend(
                {"id": identity["id"], **old[t], "new_prediction_time": new[t]["prediction_time"]}
                for t in sorted(old.keys() & new.keys())
                if old[t]["prediction_time"] != new[t]["prediction_time"])
            count = identity.get("selected_excursions", identity.get("selected_centres"))
            if not count:
                if original["boundary_pairs"] != edited["boundary_pairs"]:
                    raise AssertionError("Unedited file has different boundary matching")
                continue
            if pool == "idmt_128_exposed":
                folder = idmt_root / "predictions" / identity["id"]
                evidence = read(folder / "observables_before_reference.json")
                reference_path = folder / "reference.csv"
            else:
                folder = ROOT / "results/whole_change/anchored_exposed" / identity["population"] / identity["id"]
                evidence = read(folder / "evidence.json")
                reference_path = source[identity["population"], identity["id"]] / "reference.csv"
            reference = _chord_reference(read_intervals(remember(reference_path)), original["duration_seconds"])
            reference_events = {time: (before, after) for time, before, after in _events(reference)}
            labels = evidence["chord_labels"]
            selected = [r for r in evidence["aba_rows"] if r["selected"]]
            if len(selected) != count:
                raise AssertionError("Saved selected-centre counts disagree")
            selected_deleted_times = set()
            for row in selected:
                left, middle, right = [evidence["runs"][row[k]] for k in
                                       ("left_run_index", "run_index", "right_run_index")]
                order = sorted(range(len(labels)), key=lambda i: (-middle["projection_mean"][i], i))
                top = order[0]
                a, b = row["a_state"], row["b_state"]
                start, end = middle["start"], middle["end"]
                selected_deleted_times.update((start, end))
                deleted_pairs = [p for p in original["boundary_pairs"]
                                 if p["prediction_time"] in (start, end)]
                overlaps = [{"start": x, "end": y, "label": label,
                             "overlap_seconds": min(y, end) - max(x, start)}
                            for x, y, label in reference if min(y, end) > max(x, start)]
                selected_rows.append({"pool": pool, "id": identity["id"],
                    "run_index": row["run_index"], "a": row["a"], "b": row["b"],
                    "start": start, "end": end, "predicate": row,
                    "left_run": left, "middle_run": middle, "right_run": right,
                    "middle_projection_ranking": [{"rank": rank + 1, "label": labels[state],
                        "score": middle["projection_mean"][state]} for rank, state in enumerate(order)],
                    "middle_top1_relation": "A" if top == a else "B" if top == b else "third_label",
                    "a_rank": order.index(a) + 1, "b_rank": order.index(b) + 1,
                    "reference_overlap": overlaps,
                    "isolated_correct_seconds_delta_from_reference_overlap":
                        sum(r["overlap_seconds"] for r in overlaps if r["label"] == labels[a])
                        - sum(r["overlap_seconds"] for r in overlaps if r["label"] == labels[b]),
                    "deleted_originally_matched_boundary_pairs": [
                        {**p, "reference_before": reference_events[p["reference_time"]][0],
                         "reference_after": reference_events[p["reference_time"]][1],
                         "reference_identity_lost": p["reference_time"] in lost}
                        for p in deleted_pairs]})
            for time in lost:
                if old[time]["prediction_time"] not in selected_deleted_times:
                    raise AssertionError("A lost reference match was not traced to a deleted edge")
            total["selected_centres"] += count
        local = [r for r in selected_rows if r["pool"] == pool]
        total["middle_top1_relations"] = dict(Counter(r["middle_top1_relation"] for r in local))
        total["selected_centres_with_boundary_identity_loss"] = sum(
            any(p["reference_identity_lost"] for p in r["deleted_originally_matched_boundary_pairs"])
            for r in local)
        summary.append(total)
    document = {"scope": "Post-evaluation trace of all 26 selected original centres. No decoder, inference, new selector or alternative metric threshold was run.",
                "matching_policy": "Reuse saved timing-only one-to-one matches at the inherited 100-ms tolerance; preserve reference identity separately from predicted-edge reassignment.",
                "interpretation": "A third-label maximum is descriptive evidence only. Its presence is not established as a sufficient or necessary decision rule; known reference limitations remain.",
                "input_sha256": inputs, "summary": summary, "selected_centres": selected_rows}
    with OUTPUT.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps([{k: v for k, v in row.items() if not isinstance(v, list)} for row in summary], indent=2))


if __name__ == "__main__":
    main()
