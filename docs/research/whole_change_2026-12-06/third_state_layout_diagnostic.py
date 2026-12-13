"""Compare historical run evidence under C and layout-preserving array copies."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.whole_decode import anchored_excursion_path

MANIFEST = ROOT / "results/whole_change/third_state_exposed/manifest.json"
OUTPUT = ROOT / "results/whole_change/third_state_layout_diagnostic.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(previous, current, path):
    result = {"exact": previous == current, "run_mean_fields_changed": 0,
              "run_mean_elements_changed": 0, "run_mean_max_absolute_difference": 0.0,
              "run_mean_worst": None, "margin_fields_changed": 0,
              "margin_max_absolute_difference": 0.0, "other_run_fields_changed": [],
              "other_aba_fields_changed": [], "top1_changes": 0, "predicate_changes": 0,
              "eligible_list_equal": previous["selected_run_indices"] == current["selected_run_indices"]}
    if len(previous["runs"]) != len(current["runs"]) or len(previous["aba_rows"]) != len(current["aba_rows"]):
        raise AssertionError("Original run or ABA counts changed")
    for index, (old, new) in enumerate(zip(previous["runs"], current["runs"])):
        result["top1_changes"] += old["projection_top1_state"] != new["projection_top1_state"]
        for key in old:
            if old[key] == new[key]:
                continue
            if key != "projection_mean":
                result["other_run_fields_changed"].append([index, key])
                continue
            differences = np.abs(np.asarray(old[key]) - new[key])
            position = int(differences.argmax())
            result["run_mean_fields_changed"] += 1
            result["run_mean_elements_changed"] += int(np.count_nonzero(differences))
            if differences[position] > result["run_mean_max_absolute_difference"]:
                result["run_mean_max_absolute_difference"] = float(differences[position])
                result["run_mean_worst"] = {"run_index": index, "class_index": position,
                                            "saved": old[key][position], "rebuilt": new[key][position]}
    for index, (old, new) in enumerate(zip(previous["aba_rows"], current["aba_rows"])):
        result["predicate_changes"] += any(old[k] != new[k] for k in ("anchors_agree", "inner_below_both", "selected"))
        for key in old:
            if old[key] == new[key]:
                continue
            if key not in ("left_margin", "middle_margin", "right_margin"):
                result["other_aba_fields_changed"].append([index, key])
            else:
                result["margin_fields_changed"] += 1
                result["margin_max_absolute_difference"] = max(result["margin_max_absolute_difference"], abs(old[key] - new[key]))
    expected = np.asarray(previous["original_path"]).copy()
    for index in previous["selected_run_indices"]:
        run = previous["runs"][index]
        expected[run["event_start"]:run["event_end_exclusive"]] = previous["runs"][index - 1]["state"]
    result["historical_anchored_path_equal"] = bool(np.array_equal(expected, path))
    return result


def main():
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in
              (Path(__file__), MANIFEST, ROOT / "chordrec/whole_decode.py", ROOT / "chordrec/model.py")}
    records = []
    for record in json.loads(MANIFEST.read_text())["records"]:
        archive, previous_path = ROOT / record["arrays"], ROOT / record["previous_evidence"]
        inputs[str(archive.relative_to(ROOT))] = digest(archive)
        inputs[str(previous_path.relative_to(ROOT))] = digest(previous_path)
        with np.load(archive, allow_pickle=False) as data:
            arrays = {key: data[key] for key in ("times", "neural", "projection")}
        previous = json.loads(previous_path.read_text())
        row = {"id": record["id"], "population": record["population"], "arrays": {}, "comparisons": {}}
        for key, array in arrays.items():
            row["arrays"][key] = {"dtype": str(array.dtype), "shape": list(array.shape), "strides": list(array.strides),
                                  "C_contiguous": bool(array.flags.c_contiguous), "F_contiguous": bool(array.flags.f_contiguous)}
        for order in ("C", "K"):
            copied = {key: value.copy(order=order) for key, value in arrays.items()}
            path, rebuilt = anchored_excursion_path(copied["times"], copied["neural"], copied["projection"], record["duration"])
            row["comparisons"][order] = compare(previous, rebuilt, path)
        records.append(row)
    summary = []
    for group in ("previous784", "idmt128"):
        rows = [r for r in records if (r["population"] == "idmt_128_exposed") == (group == "idmt128")]
        for order in ("C", "K"):
            comparisons = [r["comparisons"][order] for r in rows]
            summary.append({"group": group, "copy_order": order, "files": len(rows),
                "exact_files": sum(r["exact"] for r in comparisons),
                **{key: sum(r[key] for r in comparisons) for key in
                   ("run_mean_fields_changed", "run_mean_elements_changed", "margin_fields_changed", "top1_changes", "predicate_changes")},
                **{key: max(r[key] for r in comparisons) for key in
                   ("run_mean_max_absolute_difference", "margin_max_absolute_difference")},
                "all_eligible_lists_equal": all(r["eligible_list_equal"] for r in comparisons),
                "all_historical_paths_equal": all(r["historical_anchored_path_equal"] for r in comparisons),
                "other_field_changes": sum(len(r["other_run_fields_changed"]) + len(r["other_aba_fields_changed"]) for r in comparisons)})
    document = {"scope": "Numerical reconstruction of the old anchored decoder only. No new third-state path, reference scoring or metric was computed.",
        "numpy_version": np.__version__, "python": sys.version, "input_sha256": inputs,
        "summary": summary, "records": records}
    with OUTPUT.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
