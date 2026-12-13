"""Audit frozen seventh-study artifacts without rescoring or changing choices."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
FIELDS = (
    "scoreable_seconds", "correct_seconds", "root_error_seconds",
    "quality_error_seconds", "chord_to_n_seconds", "quality_margin_sum",
    "competitor_margin_sum", "negative_quality_margin_seconds",
    "top_tie_seconds", "reference_in_maximizers_seconds",
)
MODES = ("triad", "pooled")
DECODERS = ("raw", "shared", "calibrated")
REGIONS = ("all", "interior")
INTS = {"bank", "seed", "tonic", "register"}
FLOATS = {"third", "seventh", "penalty", *FIELDS}
RATE_FIELDS = {
    "chord_accuracy": "correct_seconds",
    "root_error_rate": "root_error_seconds",
    "quality_error_rate": "quality_error_seconds",
    "mean_quality_margin": "quality_margin_sum",
    "mean_competitor_margin": "competitor_margin_sum",
}
FLOATS.update(RATE_FIELDS)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [{key: int(value) if key in INTS else float(value) if key in FLOATS else value
             for key, value in row.items()} for row in rows]


def close(left, right):
    return bool(np.allclose(left, right, rtol=1e-10, atol=1e-8))


def summarize(rows, keys):
    """Rebuild sums directly from the saved duration components."""
    totals = defaultdict(lambda: np.zeros(len(FIELDS), dtype=float))
    for row in rows:
        totals[tuple(row[key] for key in keys)] += [row[field] for field in FIELDS]
    return {key: dict(zip(FIELDS, values)) for key, values in totals.items()}


def metric(rows, field):
    return sum(row[field] for row in rows) / sum(row["scoreable_seconds"] for row in rows)


def comparison(rows):
    """Return calibrated rates by mode and pooled-minus-triad changes."""
    result = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode and row["decoder"] == "calibrated"]
        result[mode] = {
            "scoreable_seconds": sum(row["scoreable_seconds"] for row in selected),
            "chord_accuracy": metric(selected, "correct_seconds"),
            "root_error_rate": metric(selected, "root_error_seconds"),
            "quality_error_rate": metric(selected, "quality_error_seconds"),
        }
    result["delta_percentage_points"] = {
        key: 100 * (result["pooled"][key] - result["triad"][key])
        for key in ("chord_accuracy", "root_error_rate", "quality_error_rate")
    }
    return result


def audit(study):
    if not (study / "completed.json").exists():
        raise RuntimeError("Confirmation has not completed; no outcomes were audited")
    checks, hashed = {}, {}

    def check(name, condition):
        checks[name] = bool(condition)

    def check_hash(name, path, expected):
        actual = digest(path)
        hashed[name] = actual
        check(name, actual == expected)

    protocol = read_json(study / "protocol.json")
    selection = read_json(study / "selection.json")
    started = read_json(study / "confirmation_started.json")
    completed = read_json(study / "completed.json")
    design = read_json(study / "design.json")
    manifest = read_json(study / "manifest.json")
    old = ROOT / "results/controlled_study"
    old_protocol = read_json(old / "protocol.json")
    old_manifest = read_json(old / "manifest.json")
    old_design = read_json(old / "design.json")

    for name, expected in protocol["sources"].items():
        check_hash("source:" + name, ROOT / name, expected)
        check_hash("snapshot:" + name, study / "source_snapshot" / name, expected)
    for name, expected in protocol["inputs"].items():
        check_hash("input:" + name, study / name, expected)
    check_hash("original_protocol", old / "protocol.json", protocol["original_protocol_sha256"])
    check_hash("original_manifest", old / "manifest.json", old_protocol["manifest_sha256"])
    check_hash("original_configuration", old / "configuration.json", old_protocol["configuration_sha256"])
    check("original_design", hashlib.sha256(json.dumps(old_design, sort_keys=True).encode()).hexdigest()
          == old_protocol["design_sha256"])
    check_hash("selection_protocol", study / "protocol.json", selection["protocol_sha256"])
    for name, expected in selection["inputs"].items():
        check_hash("development:" + name, study / name, expected)
    for label, record in (("started", started), ("completed", completed)):
        check_hash(label + "_selection", study / "selection.json", record["selection_sha256"])
    check_hash("completed_protocol", study / "protocol.json", completed["protocol_sha256"])
    check_hash("completed_results", study / "per_sequence.csv", completed["results_sha256"])
    timestamps = [datetime.fromisoformat(item) for item in (
        protocol["frozen_at_utc"], selection["frozen_at_utc"],
        started["started_at_utc"], completed["completed_at_utc"],
    )]
    check("chronology", timestamps == sorted(timestamps))

    expected_counts = {"primary": 1728, "stress": 1152, "sixth": 288}
    check("manifest_counts", dict(Counter(row["dataset"] for row in manifest)) == expected_counts)
    check("protocol_counts", protocol["counts"] == expected_counts)
    index = {row["sequence"]: row for row in manifest}
    check("manifest_unique", len(index) == len(manifest) == 3168)
    check("new_seed_disjoint", not {r["seed"] for r in manifest} & {r["seed"] for r in old_manifest})
    check("new_bank_disjoint", not {r["bank"] for r in manifest} & {r["bank"] for r in old_manifest})
    check("confirmation_only", {r["split"] for r in manifest} == {"confirmation"})
    for dataset, banks, thirds, extensions, voicings in (
        ("primary", range(6, 10), (1., .5, .25), (0., 1.), ("root",)),
        ("stress", range(10, 12), (.125, .75), (.5, 1.5), ("root", "raised_root")),
        ("sixth", range(10, 12), (1.,), (1.,), ("root", "raised_root")),
    ):
        fields = ("bank", "tonic", "register", "timbre", "third", "seventh", "voicing")
        expected = set(itertools.product(banks, range(12), (36, 48, 60), ("sine", "harmonic"),
                                         thirds, extensions, voicings))
        actual = [tuple(row[key] for key in fields) for row in manifest if row["dataset"] == dataset]
        check(dataset + "_factorial", len(actual) == len(expected) and set(actual) == expected)
    check("new_seeds", all(r["seed"] == 2026120304 + r["bank"] for r in manifest))

    development = read_csv(study / "development_per_sequence.csv")
    candidates = read_csv(study / "development_candidates.csv")
    dev_ids = {row["sequence"] for row in old_manifest if row["bank"] in (0, 1)}
    check("development_sources", len(dev_ids) == 864 and {r["sequence"] for r in development} == dev_ids)
    dev_keys = [(r["sequence"], r["mode"], r["penalty"]) for r in development]
    expected_dev = set(itertools.product(dev_ids, MODES, design["penalties"]))
    check("development_grid", len(dev_keys) == len(expected_dev) and set(dev_keys) == expected_dev)
    check("development_durations", all(close(r["scoreable_seconds"], 8.) and
          -1e-8 <= r["correct_seconds"] <= 8. + 1e-8 for r in development))
    dev_totals = defaultdict(lambda: np.zeros(2))
    for row in development:
        dev_totals[row["mode"], row["penalty"]] += [row["correct_seconds"], row["scoreable_seconds"]]
    candidate_keys = [(r["mode"], r["penalty"]) for r in candidates]
    check("candidate_grid", len(candidate_keys) == len(dev_totals) and set(candidate_keys) == set(dev_totals))
    check("candidate_reaggregation", all(close([r["correct_seconds"], r["scoreable_seconds"]],
          dev_totals[r["mode"], r["penalty"]]) for r in candidates))
    check("selection_candidate_copy", selection["candidates"] == candidates)
    selected = {}
    for mode in MODES:
        group = [r for r in candidates if r["mode"] == mode]
        best = max(r["correct_seconds"] / r["scoreable_seconds"] for r in group)
        selected[mode] = min(r["penalty"] for r in group
                             if best - r["correct_seconds"] / r["scoreable_seconds"] <= 1e-12)
    check("selected_penalties", selected == selection["penalties"])
    check("triad_penalty_reproduction", selected["triad"] == .25)

    rows = read_csv(study / "per_sequence.csv")
    row_fields = ("sequence", "mode", "decoder", "reference_quality", "region")
    row_keys = [tuple(row[key] for key in row_fields) for row in rows]
    expected_keys = {
        (record["sequence"], mode, decoder, quality, region)
        for record in manifest for mode in MODES for decoder in DECODERS for region in REGIONS
        for quality in (("maj",) if record["dataset"] == "sixth" else ("maj", "min"))
    }
    check("row_count_and_keys", len(row_keys) == len(expected_keys) == 72576 and set(row_keys) == expected_keys)
    check("completed_counts", completed["records"] == 3168 and completed["rows"] == len(rows))
    check("row_metadata", all(row["sequence"] in index and
          all(row[key] == value for key, value in index[row["sequence"]].items()) for row in rows))
    values = np.array([[row[field] for field in FIELDS] for row in rows])
    check("finite_components", np.isfinite(values).all())
    scored = values[:, 0]
    check("duration_conservation", close(values[:, 1] + values[:, 2] + values[:, 3], scored))
    check("nonnegative_error_durations", np.all(values[:, 1:5] >= -1e-8))
    check("no_chord_is_root_error", np.all(values[:, 4] <= values[:, 2] + 1e-8))
    check("bounded_durations", np.all(values[:, [1, 2, 3, 4, 7, 8, 9]] <= scored[:, None] + 1e-8))
    check("bounded_margins", np.all(np.abs(values[:, 5:7]) <= scored[:, None] + 1e-8))
    guard = float(design["interior_margin_seconds"])
    all_seconds, interior_seconds = 8., 8. - 16. * guard
    check("declared_guard", close(guard, 8192. / (2 * 22050) + .03))
    check("row_denominators", all(close(row["scoreable_seconds"],
          (all_seconds if row["region"] == "all" else interior_seconds) /
          (1 if row["dataset"] == "sixth" else 2)) for row in rows))
    denominator_rows = summarize(rows, ("sequence", "mode", "decoder", "region"))
    check("sequence_denominators", all(close(row["scoreable_seconds"],
          all_seconds if key[-1] == "all" else interior_seconds) for key, row in denominator_rows.items()))

    summary_counts = {}
    for filename, keys in (
        ("summary.csv", ("dataset", "mode", "decoder", "region")),
        ("by_condition.csv", ("dataset", "mode", "decoder", "region", "reference_quality", "timbre", "third", "seventh", "voicing")),
        ("by_bank.csv", ("dataset", "mode", "decoder", "region", "bank")),
    ):
        reported = read_csv(study / filename)
        rebuilt = summarize(rows, keys)
        actual = {tuple(row[key] for key in keys): row for row in reported}
        check(filename + "_keys", len(actual) == len(reported) == len(rebuilt) and set(actual) == set(rebuilt))
        check(filename + "_totals", all(key in actual and close(
            [actual[key][field] for field in FIELDS], [value[field] for field in FIELDS]) for key, value in rebuilt.items()))
        check(filename + "_rates", all(key in actual and all(close(actual[key][rate],
            value[field] / value["scoreable_seconds"]) for rate, field in RATE_FIELDS.items()) for key, value in rebuilt.items()))
        summary_counts[filename] = len(reported)
        hashed[filename] = digest(study / filename)

    transitions = read_csv(study / "transitions.csv")
    transition_keys = [(r["sequence"], r["mode"], r["decoder"]) for r in transitions]
    check("transition_keys", len(transition_keys) == len(manifest) * 6 and
          set(transition_keys) == set(itertools.product(index, MODES, DECODERS)))
    check("transition_reference_counts", all(int(r["root_reference_changes"]) == 3 and
          int(r["quality_reference_changes"]) == (0 if r["dataset"] == "sixth" else 4) for r in transitions))
    check("transition_conservation", all(
        int(r[f"{kind}_change_matches"]) + int(r[f"{kind}_change_misses"]) == int(r[f"{kind}_reference_changes"])
        and int(r[f"{kind}_change_matches"]) + int(r[f"{kind}_false_switches"]) == int(r[f"{kind}_predicted_changes"])
        for r in transitions for kind in ("root", "quality")))
    hashed["transitions.csv"] = digest(study / "transitions.csv")

    primary = [r for r in rows if r["dataset"] == "primary"]
    primary_full = comparison([r for r in primary if r["region"] == "all"])
    primary_seventh = comparison([r for r in primary if r["region"] == "interior" and r["seventh"] == 1.])
    primary_triad = comparison([r for r in primary if r["region"] == "interior" and r["seventh"] == 0.])
    primary_interior = comparison([r for r in primary if r["region"] == "interior"])
    acceptance = {
        "full_accuracy_increases": primary_full["delta_percentage_points"]["chord_accuracy"] > 0,
        "seventh_interior_root_error_decreases": primary_seventh["delta_percentage_points"]["root_error_rate"] < 0,
        "triad_interior_root_regression_at_most_half_point": primary_triad["delta_percentage_points"]["root_error_rate"] <= .5,
        "overall_interior_quality_regression_at_most_half_point": primary_interior["delta_percentage_points"]["quality_error_rate"] <= .5,
    }
    descriptives = {}
    for dataset in expected_counts:
        selected_rows = [r for r in rows if r["dataset"] == dataset]
        entry = {region: comparison([r for r in selected_rows if r["region"] == region]) for region in REGIONS}
        entry["banks_full_duration"] = {
            str(bank): comparison([r for r in selected_rows if r["bank"] == bank and r["region"] == "all"])
            for bank in sorted({r["bank"] for r in selected_rows})
        }
        deltas = [r["delta_percentage_points"]["chord_accuracy"] for r in entry["banks_full_duration"].values()]
        entry["bank_full_accuracy_gain_range_percentage_points"] = [min(deltas), max(deltas)]
        descriptives[dataset] = entry
    primary_bank_mechanism = {
        str(bank): comparison([r for r in primary if r["bank"] == bank and
                              r["region"] == "interior" and r["seventh"] == 1.])
        for bank in range(6, 10)
    }
    costs = read_json(study / "costs.json")
    cost_keys = [r["sequence"] for r in costs["sequences"]]
    check("cost_record_coverage", len(cost_keys) == len(index) and set(cost_keys) == set(index))
    check("finite_nonnegative_costs", np.isfinite(costs["wall_seconds"]) and costs["wall_seconds"] >= 0 and
          all(np.isfinite([r["generation_seconds"], r["extraction_seconds"]]).all() and
              min(r["generation_seconds"], r["extraction_seconds"]) >= 0 for r in costs["sequences"]))
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "auditor_sha256": digest(__file__), "study": str(study),
        "validation_passed": all(checks.values()), "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "artifact_hashes": hashed,
        "counts": {"sequences": len(manifest), "per_sequence_rows": len(rows),
                   "transition_rows": len(transitions), "summary_rows": summary_counts},
        "duration_per_sequence_seconds": {"all": all_seconds, "interior": interior_seconds},
        "selected_penalties": selected,
        "acceptance_definition": protocol["acceptance"], "acceptance_checks": acceptance,
        "acceptance_passed": all(acceptance.values()),
        "primary_acceptance_metrics": {"full": primary_full, "seventh_interior": primary_seventh,
                                       "triad_interior": primary_triad, "overall_interior": primary_interior},
        "dataset_descriptives": descriptives, "primary_bank_seventh_interior": primary_bank_mechanism,
        "costs": {"stage_wall_seconds": costs["wall_seconds"],
                  "generation_seconds": sum(r["generation_seconds"] for r in costs["sequences"]),
                  "extraction_seconds": sum(r["extraction_seconds"] for r in costs["sequences"])},
        "scope": "Saved-artifact audit only; no model scoring, selection changes, or new audio. Stress/sixth do not enter acceptance. Independent units are source banks, not frames or factorial variants.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/seventh_extension")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("checks.json"))
    args = parser.parse_args()
    result = audit(args.study.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("validation_passed", "failed_checks", "acceptance_passed", "selected_penalties", "counts")}, indent=2))
    raise SystemExit(0 if result["validation_passed"] else 1)


if __name__ == "__main__":
    main()
