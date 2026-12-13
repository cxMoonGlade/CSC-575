"""Plot the completed seventh-template comparisons from verified result tables."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from .calibrate import read_json, sha256, verify_hashes
from .run import ROOT, save_csv, save_json
from .seventh_guitar import check_frozen

DATASETS = ("primary", "stress", "sixth")
MODES = ("triad", "pooled")
KEYS = ("dataset", "mode", "decoder", "region")
TOTALS = ("scoreable_seconds", "correct_seconds", "root_error_seconds", "quality_error_seconds")
COLORS = {"triad": "#0072B2", "pooled": "#D55E00"}
LABELS = {"triad": "Triad", "pooled": "Pooled 48"}


def read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def aggregate_rows(rows):
    """Pool duration components, keeping datasets, decoders and regions separate."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        values = np.array([float(row[k]) for k in TOTALS])
        if not np.isfinite(values).all() or np.any(values < 0) or values[0] <= 0:
            raise ValueError("Expected finite, nonnegative duration components and positive coverage")
        if abs(values[1:].sum() - values[0]) > 1e-7:
            raise ValueError("Correct, root-error and quality-error time must partition coverage")
        groups[key] = groups.get(key, np.zeros(len(TOTALS))) + values
    return groups


def synthetic_data(study):
    completed = read_json(study / "completed.json")
    protocol = read_json(study / "protocol.json")
    selection = read_json(study / "selection.json")
    for filename, key in (("per_sequence.csv", "results_sha256"),
                          ("selection.json", "selection_sha256"), ("protocol.json", "protocol_sha256")):
        if sha256(study / filename) != completed[key]:
            raise ValueError(f"Completed synthetic evidence changed: {filename}")
    verify_hashes(ROOT, protocol["sources"])
    verify_hashes(study, protocol["inputs"])
    verify_hashes(study, selection["inputs"])
    rows = read_rows(study / "per_sequence.csv")
    detailed_keys = [tuple(row[k] for k in ("sequence", "mode", "decoder", "region", "reference_quality"))
                     for row in rows]
    if len(set(detailed_keys)) != len(rows) or len(rows) != completed["rows"]:
        raise ValueError("Duplicate or missing per-sequence rows")
    groups = aggregate_rows(rows)
    expected = set(itertools.product(DATASETS, MODES, ("raw", "shared", "calibrated"), ("all", "interior")))
    if set(groups) != expected:
        raise ValueError("Incomplete synthetic dataset/method/decoder/region grid")
    for filename in ("summary.csv", "by_condition.csv"):
        table = read_rows(study / filename)
        actual = aggregate_rows(table)
        if set(actual) != expected or any(not np.allclose(actual[k], groups[k], atol=1e-7, rtol=1e-10)
                                          for k in expected):
            raise ValueError(f"{filename} does not reproduce per-sequence duration totals")
        for row in table:
            for rate, duration in (("chord_accuracy", "correct_seconds"),
                                   ("root_error_rate", "root_error_seconds"),
                                   ("quality_error_rate", "quality_error_seconds")):
                if abs(float(row[rate]) - float(row[duration]) / float(row["scoreable_seconds"])) > 1e-10:
                    raise ValueError(f"Inconsistent saved rate: {filename}/{rate}")
    counts = {dataset: len({r["sequence"] for r in rows if r["dataset"] == dataset}) for dataset in DATASETS}
    if counts != protocol["counts"] or sum(counts.values()) != completed["records"]:
        raise ValueError("Sequence counts differ from the frozen manifest")
    result = []
    for dataset, mode in itertools.product(DATASETS, MODES):
        duration, correct, root, quality = groups[dataset, mode, "calibrated", "all"]
        result.append(dict(dataset=dataset, mode=mode, decoder="calibrated", region="all",
                           sequences=counts[dataset], penalty=selection["penalties"][mode],
                           scoreable_seconds=duration, chord_accuracy=correct / duration,
                           root_error_rate=root / duration, quality_error_rate=quality / duration))
    return result, counts, selection["penalties"]


def guitar_data(results):
    selection, _ = check_frozen(ROOT, results)
    completed = read_json(results / "idmt_fast/complete.json")
    verify_hashes(results / "idmt_fast", completed["results_sha256"])
    result = []
    for dataset in ("development", "idmt_fast"):
        rows = read_rows(results / dataset / "summary.csv")
        indexed = {(r["method"], r["decoder"]): r for r in rows}
        if len(indexed) != len(rows):
            raise ValueError("Duplicate recorded-guitar summary rows")
        for decoder in ("raw", "calibrated"):
            baseline, candidate = (indexed[method, decoder] for method in ("triad", "pooled48"))
            for denominator in ("scoreable_seconds", "root_scoreable_seconds", "chord_scoreable_seconds"):
                if abs(float(baseline[denominator]) - float(candidate[denominator])) > 1e-8:
                    raise ValueError("Recorded-guitar methods have different scoreable durations")
            for metric in ("duration_accuracy", "root_accuracy", "same_root_wrong_quality_rate"):
                first, second = float(baseline[metric]), float(candidate[metric])
                if not np.isfinite([first, second]).all() or not (0 <= first <= 1 and 0 <= second <= 1):
                    raise ValueError("Recorded-guitar rates must be finite and within [0, 1]")
                result.append(dict(dataset=dataset, decoder=decoder, metric=metric,
                                   triad_rate=first, pooled_rate=second,
                                   change_percentage_points=100 * (second - first)))
    return result, selection["selected_penalties"]


def clean_axis(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=grid, color="#dddddd", linewidth=.5, zorder=0)
    axis.tick_params(length=3, width=.6)


def save_figure(figure, output, stem):
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{stem}.{extension}", dpi=260, facecolor="white")
    plt.close(figure)


def plot_synthetic(rows, counts, penalties, output):
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 3.2))
    indexed = {(r["dataset"], r["mode"]): r for r in rows}
    labels = [f"Primary\n(n={counts['primary']:,})", f"Stress\n(n={counts['stress']:,})",
              f"Major-sixth\nfoil (n={counts['sixth']:,})"]
    metrics = (("chord_accuracy", "(a) Chord accuracy", "Accuracy (%)"),
               ("root_error_rate", "(b) Root error", "Error (%)"),
               ("quality_error_rate", "(c) Same-root quality error", "Error (%)"))
    x = np.arange(3)
    for axis, (metric, title, ylabel) in zip(axes, metrics):
        clean_axis(axis)
        largest = 0.
        for mode, shift in (("triad", -.18), ("pooled", .18)):
            values = [100 * indexed[dataset, mode][metric] for dataset in DATASETS]
            largest = max(largest, max(values))
            axis.bar(x + shift, values, width=.33, color=COLORS[mode], zorder=3,
                     edgecolor="white", linewidth=.4)
            for position, value in zip(x + shift, values):
                if value < .01:
                    axis.annotate("0" if value == 0 else f"{value:.3f}", (position, value),
                                  xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                                  color=COLORS[mode], fontsize=7)
        axis.set_xticks(x, labels)
        axis.set_title(title, loc="left", pad=9)
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 100 if metric == "chord_accuracy" else min(100, max(.1, largest * 1.15)))
    figure.legend(handles=[Patch(facecolor=COLORS[m], label=LABELS[m]) for m in MODES],
                  loc="upper center", bbox_to_anchor=(.5, .985), ncol=2, frameon=False)
    figure.text(.5, .04,
                f"Full event duration; duration-weighted. Calibrated λ: triad {penalties['triad']:g}, pooled {penalties['pooled']:g}.\n"
                "Root error includes predicted N. n = synthesized sequences; descriptive comparison.",
                ha="center", va="bottom", fontsize=7.2)
    figure.subplots_adjust(left=.075, right=.985, top=.81, bottom=.29, wspace=.48)
    save_figure(figure, output, "synthetic_calibrated")


def plot_guitar(rows, penalties, output):
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 3.35), sharey=True)
    indexed = {(r["dataset"], r["decoder"], r["metric"]): r for r in rows}
    conditions = (("development", "raw"), ("development", "calibrated"),
                  ("idmt_fast", "raw"), ("idmt_fast", "calibrated"))
    labels = ("GuitarSet · raw", "GuitarSet · calibrated", "IDMT fast · raw", "IDMT fast · calibrated")
    metrics = (("duration_accuracy", "(a) Chord accuracy\nHigher is better"),
               ("root_accuracy", "(b) Root accuracy\nHigher is better"),
               ("same_root_wrong_quality_rate", "(c) Same-root quality\nerror; lower is better"))
    y = np.arange(4)
    for axis, (metric, title) in zip(axes, metrics):
        clean_axis(axis, grid="x")
        values = np.array([indexed[dataset, decoder, metric]["change_percentage_points"]
                           for dataset, decoder in conditions])
        axis.axvline(0, color="#666666", linewidth=.7, zorder=2)
        for position, value in zip(y, values):
            axis.plot([0, value], [position, position], color=COLORS["pooled"], linewidth=2, zorder=3)
            axis.scatter(value, position, color=COLORS["pooled"], s=20, zorder=4)
            axis.annotate(f"{value:+.2f}", (value, position),
                          xytext=(5 if value >= 0 else -5, 0), textcoords="offset points",
                          ha="left" if value >= 0 else "right", va="center", fontsize=7.4)
        span = max(float(np.max(np.abs(values))), .1)
        axis.set_xlim(-1.9 * span, 1.9 * span)
        axis.set_yticks(y, labels)
        axis.set_title(title, loc="left", pad=9)
        axis.set_xlabel("Pooled − triad (pp)")
    axes[0].set_ylim(3.5, -.5)
    figure.text(.5, .04,
                f"GuitarSet development; IDMT exploratory revisit. Calibrated λ: triad {penalties['triad']:g}, pooled {penalties['pooled48']:g}.\n"
                "Chord accuracy includes reference N; root and quality rates use supported chord duration.",
                ha="center", va="bottom", fontsize=7.2)
    figure.subplots_adjust(left=.225, right=.985, top=.78, bottom=.28, wspace=.48)
    save_figure(figure, output, "recorded_guitar_changes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/seventh_extension")
    parser.add_argument("--guitar", type=Path, default=ROOT / "results/seventh_guitar")
    parser.add_argument("--output", type=Path, default=ROOT / "results/seventh_extension/figures")
    args = parser.parse_args(argv)
    synthetic, counts, synthetic_penalties = synthetic_data(args.study)
    guitar, guitar_penalties = guitar_data(args.guitar)
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "synthetic_plot_data.csv", synthetic)
    save_csv(args.output / "guitar_plot_data.csv", guitar)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7.5, "legend.fontsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": .6}):
        plot_synthetic(synthetic, counts, synthetic_penalties, args.output)
        plot_guitar(guitar, guitar_penalties, args.output)
    inputs = [args.study / name for name in ("summary.csv", "by_condition.csv", "per_sequence.csv", "completed.json")]
    inputs += [args.guitar / dataset / "summary.csv" for dataset in ("development", "idmt_fast")]
    outputs = sorted(p for p in args.output.iterdir() if p.suffix in (".csv", ".pdf", ".png"))
    save_json(args.output / "provenance.json", dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha256(Path(__file__)),
        inputs_sha256={str(p): sha256(p) for p in inputs}, outputs_sha256={p.name: sha256(p) for p in outputs},
        synthetic="Calibrated full-duration aggregates. Root error includes predicted N; quality error requires the correct root. Correct duration and these errors partition coverage.",
        guitar="Pooled minus triad rates in percentage points, retaining raw and independently calibrated decoders.",
        uncertainty="Descriptive duration-weighted comparisons; no frame-level uncertainty intervals.",
        language_audit="Checked labels, denominators, data scope and cost claims using nature-writing and academic-language-audit; no field-overview claims."))
    print(f"Saved two PNG/PDF figures and their source tables to {args.output}")


if __name__ == "__main__":
    main()
