"""Plot controlled chord margins and paired seventh-tone error differences."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .run import ROOT, save_csv, save_json

METHODS = ("ideal", "long", "projection", "nnls")
DECODERS = ("raw", "shared", "calibrated")
QUALITIES = ("maj", "min")
TIMBRES = ("sine", "harmonic")
NAMES = {"ideal": "Ideal", "long": "Long STFT", "projection": "Projection", "nnls": "NNLS"}
COLORS = {"ideal": "#444444", "long": "#0072B2", "projection": "#D55E00", "nnls": "#009E73"}
MARKERS = {"ideal": "x", "long": "o", "projection": "s", "nnls": "^"}
KEYS = ("method", "decoder", "reference_quality", "region", "timbre", "third", "seventh")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_summary(path, region):
    """Require complete pairs and decoder-independent acoustic margins."""
    with Path(path).open() as stream:
        rows = [dict(row) for row in csv.DictReader(stream) if row["region"] == region]
    if not rows:
        raise ValueError(f"No results for region {region}")
    for row in rows:
        for key in ("third", "seventh", "mean_margin", "root_error_rate", "quality_error_rate",
                    "scoreable_seconds"):
            row[key] = float(row[key])
            if not np.isfinite(row[key]):
                raise ValueError(f"Nonfinite {key}")
        if row["scoreable_seconds"] <= 0 or any(not 0 <= row[key] <= 1 for key in
                                               ("root_error_rate", "quality_error_rate")):
            raise ValueError("Expected positive durations and error rates in [0, 1]")
    thirds = sorted({row["third"] for row in rows})
    if thirds != [.25, .5, 1.]:
        raise ValueError("Expected the three prespecified third strengths")
    expected = set(itertools.product(METHODS, DECODERS, QUALITIES, (region,), TIMBRES, thirds, (0., 1.)))
    indexed = {tuple(row[key] for key in KEYS): row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("The summary has duplicate or missing factorial conditions")
    for method, quality, timbre, third, seventh in itertools.product(
            METHODS, QUALITIES, TIMBRES, thirds, (0., 1.)):
        group = [indexed[method, decoder, quality, region, timbre, third, seventh] for decoder in DECODERS]
        if np.ptp([r["mean_margin"] for r in group]) > 1e-12:
            raise ValueError("An acoustic margin changes with the decoder")
        if np.ptp([r["scoreable_seconds"] for r in group]) > 1e-9:
            raise ValueError("Scoreable duration changes with the decoder")
    return indexed, thirds


def paired_errors(indexed, thirds, region):
    rows = []
    for method, decoder, quality, timbre, third in itertools.product(
            METHODS, DECODERS, QUALITIES, TIMBRES, thirds):
        pair = [indexed[method, decoder, quality, region, timbre, third, seventh] for seventh in (0., 1.)]
        if abs(pair[0]["scoreable_seconds"] - pair[1]["scoreable_seconds"]) > 1e-9:
            raise ValueError("Seventh-tone pairs have different reference durations")
        for metric in ("root_error_rate", "quality_error_rate"):
            rows.append(dict(method=method, decoder=decoder, reference_quality=quality,
                             region=region, timbre=timbre, third=third, metric=metric,
                             without_seventh_rate=pair[0][metric], with_seventh_rate=pair[1][metric],
                             change_percentage_points=100 * (pair[1][metric] - pair[0][metric]),
                             scoreable_seconds=pair[0]["scoreable_seconds"]))
    return rows


def pooled_errors(rows):
    """Pool the declared timbre and third-strength grid by reference duration."""
    result = []
    for method, decoder, quality in itertools.product(METHODS, DECODERS, QUALITIES):
        part = [r for r in rows if (r["method"], r["decoder"], r["reference_quality"])
                == (method, decoder, quality)]
        record = dict(method=method, decoder=decoder, reference_quality=quality, region=part[0]["region"])
        for metric, prefix in (("root_error_rate", "root"), ("quality_error_rate", "quality")):
            selected = [r for r in part if r["metric"] == metric]
            duration = sum(r["scoreable_seconds"] for r in selected)
            without = sum(r["without_seventh_rate"] * r["scoreable_seconds"] for r in selected) / duration
            with_seventh = sum(r["with_seventh_rate"] * r["scoreable_seconds"] for r in selected) / duration
            record.update({f"{prefix}_without_seventh_rate": without,
                           f"{prefix}_with_seventh_rate": with_seventh,
                           f"{prefix}_change_percentage_points": 100 * (with_seventh - without)})
        record["scoreable_seconds_per_seventh_condition"] = duration
        result.append(record)
    return result


def style_axes(axes, thirds):
    for axis in np.asarray(axes).ravel():
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0)
        axis.axhline(0, color="#777777", linewidth=.65, zorder=1)
        axis.set_xticks(thirds, [f"{value:g}" for value in thirds])
        axis.tick_params(length=3, width=.6)
        axis.set_xlim(min(thirds) - .04, max(thirds) + .04)


def method_legend(figure):
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], markersize=4,
                      linewidth=1.1, label=NAMES[m]) for m in METHODS]
    figure.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.53, 1.01),
                  columnspacing=1.5, handlelength=2)


def save_figure(figure, output, stem):
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{stem}.{extension}", dpi=240, facecolor="white")
    plt.close(figure)


def plot_margins(indexed, thirds, region, output, compact=False):
    figure, axes = plt.subplots(2, 2, figsize=(6.8, 3.4 if compact else 4.5), sharex=True, sharey=True)
    style_axes(axes, thirds)
    values = []
    for i, quality in enumerate(QUALITIES):
        for j, timbre in enumerate(TIMBRES):
            axis = axes[i, j]
            for method in METHODS:
                for seventh, linestyle in ((0., "--"), (1., "-")):
                    curve = [indexed[method, "raw", quality, region, timbre, third, seventh]["mean_margin"]
                             for third in thirds]
                    values.extend(curve)
                    axis.plot(thirds, curve, color=COLORS[method], marker=MARKERS[method],
                              linestyle=linestyle, linewidth=1.15, markersize=4,
                              markerfacecolor="white" if seventh == 0 else COLORS[method],
                              markeredgewidth=.7, zorder=3)
            title = f"({chr(97 + 2*i+j)}) {'Major' if quality == 'maj' else 'Minor'}, {timbre} tones"
            axis.set_title(title, loc="left", pad=6)
            if j == 0:
                axis.set_ylabel("Same-root margin")
    axes[0, 0].set_ylim(min(-.015, min(values) - .025), max(values) + .025)
    if compact:
        axes[0, 0].set_yticks([0., .1, .2, .3])
    method_legend(figure)
    conditions = [Line2D([], [], color="black", linestyle=style, linewidth=1.15, label=label)
                  for style, label in (("--", "Without seventh"), ("-", "With seventh"))]
    figure.legend(handles=conditions, ncol=2, frameon=False, loc="upper center",
                  bbox_to_anchor=(.53, .935 if compact else .952))
    figure.supxlabel("Third-note strength (root and fifth = 1)", y=.035)
    figure.subplots_adjust(left=.105, right=.985, bottom=.17 if compact else .145,
                           top=.785 if compact else .81, hspace=.5 if compact else .35, wspace=.15)
    save_figure(figure, output, "final_margins" if compact else "same_root_margins")


def plot_errors(rows, thirds, timbre, output):
    figure, axes = plt.subplots(2, 3, figsize=(6.8, 4.5), sharex=True, sharey="row")
    style_axes(axes, thirds)
    indexed = {(r["method"], r["decoder"], r["reference_quality"], r["third"], r["metric"]): r
               for r in rows if r["timbre"] == timbre}
    for i, metric in enumerate(("root_error_rate", "quality_error_rate")):
        values = []
        for j, decoder in enumerate(DECODERS):
            axis = axes[i, j]
            for method in METHODS:
                for quality, linestyle in (("maj", "-"), ("min", "--")):
                    curve = [indexed[method, decoder, quality, third, metric]["change_percentage_points"]
                             for third in thirds]
                    values.extend(curve)
                    axis.plot(thirds, curve, color=COLORS[method], marker=MARKERS[method],
                              linestyle=linestyle, linewidth=1.1, markersize=3.5,
                              markerfacecolor=COLORS[method] if quality == "maj" else "white",
                              markeredgewidth=.7, zorder=3)
            label = {"raw": "Raw", "shared": "Shared penalty", "calibrated": "Calibrated"}[decoder]
            axis.set_title(f"({chr(97 + 3*i+j)}) {label}", loc="left", pad=6)
            if j == 0:
                axis.set_ylabel("Root error change (pp)" if i == 0 else "Quality error change (pp)")
        pad = max(1., .07 * (max(values) - min(values)))
        axes[i, 0].set_ylim(min(0., min(values)) - pad, max(0., max(values)) + pad)
    method_legend(figure)
    qualities = [Line2D([], [], color="black", linestyle=style, linewidth=1.1, label=label)
                 for style, label in (("-", "Major reference"), ("--", "Minor reference"))]
    figure.legend(handles=qualities, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.53, .952))
    figure.supxlabel("Third-note strength (root and fifth = 1)", y=.035)
    figure.subplots_adjust(left=.1, right=.985, bottom=.145, top=.81, hspace=.35, wspace=.2)
    save_figure(figure, output, f"seventh_effects_{timbre}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/controlled_study")
    parser.add_argument("--output", type=Path, default=ROOT / "results/controlled_study/figures")
    parser.add_argument("--region", choices=("interior", "all"), default="interior")
    parser.add_argument("--compact-margins", action="store_true",
                        help="Render only the margin figure at 6.8 by 3.4 inches with unchanged fonts")
    args = parser.parse_args(argv)
    completed = json.loads((args.results / "completed.json").read_text())
    if sha256(args.results / "confirmation_per_sequence.csv") != completed["result_sha256"]:
        raise ValueError("Confirmation rows changed after completion")
    for filename, key in (("protocol.json", "protocol_sha256"), ("selection.json", "selection_sha256")):
        if sha256(args.results / filename) != completed[key]:
            raise ValueError(f"Completed experiment evidence changed: {filename}")
    selection = json.loads((args.results / "selection.json").read_text())
    summary = args.results / "confirmation_summary.csv"
    indexed, thirds = read_summary(summary, args.region)
    errors = paired_errors(indexed, thirds, args.region)
    margins = [row for key, row in sorted(indexed.items()) if key[1] == "raw"]
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "margins_plot_data.csv", margins)
    if not args.compact_margins:
        save_csv(args.output / "seventh_effects_plot_data.csv", errors)
        save_csv(args.output / "pooled_error_table.csv", pooled_errors(errors))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": .6}):
        plot_margins(indexed, thirds, args.region, args.output, compact=args.compact_margins)
        if not args.compact_margins:
            for timbre in TIMBRES:
                plot_errors(errors, thirds, timbre, args.output)
    outputs = sorted(path for path in args.output.iterdir() if path.suffix in (".csv", ".pdf", ".png"))
    save_json(args.output / "provenance.json", dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
              region=args.region, compact_margins=args.compact_margins,
              input_sha256=sha256(summary), source_sha256=sha256(Path(__file__)),
              completion_sha256=sha256(args.results / "completed.json"),
              calibrated_penalties=selection["penalties"],
              calibration_development_banks=selection["development_banks"],
              outputs={path.name: sha256(path) for path in outputs},
              margin="Duration-weighted reference-template score minus the opposite-quality score at the same root; acoustic margins are plotted once.",
              error_contrast="Error rate with a seventh minus the paired triad rate, in percentage points; positive values mean more errors.",
              error_table="Duration-weighted pooling over both timbres and all third strengths; major and minor references remain separate.",
              root_error="Wrong-root and N predictions on chord-reference time.",
              quality_error="Opposite-quality predictions at the reference root.",
              ideal="Sparse intended note strengths form an algebraic reference; harmonic audio also contains partials.",
              uncertainty="Descriptive factorial aggregates; no frame-level confidence intervals.",
              command=f".venv/bin/python -m chordrec.controlled_figures --results {args.results} --output {args.output} --region {args.region}"
                      + (" --compact-margins" if args.compact_margins else "")))
    print(json.dumps({"output": str(args.output), "region": args.region,
                      "figures": 1 if args.compact_margins else 3}, indent=2))


if __name__ == "__main__":
    main()
