"""Plot saved strumming comparisons and build local playback examples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from .diagnostic_player import ATTRIBUTIONS, load_intervals, write_diagnostic_player


ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    ("projection_viterbi", "Frame + Viterbi", "#4477aa"),
    ("onset_segments", "Onset segments", "#66aabb"),
    ("hybrid_librosa_calibrated", "Onset + Viterbi", "#aa66cc"),
    ("joint_model", "Joint model", "#228833"),
    ("hybrid_joint_calibrated", "Combined", "#cc6677"),
)
ATTRIBUTION = {
    "dataset": "Klangio guitar strumming recordings",
    "creators": "Sebastian Murgul, Johannes Schimper and Michael Heizmann",
    "url": "https://github.com/Klangio/guitar-strumming-transcription",
    "license": "Dataset-specific terms are not separately stated in the repository",
    "license_url": "https://github.com/Klangio/guitar-strumming-transcription#license",
    "nc_note": "Reference intervals are derived from annotated strumming events.",
}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def pooled_summary(folder):
    """Read the specified methods without selecting a winner from their scores."""
    rows = {}
    for filename in ("summary.csv", "hybrid_summary.csv"):
        with (Path(folder) / filename).open(newline="") as source:
            for row in csv.DictReader(source):
                if row["channel"] != "pooled":
                    continue
                method = row["method"]
                if filename == "hybrid_summary.csv":
                    method = "hybrid_" + method
                rows[method] = row
    selected = {key: rows[key] for key, _, _ in METHODS}
    denominators = {round(float(row["scoreable_seconds"]), 6) for row in selected.values()}
    if len(denominators) != 1:
        raise ValueError("Compared methods have different scoring durations")
    return selected


def select_cases(baseline_rows, hybrid_rows):
    """Select the largest, nearest-median and smallest accuracy changes."""
    baseline = {(r["recording"], r["channel"]): r for r in baseline_rows
                if r["method"] == "projection_viterbi"}
    candidates = []
    for row in hybrid_rows:
        if row["method"] != "joint_calibrated":
            continue
        identity = row["recording"], row["channel"]
        ref = baseline[identity]
        candidates.append({"recording": identity[0], "channel": identity[1],
                           "id": "_".join(identity),
                           "delta_accuracy": row["duration_accuracy"] - ref["duration_accuracy"],
                           "baseline_accuracy": ref["duration_accuracy"],
                           "combined_accuracy": row["duration_accuracy"],
                           "comparison_method": "projection_viterbi", "comparison_name": "Frame + Viterbi"})
    if len(candidates) < 3:
        raise ValueError("At least three recording/channel pairs are needed")
    median = float(np.median([r["delta_accuracy"] for r in candidates]))
    best = min(candidates, key=lambda r: (-r["delta_accuracy"], r["id"]))
    worst = min((r for r in candidates if r["id"] != best["id"]),
                key=lambda r: (r["delta_accuracy"], r["id"]))
    used = {best["id"], worst["id"]}
    middle = min((r for r in candidates if r["id"] not in used),
                 key=lambda r: (abs(r["delta_accuracy"] - median), r["id"]))
    return [dict(best, selection="Largest change"),
            dict(middle, selection="Near median"),
            dict(worst, selection="Smallest change")]


def select_joint_case(baseline_rows, hybrid_rows):
    """Select the smallest combined-minus-joint accuracy change across all files."""
    joint = {(r["recording"], r["channel"]): r for r in baseline_rows if r["method"] == "joint_model"}
    candidates = []
    for row in hybrid_rows:
        if row["method"] != "joint_calibrated":
            continue
        identity = row["recording"], row["channel"]
        ref = joint[identity]
        candidates.append({"recording": identity[0], "channel": identity[1], "id": "_".join(identity),
                           "delta_accuracy": row["duration_accuracy"] - ref["duration_accuracy"],
                           "baseline_accuracy": ref["duration_accuracy"],
                           "combined_accuracy": row["duration_accuracy"],
                           "comparison_method": "joint_model", "comparison_name": "Joint model",
                           "selection": "Smallest change versus joint"})
    if not candidates:
        raise ValueError("No combined and joint predictions are available")
    return min(candidates, key=lambda r: (r["delta_accuracy"], r["id"]))


def _label_at(intervals, timestamp):
    for start, end, label in intervals:
        if start <= timestamp < end:
            return label
    return None


def disagreement_window(first, second, reference, duration, seconds=8.0):
    """Find a fixed-length window with the largest label disagreement."""
    first_time = min(a for a, _, _ in reference)
    last_time = max(b for _, b, _ in reference)
    width = min(seconds, last_time - first_time)
    if width <= 0 or last_time > duration + 1e-8:
        raise ValueError("Reference must define a nonempty interval inside the audio")
    edges = sorted({first_time, last_time,
                    *(t for track in (first, second, reference) for a, b, _ in track
                      for t in (a, b) if first_time < t < last_time)})
    differences = []
    for a, b in zip(edges, edges[1:]):
        midpoint = (a + b) / 2
        if _label_at(reference, midpoint) is not None and _label_at(first, midpoint) != _label_at(second, midpoint):
            differences.append((a, b))
    candidates = np.unique(np.r_[np.arange(first_time, last_time - width + 1e-8, 0.5), last_time - width])
    scores = [sum(max(0.0, min(b, start + width) - max(a, start)) for a, b in differences)
              for start in candidates]
    best = int(np.argmax(scores))
    return float(candidates[best]), float(candidates[best] + width), float(scores[best])


def _plot_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def plot_metrics(study, splits, destination):
    plt = _plot_setup()
    from matplotlib.patches import Patch
    summaries = {split: pooled_summary(Path(study) / split) for split in splits}
    panels = (
        ("duration_accuracy", "(a) Chord accuracy (%)", 100.0),
        ("stable_switches_per_minute", "(b) Within-chord changes (/min)", 1.0),
        ("change_recall", "(c) Correct change recall (%)", 100.0),
        ("change_mae_seconds", "(d) Matched boundary error (ms)", 1000.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6))
    width = 0.72 / len(splits)
    plot_data = []
    for ax, (metric, title, scale) in zip(axes.flat, panels):
        max_value = 0
        for split_index, split in enumerate(splits):
            for method_index, (method, _, color) in enumerate(METHODS):
                row = summaries[split][method]
                value = float(row[metric]) * scale if row[metric] not in ("", "None") else None
                x = method_index - 0.36 + width * (split_index + 0.5)
                ax.bar(x, value or 0.0, width=width * 0.92, color=color,
                       alpha=0.65 if split == "development" else 1.0,
                       hatch="//" if split == "development" else None,
                       edgecolor="white", linewidth=0.4)
                ax.annotate("n/a" if value is None else f"{value:.1f}",
                            (x, value or 0.0), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.7)
                max_value = max(max_value, value or 0)
                plot_data.append({"split": split, "method": method, "metric": metric,
                                  "value_plotted": value})
        ax.set_title(title, loc="left", fontsize=9.5, pad=10)
        ax.set_xticks(range(len(METHODS)), ["Frame +\nViterbi", "Onset\nsegments", "Onset +\nViterbi", "Joint\nmodel", "Combined"])
        ax.set_ylim(0, 112 if metric in ("duration_accuracy", "change_recall") else max(1, max_value * 1.23))
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor="#777777", alpha=0.65 if s == "development" else 1.0,
                              hatch="//" if s == "development" else None, label=s.capitalize())
                        for s in splits], loc="upper center", ncol=len(splits), frameon=False)
    fig.text(0.5, 0.025,
             "Phone and pickup are paired views. Boundary error uses each method's own matched changes.\n"
             "The released model used this corpus during training/validation; confirmation reserves labels for our added processing.",
             ha="center", va="bottom", fontsize=7.6)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.89, bottom=0.18, hspace=0.48, wspace=0.23)
    for suffix in ("png", "pdf"):
        fig.savefig(Path(destination) / f"metrics.{suffix}", dpi=220)
    plt.close(fig)
    return plot_data


def plot_timelines(cases, split, destination):
    plt = _plot_setup()
    from matplotlib.patches import Rectangle
    palette = plt.get_cmap("tab20")
    roots = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    fig, axes = plt.subplots(len(cases), 1, figsize=(10.0, 2.15 * len(cases)))
    for index, (ax, case) in enumerate(zip(axes, cases)):
        a, b = case["focus"]
        tracks = [("Reference", case["reference"])] + [(name, case["tracks"][key]) for key, name, _ in METHODS]
        for row, (_, intervals) in enumerate(tracks):
            for start, end, label in intervals:
                left, right = max(a, start), min(b, end)
                if right <= left:
                    continue
                root = label.split(":")[0]
                color = palette(roots.index(root)) if root in roots else "#dddddd"
                hatch = "///" if label.endswith(":min") else None
                ax.add_patch(Rectangle((left, row - 0.35), right - left, 0.7,
                                       facecolor=color, edgecolor="#666666", linewidth=0.35, hatch=hatch))
                short_label = label.replace(":maj", "").replace(":min", "m")
                if (right - left) / (b - a) > max(0.043, len(short_label) * 0.012):
                    ax.text((left + right) / 2, row, short_label, ha="center", va="center", fontsize=8,
                            clip_on=True, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 0.4})
        ax.set_yticks(range(len(tracks)), [name for name, _ in tracks])
        ax.set_ylim(len(tracks) - 0.4, -0.6)
        ax.set_xlim(a, b)
        ax.set_xlabel("Time (s)", labelpad=2)
        ax.set_title(f"({chr(97 + index)}) {case['selection']} — {case['id']}\n"
                     f"Combined minus {case['comparison_name']}: {case['delta_accuracy'] * 100:+.2f} percentage points",
                     loc="left", fontsize=9)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.text(0.5, 0.015,
             "Panels a–c: largest, near-median and smallest accuracy changes versus Frame + Viterbi. Panel d: smallest change versus Joint model.\n"
             "Selection uses full recordings; each 8-s excerpt maximizes disagreement with the named comparator. Hatching marks minor chords.",
             ha="center", va="bottom", fontsize=7.5)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.94, bottom=0.095, hspace=0.85)
    for suffix in ("png", "pdf"):
        fig.savefig(Path(destination) / f"timelines_{split}.{suffix}", dpi=220)
    plt.close(fig)


def build(study, manifest, splits, destination):
    study, destination, manifest = Path(study), Path(destination), Path(manifest)
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    source_hashes = {str(manifest): _hash(manifest)}
    manifest_rows = {r["recording"]: r for r in _json(manifest)["records"]}
    displayed = {}
    for split in splits:
        folder = study / split
        for name in ("summary.csv", "hybrid_summary.csv", "per_recording.json", "hybrid_per_recording.json"):
            source_hashes[str(folder / name)] = _hash(folder / name)
        baseline_rows, hybrid_rows = _json(folder / "per_recording.json"), _json(folder / "hybrid_per_recording.json")
        cases = select_cases(baseline_rows, hybrid_rows) + [select_joint_case(baseline_rows, hybrid_rows)]
        for case_index, case in enumerate(cases):
            record = manifest_rows[case["recording"]]
            if record["split"] != split:
                raise ValueError("An example belongs to another split")
            prediction_folder = folder / "predictions" / case["id"]
            case["reference"] = load_intervals(prediction_folder / "reference.csv")
            case["tracks"] = {key: load_intervals(prediction_folder / f"{key}.csv") for key, _, _ in METHODS}
            duration = max(b for _, b, _ in case["tracks"]["projection_viterbi"])
            a, b, disagreement = disagreement_window(case["tracks"][case["comparison_method"]],
                                                     case["tracks"]["hybrid_joint_calibrated"],
                                                     case["reference"], duration)
            case.update(focus=[a, b], focus_disagreement_seconds=disagreement,
                        audio=record[case["channel"] + "_audio"], split=split)
            for path in prediction_folder.glob("*.csv"):
                source_hashes[str(path)] = _hash(path)
            audio = ROOT / case["audio"]
            source_hashes[str(audio)] = _hash(audio)
            ATTRIBUTIONS["klangio"] = ATTRIBUTION
            filename = f"{split}_{case_index + 1}_{case['id']}.html"
            write_diagnostic_player(
                destination / filename, audio, f"{split.capitalize()}: {case['id']}", case["reference"],
                {name: case["tracks"][key] for key, name, _ in METHODS}, dataset="klangio",
                context=f"{case['selection']} in full-recording accuracy: Combined minus {case['comparison_name']} "
                        f"= {case['delta_accuracy'] * 100:+.2f} percentage points. "
                        "The initial 8-second excerpt maximizes label disagreement. "
                        "The released model used this corpus during training/validation.",
                focus_intervals=[(a, b)])
            case["player"] = filename
        plot_timelines(cases, split, destination)
        displayed[split] = cases
    plotted = plot_metrics(study, splits, destination)
    sections = []
    for split, cases in displayed.items():
        items = "".join(f'<li><a href="{html.escape(c["player"])}">{html.escape(c["selection"])}: '
                        f'{html.escape(c["id"])}</a> ({c["delta_accuracy"] * 100:+.2f} pp)</li>' for c in cases)
        sections.append(f'<h2>{html.escape(split.capitalize())}</h2><ul>{items}</ul>'
                        f'<img src="timelines_{html.escape(split)}.png" alt="Reference and method timelines">')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Guitar chord comparisons</title>'
            '<style>body{font:17px/1.5 system-ui;max-width:1080px;margin:36px auto;padding:0 20px;color:#24313c}'
            'img{max-width:100%}a{color:#176494}</style><h1>Guitar chord comparisons</h1>'
            '<p>Saved predictions from the continuous baseline, onset segments, onset segments with Viterbi, '
            'the released joint model and the combined method. '
            'Examples show the largest, near-median and smallest full-recording accuracy changes against Frame + Viterbi, '
            'plus the smallest change against the joint model. '
            'The embedded audio is available for local playback.</p><img src="metrics.png" alt="Four comparison metrics">'
            + ''.join(sections) + '</html>')
    (destination / "index.html").write_text(page)
    provenance = {"splits": list(splits), "cases": displayed, "plotted_values": plotted,
                  "source_sha256": source_hashes, "presentation_sha256": _hash(__file__)}
    (destination / "presentation.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/strumming_comparison")
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/datasets/klangio_gst/manifest.json")
    parser.add_argument("--splits", nargs="+", choices=("development", "confirmation"), default=["development"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.study, args.manifest, args.splits, args.output)
    print(args.output / "index.html")


if __name__ == "__main__":
    main()
