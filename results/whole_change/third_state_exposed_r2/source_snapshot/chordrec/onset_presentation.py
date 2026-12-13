"""Display saved boundary and segment-evidence comparisons with local audio."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from .diagnostic_player import ATTRIBUTIONS, load_intervals, write_diagnostic_player
from .strum_presentation import ATTRIBUTION, disagreement_window, _plot_setup

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = (
    ("frame_viterbi", "Frame + Viterbi", "#4477aa"),
    ("constant_shift", "Constant shift", "#aa8833"),
    ("snap_simple", "Simple onset snap", "#228833"),
    ("snap_learned", "Learned onset snap", "#cc6677"),
)
AGGREGATION = (
    ("midpoint", "Midpoint", "#4477aa"),
    ("mean", "Mean", "#228833"),
    ("normalized", "Normalized mean", "#cc6677"),
)
NAMES = dict((key, name) for key, name, _ in BOUNDARY)
NAMES.update({f"simple_{kind}_shared": name + " + Viterbi" for kind, name, _ in AGGREGATION})
NAMES["learned_normalized_shared"] = "Learned segments + Viterbi"
DISPLAY_METHODS = tuple(NAMES)
CONTRASTS = (
    ("boundary", "frame_viterbi", "snap_simple"),
    ("aggregation", "simple_midpoint_shared", "simple_mean_shared"),
)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def summary_rows(path):
    with Path(path).open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["channel"] == "pooled"]
    if len({row["method"] for row in rows}) != len(rows):
        raise ValueError("Summary contains duplicate pooled methods")
    if len({round(float(row["scoreable_seconds"]), 6) for row in rows}) != 1:
        raise ValueError("Compared methods have different reference support")
    return {row["method"]: row for row in rows}


def common_timing(rows, methods):
    """Measure timing on exactly the reference changes matched by every method."""
    indexed = {method: {} for method in methods}
    for row in rows:
        if row["method"] not in indexed:
            continue
        for pair in row["change_pairs"]:
            key = (row["recording"], row["channel"], pair["reference_time"], pair["before"], pair["after"])
            if key in indexed[row["method"]]:
                raise ValueError("Duplicate matched reference change")
            indexed[row["method"]][key] = pair["prediction_time"] - pair["reference_time"]
    shared = set.intersection(*(set(items) for items in indexed.values()))
    return {"common_changes": len(shared), "mae_seconds": {
        method: float(np.mean([abs(values[key]) for key in shared])) if shared else None
        for method, values in indexed.items()}}


def select_cases(rows, baseline, candidate):
    """Select full-recording gains, including the nearest median and largest loss."""
    indexed = {(row["recording"], row["channel"], row["method"]): row for row in rows}
    candidates = []
    for row in rows:
        if row["method"] != candidate:
            continue
        identity = row["recording"], row["channel"]
        before = indexed[(*identity, baseline)]
        if abs(row["scoreable_seconds"] - before["scoreable_seconds"]) > 1e-8:
            raise ValueError("Case methods have different reference support")
        candidates.append({"recording": identity[0], "channel": identity[1], "id": "_".join(identity),
                           "baseline": baseline, "candidate": candidate,
                           "delta_accuracy": row["duration_accuracy"] - before["duration_accuracy"]})
    if len(candidates) < 3:
        raise ValueError("Three distinct audio files are required for case selection")
    maximum = min(candidates, key=lambda row: (-row["delta_accuracy"], row["id"]))
    minimum = min((row for row in candidates if row["id"] != maximum["id"]),
                  key=lambda row: (row["delta_accuracy"], row["id"]))
    median = float(np.median([row["delta_accuracy"] for row in candidates]))
    used = {maximum["id"], minimum["id"]}
    middle = min((row for row in candidates if row["id"] not in used),
                 key=lambda row: (abs(row["delta_accuracy"] - median), row["id"]))
    return [dict(maximum, selection="Largest gain"), dict(middle, selection="Near median"),
            dict(minimum, selection="Smallest gain")]


def grouped_cases(selections):
    groups = {}
    for case in selections:
        groups.setdefault(case["id"], {"id": case["id"], "recording": case["recording"],
                                       "channel": case["channel"], "selections": []})["selections"].append(case)
    return list(groups.values())


def _bars(ax, split_values, methods, names, colors, title, scale, probability=False):
    width = 0.74 / len(split_values)
    maximum = 0.0
    for split_index, (split, values) in enumerate(split_values.items()):
        for index, method in enumerate(methods):
            value = values[method]
            value = None if value is None else value * scale
            x = index - 0.37 + width * (split_index + 0.5)
            ax.bar(x, value or 0, width * 0.92, color=colors[index], edgecolor="white", linewidth=0.4,
                   alpha=0.62 if split == "development" else 1,
                   hatch="//" if split == "development" else None)
            ax.annotate("n/a" if value is None else f"{value:.1f}", (x, value or 0),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
            maximum = max(maximum, value or 0)
    ax.set_title(title, loc="left", fontsize=10, pad=10)
    ax.set_xticks(range(len(methods)), names)
    ax.set_ylim(0, 113 if probability else max(1, maximum * 1.24))
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)


def _legend(fig, splits):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="#777777", label=split.capitalize(),
                              alpha=0.62 if split == "development" else 1,
                              hatch="//" if split == "development" else None) for split in splits],
               loc="upper center", ncol=len(splits), frameon=False)


def plot_boundary(study, splits, destination):
    plt = _plot_setup()
    summaries = {split: summary_rows(study / split / "summary.csv") for split in splits}
    timing = {split: common_timing(_json(study / split / "per_recording.json"), [r[0] for r in BOUNDARY])
              for split in splits}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6))
    metrics = (("duration_accuracy", "(a) Chord accuracy (%)", 100),
               ("stable_switches_per_minute", "(b) Within-chord changes (/min)", 1),
               ("change_recall", "(c) Correct-change recall (%)", 100),
               ("common_mae", "(d) MAE on common changes (ms)", 1000))
    output = []
    for ax, (metric, title, scale) in zip(axes.flat, metrics):
        values = {split: {method: timing[split]["mae_seconds"][method] if metric == "common_mae"
                         else float(summaries[split][method][metric]) for method, _, _ in BOUNDARY}
                  for split in splits}
        _bars(ax, values, [r[0] for r in BOUNDARY],
              ["Frame +\nViterbi", "Constant\nshift", "Simple onset\nsnap", "Learned onset\nsnap"],
              [r[2] for r in BOUNDARY], title, scale, probability=scale == 100)
        output.append({"metric": metric, "values": values})
    _legend(fig, splits)
    counts = "; ".join(f"{split}: {timing[split]['common_changes']}" for split in splits)
    fig.text(0.5, 0.025, f"Common changes matched by all four methods ({counts}).\n"
             "Boundary correction preserves the label sequence; its switches can move into boundary neighbourhoods.",
             ha="center", va="bottom", fontsize=7.8)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.89, bottom=0.18, hspace=0.51, wspace=0.23)
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"boundary_methods.{extension}", dpi=220)
    plt.close(fig)
    return {"plotted": output, "common_timing": timing}


def plot_aggregation(study, splits, destination):
    plt = _plot_setup()
    summaries = {split: summary_rows(study / split / "summary.csv") for split in splits}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6))
    output = []
    for row, setting in enumerate(("raw", "shared")):
        methods = [f"simple_{kind}_{setting}" for kind, _, _ in AGGREGATION]
        for column, (metric, label) in enumerate((("duration_accuracy", "Chord accuracy"), ("change_f1", "Correct-change F1"))):
            values = {split: {method: float(summaries[split][method][metric]) for method in methods} for split in splits}
            setting_label = "Raw labels" if setting == "raw" else "Viterbi, λ = 8"
            _bars(axes[row, column], values, methods, [r[1].replace(" ", "\n") for r in AGGREGATION],
                  [r[2] for r in AGGREGATION], f"({chr(97 + row*2 + column)}) {setting_label}: {label} (%)", 100, True)
            output.append({"setting": setting, "metric": metric, "values": values})
    _legend(fig, splits)
    fig.text(0.5, 0.025,
             "All panels use the same simple-onset segments. Midpoint samples one frame; mean averages frame chroma.\n"
             "Normalized mean rescales segment evidence. Shared λ compares fixed penalties, not equal smoothing strength.",
             ha="center", va="bottom", fontsize=7.8)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.89, bottom=0.18, hspace=0.51, wspace=0.23)
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"segment_evidence.{extension}", dpi=220)
    plt.close(fig)
    return output


def plot_cases(cases, family, split, destination):
    plt = _plot_setup()
    from matplotlib.patches import Rectangle
    palette = plt.get_cmap("tab20")
    roots = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    methods = [r[0] for r in BOUNDARY] if family == "boundary" else [f"simple_{kind}_shared" for kind, _, _ in AGGREGATION]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 7.5))
    for panel, (ax, case) in enumerate(zip(axes, cases)):
        left, right = case["focus"]
        tracks = [("Reference", case["reference"])] + [(NAMES[method], case["tracks"][method]) for method in methods]
        for row, (_, intervals) in enumerate(tracks):
            for start, end, label in intervals:
                start, end = max(start, left), min(end, right)
                if end <= start:
                    continue
                root = label.split(":")[0]
                color = palette(roots.index(root)) if root in roots else "#dddddd"
                ax.add_patch(Rectangle((start, row - 0.35), end - start, 0.7, facecolor=color,
                                       edgecolor="#666666", linewidth=0.35,
                                       hatch="///" if label.endswith(":min") else None))
                short = label.replace(":maj", "").replace(":min", "m")
                if (end - start) / (right - left) > max(0.05, 0.015 * len(short)):
                    ax.text((start + end) / 2, row, short, ha="center", va="center", fontsize=8,
                            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 0.4})
        ax.set(xlim=(left, right), ylim=(len(tracks) - 0.4, -0.6), xlabel="Time (s)")
        ax.set_yticks(range(len(tracks)), [name for name, _ in tracks])
        ax.set_title(f"({chr(97+panel)}) {case['selection']}: {case['id']}\n"
                     f"{NAMES[case['candidate']]} minus {NAMES[case['baseline']]}: {case['delta_accuracy']*100:+.2f} pp",
                     loc="left", fontsize=9)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.text(0.5, 0.02, "Cases use full-recording accuracy differences; 8-s excerpts maximize label disagreement. Hatching marks minor chords.",
             ha="center", fontsize=7.6)
    fig.subplots_adjust(left=0.19, right=0.985, top=0.93, bottom=0.09, hspace=0.8)
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"cases_{split}_{family}.{extension}", dpi=220)
    plt.close(fig)


def build(study, manifests, splits, destination):
    study, destination = Path(study), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    hashes = {str(ROOT / "chordrec" / filename): _hash(ROOT / "chordrec" / filename)
              for filename in ("onset_presentation.py", "strum_presentation.py", "diagnostic_player.py")}
    examples, selections, full_summary = {}, {}, []
    for split in splits:
        manifest = Path(manifests[split])
        hashes[str(manifest)] = _hash(manifest)
        records = {row["recording"]: row for row in _json(manifest)["records"] if row["split"] == split}
        folder = study / split
        with (folder / "summary.csv").open(newline="") as handle:
            full_summary.extend({"split": split, **row} for row in csv.DictReader(handle))
        rows = _json(folder / "per_recording.json")
        for filename in ("summary.csv", "per_recording.json", "boundary_moves.json"):
            hashes[str(folder / filename)] = _hash(folder / filename)
        cases = []
        for family, baseline, candidate in CONTRASTS:
            chosen = select_cases(rows, baseline, candidate)
            for case in chosen:
                prediction_folder = folder / "predictions" / case["id"]
                case["reference"] = load_intervals(prediction_folder / "reference.csv")
                case["tracks"] = {method: load_intervals(prediction_folder / f"{method}.csv") for method in DISPLAY_METHODS}
                duration = max(end for _, end, _ in case["tracks"]["frame_viterbi"])
                start, end, disagreement = disagreement_window(case["tracks"][baseline], case["tracks"][candidate],
                                                               case["reference"], duration)
                case.update(family=family, focus=[start, end], disagreement_seconds=disagreement)
                hashes[str(prediction_folder / "reference.csv")] = _hash(prediction_folder / "reference.csv")
                hashes.update({str(prediction_folder / f"{method}.csv"): _hash(prediction_folder / f"{method}.csv") for method in DISPLAY_METHODS})
            plot_cases(chosen, family, split, destination)
            cases.extend(chosen)
        players = grouped_cases(cases)
        for case in players:
            record = records[case["recording"]]
            audio = ROOT / record[case["channel"] + "_audio"]
            hashes[str(audio)] = _hash(audio)
            first = case["selections"][0]
            focuses = list(dict.fromkeys(tuple(selection["focus"]) for selection in case["selections"]))
            context = " ".join(f"{s['selection']} for {NAMES[s['candidate']]} minus {NAMES[s['baseline']]} "
                               f"({s['delta_accuracy']*100:+.2f} pp over the full recording)." for s in case["selections"])
            context += " Displayed excerpts maximize disagreement, not local improvement. Learned onsets come from a model trained or validated on this corpus."
            ATTRIBUTIONS["klangio"] = ATTRIBUTION
            filename = f"{split}_{case['id']}.html"
            write_diagnostic_player(destination / filename, audio, f"{split.capitalize()}: {case['id']}",
                                    first["reference"], {NAMES[method]: first["tracks"][method] for method in DISPLAY_METHODS},
                                    dataset="klangio", context=context, focus_intervals=focuses)
            case.update(player=filename, audio=str(audio), focus=focuses)
        examples[split] = players
        selections[split] = [{key: value for key, value in case.items() if key not in {"tracks", "reference"}} for case in cases]
    boundary = plot_boundary(study, splits, destination)
    aggregation = plot_aggregation(study, splits, destination)
    with (destination / "full_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(full_summary[0]))
        writer.writeheader()
        writer.writerows(full_summary)
    sections = []
    for split, players in examples.items():
        links = "".join(f'<li><a href="{html.escape(case["player"])}">{html.escape(case["id"])}</a></li>' for case in players)
        sections.append(f"<h2>{html.escape(split.capitalize())}</h2><ul>{links}</ul>" +
                        "".join(f'<img src="cases_{split}_{family}.png" alt="{family.capitalize()} comparison cases">' for family, _, _ in CONTRASTS))
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Onset evidence comparisons</title>'
            '<style>body{font:17px/1.5 system-ui;max-width:1100px;margin:36px auto;padding:0 20px;color:#24313c}img{max-width:100%}a{color:#176494}</style>'
            '<h1>Onset timing and segment evidence</h1><p>Boundary correction keeps the saved chord sequence. '
            'Onset snapping moves each eligible boundary to a nearby detected onset. '
            'The segment comparison uses the same simple-onset intervals and changes how their acoustic evidence is scored. '
            'Examples include the largest, near-median and smallest full-recording gains for both comparisons; repeated recordings share one player.</p>'
            '<p>Development and confirmation are separate recording sets. The released neural model used this corpus during training or validation.</p>'
            '<p><a href="full_summary.csv">All methods and channels (CSV)</a></p>'
            '<img src="boundary_methods.png" alt="Boundary correction comparison">'
            '<img src="segment_evidence.png" alt="Segment evidence ablation">' + "".join(sections) + '</html>')
    (destination / "index.html").write_text(page)
    provenance = {"generator_sha256": _hash(__file__), "sources": hashes, "selection": selections,
                  "boundary_plot": boundary, "aggregation_plot": aggregation,
                  "players": [{"split": split, "id": case["id"], "player": case["player"],
                               "audio": case["audio"], "focus": case["focus"]}
                              for split, players in examples.items() for case in players]}
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return {"index": str(destination / "index.html"), "players": len(provenance["players"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/onset_mechanisms")
    parser.add_argument("--development-manifest", type=Path, default=ROOT / "docs/datasets/klangio_gst/manifest.json")
    parser.add_argument("--confirmation-manifest", type=Path, default=ROOT / "docs/datasets/klangio_onset_mechanisms/manifest.json")
    parser.add_argument("--splits", nargs="+", choices=("development", "confirmation"), default=["development", "confirmation"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.study, {"development": args.development_manifest,
                                       "confirmation": args.confirmation_manifest}, args.splits, args.output)))


if __name__ == "__main__":
    main()
