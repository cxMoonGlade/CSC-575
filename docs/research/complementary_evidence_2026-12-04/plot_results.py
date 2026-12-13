"""Plot transition accounting from the four saved, separate result strata."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPLITS = (
    ("original_development", "Original development\nExposed; 8 performances"),
    ("original_confirmation_exposed", "First confirmation\nExposed; 8 performances"),
    ("onset_confirmation_exposed", "Onset confirmation\nExposed; 12 performances"),
    ("confirmation", "New method confirmation\n12 performances"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/complementary_evidence")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.study / "figures"
    values, inputs = [], {}
    for split, label in SPLITS:
        path = args.study / split / "analysis.json"
        document = json.loads(path.read_text())
        comparison = [r for r in document["comparisons"]
                      if r["baseline"] == "joint_model" and r["candidate"] == "relative"]
        if len(comparison) != 1:
            raise ValueError(f"Expected one fixed primary comparison: {path}")
        account = comparison[0]["event_and_error_accounting"]
        values.append({"split": split, "label": label,
                       **{key: account[key] for key in (
                           "transitions_removed_stable_false", "transitions_added_stable_false",
                           "lost_matched_changes", "gained_matched_changes")}})
        inputs[str(path.resolve())] = digest(path)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(1, 2, figsize=(10.4, 5.25), sharey=True)
        y = np.arange(len(values))
        groups = (
            ("Within-chord switches", "transitions_removed_stable_false", "transitions_added_stable_false", "Removed", "Added"),
            ("Correctly matched changes", "lost_matched_changes", "gained_matched_changes", "Lost", "Gained"),
        )
        colors = ("#315a7d", "#cb783e")
        for axis, (title, first, second, first_label, second_label) in zip(axes, groups):
            axis.axhspan(2.5, 3.5, color="#edf2f5", zorder=0)
            largest = max(max(v[first], v[second]) for v in values)
            axis.set_xlim(0, max(1, largest) * 1.18 + 1)
            for offset, key, name, color in ((-.17, first, first_label, colors[0]),
                                             (.17, second, second_label, colors[1])):
                counts = [v[key] for v in values]
                axis.barh(y + offset, counts, height=.29, color=color, label=name, zorder=3)
                for position, count in zip(y + offset, counts):
                    axis.text(count + max(.2, largest * .018), position, str(count), va="center", fontsize=10)
            axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=14)
            axis.set_xlabel("Count across both audio channels")
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            axis.grid(axis="x", color="#dedede", linewidth=.65, zorder=0)
            axis.tick_params(axis="y", length=0, pad=10)
            axis.legend(loc="upper right", frameon=False, fontsize=10)
        axes[0].set_yticks(y, [v["label"] for v in values])
        axes[0].set_ylim(3.6, -.6)
        figure.suptitle("Relative constraint versus the joint model", x=.32, y=.99, ha="left", fontsize=14)
        figure.text(.32, .93, "Exact transition accounting; each stratum is shown separately", fontsize=10, color="#555555")
        figure.text(.02, .02,
                    "Within-chord switches exclude 100 ms at each reference boundary. Correct matches require the ordered chord labels within 100 ms.",
                    fontsize=8.5, color="#555555")
        figure.subplots_adjust(left=.32, right=.98, top=.84, bottom=.16, wspace=.25)
        output.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            figure.savefig(output / f"transition_accounting.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)
    provenance = {"values": values, "inputs": inputs,
                  "script_sha256": digest(Path(__file__).resolve()),
                  "scope": "Descriptive counts from the frozen relative-versus-joint comparison; no result selection."}
    (output / "transition_accounting.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
