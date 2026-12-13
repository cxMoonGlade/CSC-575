"""Plot every Klangio edit in the fixed confirmation comparison."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/whole_change/third_state_confirmation/evaluation"
OUTPUT = ROOT / "results/whole_change/third_state_confirmation_figure"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = STUDY / "isolated_actions.json"
    actions = [r for r in json.loads(source.read_text())
               if r["cohort"] == "klangio_primary" and r["method"] == "full_state_relabel"]
    if not actions:
        raise ValueError("No Klangio actions to plot")
    OUTPUT.mkdir(exist_ok=True)
    inputs = {str(source.relative_to(ROOT)): digest(source)}
    colors = {"C:maj": "#4384B3", "F:maj": "#DF9C42", "G:maj": "#6D9971", "N": "#D7D7D7"}
    fig, axes = plt.subplots(len(actions), 1, figsize=(8.4, 2.3 * len(actions)), squeeze=False)
    for index, (action, ax) in enumerate(zip(actions, axes[:, 0]), 1):
        lo, hi = action["start"] - 0.65, action["end"] + 0.65
        folder = STUDY / "predictions" / action["id"]
        for y, name in enumerate(("full_state_relabel", "joint_model", "reference")):
            path = folder / f"{name}.csv"
            inputs[str(path.relative_to(ROOT))] = digest(path)
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                left, right = max(lo, float(row["start"])), min(hi, float(row["end"]))
                if right > left:
                    ax.broken_barh([(left, right - left)], (y - 0.29, 0.58),
                                   facecolors=colors[row["label"]], edgecolors="white", linewidth=0.5)
        for t in (action["start"], action["end"]):
            ax.axvline(t, color="#333333", linestyle=":", linewidth=0.8)
        ax.set(xlim=(lo, hi), ylim=(-0.6, 2.65), yticks=(0, 1, 2),
               yticklabels=("Fixed method", "Joint model", "Reference"), xlabel="Time (s)")
        lost = len(action["labelled_trace"]["lost"])
        ax.set_title(f"{index}. {action['id']}: correct duration {action['correct_seconds_delta']:+.3f} s; "
                     f"stable switches {action['stable_switches_delta']:+d}; matched changes lost {lost}",
                     loc="left", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=colors[c], label=c.replace(":maj", " major"))
                        for c in ("C:maj", "F:maj", "G:maj")], loc="upper center",
               bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=False)
    fig.suptitle("Deleting a briefly correct chord can reduce the switch count", x=0.02,
                 ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(OUTPUT / f"all_klangio_edits.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    record = {"selection": "All primary Klangio actions from the completed fixed confirmation; no case omitted.",
              "actions": [{k: row[k] for k in ("id", "run_index", "start", "end")} for row in actions],
              "scope": "Saved reference and prediction intervals; no acoustic relabelling or new inference.",
              "inputs": inputs, "script_sha256": digest(Path(__file__))}
    (OUTPUT / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
