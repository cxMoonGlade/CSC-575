"""Show endpoint ranks for every previously eligible full-state action."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/whole_change/anchor_temporal"
OUTPUT = ROOT / "results/whole_change/anchor_temporal_presentation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    completed = STUDY / "annotation_complete.json"
    expected = json.loads(completed.read_text())["artifacts"]
    manifest = STUDY / "manifest.json"
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in (completed, manifest)}
    rows = []
    for record in json.loads(manifest.read_text())["records"]:
        path = STUDY / "annotations/records" / f"{record['id']}.json"
        name = str(path.relative_to(ROOT))
        actual = digest(path)
        if actual != expected[name]:
            raise ValueError("Annotation changed after completion")
        inputs[name] = actual
        document = json.loads(path.read_text())
        for action in document["old_isolated_actions"]:
            if action["method"] != "full_state_relabel":
                continue
            delta = action["correct_seconds_delta"]
            effect = "increase" if delta > 1e-9 else "decrease" if delta < -1e-9 else "unchanged"
            row = {"id": record["id"], "population": record["population"], "source_group": record["source_group"],
                   **{k: action[k] for k in ("run_index", "start", "end", "a", "b", "c", "operation")},
                   "correct_seconds_delta": delta, "duration_effect": effect,
                   "lost_labelled": len(action["labelled_trace"]["lost"]),
                   "lost_timing": len(action["timing_trace"]["lost"])}
            run = document["runs"][action["run_index"]]
            for representation in ("raw", "projected"):
                for endpoint in ("start", "end"):
                    row[f"{representation}_{endpoint}_rank"] = run["endpoint_signals"][f"{representation}_full"][endpoint]["rank"]
            rows.append(row)
    if len(rows) != 37 or len({(r["id"], r["run_index"]) for r in rows}) != 37:
        raise ValueError("Expected all 37 unique prior full-state actions")
    if any(r[f"{rep}_{edge}_rank"] is None for r in rows for rep in ("raw", "projected") for edge in ("start", "end")):
        raise ValueError("An endpoint is unavailable; do not silently omit it")
    counts = Counter(r["duration_effect"] for r in rows)
    lost_count = sum(bool(r["lost_labelled"] or r["lost_timing"]) for r in rows)
    colors = {"increase": "#267F69", "decrease": "#C34C45", "unchanged": "#939AA5"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7), sharex=True, sharey=True)
    for ax, representation, title in zip(axes, ("raw", "projected"), ("Raw spectrum", "Projected chroma")):
        for effect in ("unchanged", "increase", "decrease"):
            subset = [r for r in rows if r["duration_effect"] == effect]
            ax.scatter([r[f"{representation}_start_rank"] for r in subset],
                       [r[f"{representation}_end_rank"] for r in subset],
                       c=colors[effect], s=43, alpha=0.8, edgecolors="white", linewidths=0.45)
        lost = [r for r in rows if r["lost_labelled"] or r["lost_timing"]]
        ax.scatter([r[f"{representation}_start_rank"] for r in lost],
                   [r[f"{representation}_end_rank"] for r in lost],
                   s=90, facecolors="none", edgecolors="#202020", linewidths=1.1)
        ax.set(title=title, xlim=(-.025, 1.025), ylim=(-.025, 1.025), xlabel="Start-edge rank",
               xticks=(0, .25, .5, .75, 1), yticks=(0, .25, .5, .75, 1))
        ax.grid(alpha=0.14)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("End-edge rank")
    handles = [Line2D([], [], linestyle="none", marker="o", color=colors[e],
                      label=f"Correct duration {label} ({counts[e]})")
               for e, label in (("increase", "increased"), ("decrease", "decreased"), ("unchanged", "unchanged"))]
    handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="none", color="#202020",
                          label=f"Lost an original change match ({lost_count})"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Endpoint signals overlap between gains and losses in correct recognition", fontsize=11)
    fig.tight_layout(rect=(0, .15, 1, .94))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUTPUT / f"all_action_endpoint_ranks.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    with (OUTPUT / "all_action_endpoint_ranks.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "provenance.json").write_text(json.dumps({
        "selection": "All 37 previously eligible full-state actions, one row per original middle run; no outcome filter.",
        "rank": "Existing within-recording finite-distance midrank from the frozen full-support diagnostic; no new cutoff.",
        "dependence": "Actions, channels, tempi and constructions are not independent replicates.",
        "duration_effect_counts": dict(counts), "inputs": inputs, "script_sha256": digest(Path(__file__)),
        "outputs_sha256": {p.name: digest(p) for p in sorted(OUTPUT.iterdir()) if p.suffix in (".png", ".svg", ".csv")},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
