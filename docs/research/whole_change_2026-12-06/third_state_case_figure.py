"""Plot the preidentified constructed third-chord case from completed outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
CASE = "fender_A2_major_10__ABA__m50__every_0.5"


def main(study, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from chordrec.run import read_intervals
    if not (study / "evaluation/run.json").is_file():
        raise ValueError("Require a completed frozen study before plotting")
    if output.exists():
        raise FileExistsError(output)
    folder = study / "evaluation/predictions" / CASE
    sources = {name: folder / f"{name}.csv" for name in (
        "reference", "joint_model", "anchored_excursion", "third_state_veto", "full_state_relabel")}
    evidence_path = folder / "observables_before_reference.json"
    evidence = json.loads(evidence_path.read_text())["full_state_relabel"]
    selected = [r for r in evidence["aba_rows"] if r["eligible"]]
    if len(selected) != 1:
        raise ValueError("The preidentified case must retain its single eligible original middle")
    middle = evidence["runs"][selected[0]["run_index"]]
    ranked = sorted(zip(evidence["chord_labels"], middle["projection_mean"]), key=lambda pair: -pair[1])
    colors = {"G:maj": "#4575b4", "G:min": "#e6a03c", "E:min": "#8b6bb1", "N": "#dddddd"}
    names = {"reference": "Constructed reference", "joint_model": "Joint model",
             "anchored_excursion": "Complete deletion", "third_state_veto": "Veto control",
             "full_state_relabel": "Third-state relabelling"}
    short = {"G:maj": "G", "G:min": "Gm", "E:min": "Em", "N": "N"}
    fig, (timeline, scores) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2, 1]})
    for row, (method, path) in enumerate(sources.items()):
        for a, b, label in read_intervals(path):
            left, right = max(a, .5), min(b, 3.0)
            if right <= left:
                continue
            timeline.broken_barh([(left, right - left)], (row - .30, .60),
                                 facecolors=colors.get(label, "#999999"), edgecolors="white", linewidth=.6)
            if right - left > .12:
                timeline.text((left + right) / 2, row, short.get(label, label), ha="center", va="center",
                              color="white" if label in ("G:maj", "E:min") else "#202020", fontsize=10)
    for t in (2.0, 2.5):
        timeline.axvline(t, color="#333333", linestyle="--", linewidth=.8, alpha=.75)
    timeline.set(yticks=range(len(sources)), yticklabels=[names[k] for k in sources],
                 xlim=(.5, 3), ylim=(4.6, -.6), xlabel="Time (s)", title="Retain the change, reconsider its chord")
    timeline.text(.99, -.28, "Dashed lines: constructed chord changes", ha="right", va="top",
                  transform=timeline.transAxes, fontsize=8, color="#444444")
    top = ranked[:5]
    scores.barh(range(5), [value for _, value in top],
                color=[colors.get(label, "#bbbbbb") for label, _ in top])
    scores.set(yticks=range(5), yticklabels=[short.get(label, label) for label, _ in top],
               ylim=(4.6, -.6), xlim=(0, 1), xlabel="Projection score", title="Original middle: top five classes")
    for i, (_, value) in enumerate(top):
        scores.text(value + .02, i, f"{value:.3f}", va="center", fontsize=9)
    for ax in (timeline, scores):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=2.5)
    fig.subplots_adjust(bottom=.22)
    output.mkdir(parents=True)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"third_state_case.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths = [Path(__file__), evidence_path, *sources.values(), study / "execution_freeze.json",
             study / "evaluation/run.json"]
    metadata = {"case": CASE, "selection": "Preidentified mixed-error construction in the earlier anchored-deletion boundary audit; not selected from the new method outcomes.",
                "original_middle": {k: middle[k] for k in ("start", "end", "label", "projection_top1_label")},
                "score_ranking": ranked, "display_window_seconds": [.5, 3.0],
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "scope": "Exposed mechanism example, not independent confirmation or an aggregate effect estimate."}
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/whole_change/third_state_exposed_r2")
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/third_state_case")
    args = parser.parse_args()
    main(args.study, args.output)
