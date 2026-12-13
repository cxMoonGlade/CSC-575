"""Plot saved spectral measurements without assigning sounding-chord labels."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "results/whole_change/spectral_case"
ALL = ROOT / "results/whole_change/spectral_interval_audit"


def main():
    document = json.loads((CASE / "inspection.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for row, channel in enumerate(("phone", "line")):
        for column, name in enumerate(("left_anchor", "middle", "right_anchor")):
            info = next(r for r in document["windows"] if r["channel"] == channel and r["window"] == name)
            with np.load(CASE / f"{channel}_{name}_spectra.npz") as arrays:
                f, magnitude = arrays["frequency_hz"], arrays["mean_stft_magnitude"]
            keep = (f >= 65) & (f <= 400)
            ax = axes[row, column]
            ax.plot(f[keep], magnitude[keep] / magnitude[keep].max(), color="#315d83", linewidth=1.2)
            for peak in info["raw_peaks"]:
                if peak["frequency_hz"] < 400 and peak["magnitude_relative_to_largest_peak"] >= .25:
                    location = np.argmin(abs(f - peak["frequency_hz"]))
                    ax.annotate(peak["nearest_equal_tempered_note"],
                                (peak["frequency_hz"], magnitude[location] / magnitude[keep].max()),
                                xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
            reference = max(info["reference_overlap_seconds"], key=info["reference_overlap_seconds"].get)
            ax.set_title(f"{name.replace('_', ' ')}: {info['start']:.2f}–{info['end']:.2f} s\nReference {reference}", fontsize=10)
            ax.set_ylim(0, 1.19); ax.grid(alpha=.15)
            if column == 0:
                ax.set_ylabel(f"{channel}\nRelative magnitude")
            if row == 1:
                ax.set_xlabel("Frequency (Hz)")
    fig.suptitle("Recording 4028: raw FFT spectra in fixed one-second windows", fontsize=13)
    fig.text(.5, .01, "Peak note names mark nearest equal-tempered frequencies; peaks can be partials. Reference labels are unmodified.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(CASE / "spectra.png", dpi=180); fig.savefig(CASE / "spectra.pdf"); plt.close(fig)

    document = json.loads((ALL / "inspection.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [2, 1]}, sharey=True)
    for column, recording in enumerate(("recording_4013", "recording_4028")):
        for row, channel in enumerate(("phone", "line")):
            with np.load(ALL / f"{recording}_{channel}_arrays.npz") as arrays:
                notes = arrays["cqt_notes"]
                if notes.shape[1] != 60:
                    raise ValueError("Expected60CQT frequency bins before selecting displayed notes")
                cq = notes[:, :36]
            cq /= np.maximum(cq.max(axis=1, keepdims=True), 1e-15)
            info = [r for r in document["intervals"] if r["recording"] == recording and r["channel"] == channel]
            ax = axes[row, column]
            ax.imshow(cq.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=1,
                      extent=(-.5, len(info)-.5, 35.5, 71.5), interpolation="nearest")
            ax.set_xticks(range(len(info)), [r["reference_label"].replace(":maj", "").replace("A#", "B♭") for r in info], fontsize=8)
            ax.set_yticks([36, 40, 45, 50, 55, 60, 64, 69], ["C2", "E2", "A2", "D3", "G3", "C4", "E4", "A4"])
            ax.set_title(f"{recording.replace('recording_', '')} · {channel}")
            if column == 0:
                ax.set_ylabel("CQT frequency bin")
            if row == 1:
                ax.set_xlabel("Reference labels, one central window per interval")
    fig.suptitle("Every reference interval: fixed CQT magnitude, normalized within each window", fontsize=13)
    fig.text(.5, .015, "Phone and pickup use identical windows. Colours describe spectral energy, not adjudicated note or chord labels.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(ALL / "cqt_windows.png", dpi=180); fig.savefig(ALL / "cqt_windows.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
