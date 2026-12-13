# Displaying the onset comparison

The [presentation module](../../../chordrec/onset_presentation.py) reads saved predictions and metrics. It does not rerun recognition or select new method parameters.

The first figure compares frame Viterbi, a constant boundary shift, simple-onset snapping and learned-onset snapping. All three boundary corrections preserve the frame method's label sequence. Chord accuracy, within-chord changes and correctly labelled change recall use the shared reference mask. Timing error uses only reference changes correctly matched by **all four methods**, and the figure states that count for each split. This keeps the timing comparison on one event set.

The second figure compares midpoint evidence, mean evidence and normalized mean evidence on the same simple-onset segments, separately for raw labels and the fixed penalty of 8. It reports accuracy and correctly labelled change F1. Shared penalties do not imply equal smoothing after evidence rescaling. Full per-method results remain in each split's CSV.

Two contrasts guide the examples: simple snapping versus frame Viterbi, and mean evidence versus midpoint evidence with the shared decoder. Each contrast selects the largest, near-median and smallest full-recording accuracy differences. The eight-second focus then maximizes label disagreement, without selecting by local correctness. A recording selected by both contrasts shares one player, with both focus intervals retained. Phone and pickup examples are distinct audio files but paired views of a performance.

The players embed unchanged WAV audio and use saved reference/prediction intervals. Minor chords are hatched in the static timelines; short labels are omitted when they cannot fit. Source hashes, selected examples and plotted values are written to `provenance.json`.

```bash
.venv/bin/python -m chordrec.onset_presentation \
  --output results/onset_mechanisms/presentation
```

The output directory must be new. Six tests check full-recording selection, retained losses, deduplication, identical reference support and timing-event intersection. The final display contains six figures and ten players. All six PNGs were visually inspected for label fit, readable legends and minor-chord hatching. The combined `full_summary.csv` preserves all methods and channels from both splits. Embedded audio, focus intervals and frozen source hashes are checked in `visual_checks.json`; browser playback has not been exercised.

A later check resolved apparent clipping in the large preview of the segment-evidence figure. The original PNG retains every panel label, axis and tick label. A smaller rendering and a crop from the original pixels confirm this; all 36 checked text and axis boxes lie inside the canvas. The evidence is saved under `presentation/review/`. The original figures, plotting source and numerical results are unchanged.
