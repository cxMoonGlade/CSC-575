# Boundary Timing and Segment Evidence

Christopher Xu · CSC475/575 · 4 December 2026

**Does onset-guided processing improve chord recognition by correcting change times or by pooling acoustic evidence?** A new frozen comparison found that moving existing boundaries improved the projection recognizer without changing its label sequence. Segment averaging had smaller, decoder-dependent effects. The two operations therefore need separate evaluation.

[Playback examples](presentation/index.html) · [Protocol](../../docs/research/onset_mechanisms_2026-12-04/protocol.md) · [Reproduction](REPRODUCE.md)

## What was held fixed

The [previous study](../strumming_comparison/README.md) combined detected strum times, segment averaging and Viterbi decoding. This follow-up separates their effects using the same projected chroma and triad templates.

Boundary correction preserves the label sequence and number of intervals in the frame-Viterbi output. It either shifts chord boundaries by a constant or moves them to nearby detected onsets. Neighbouring-boundary midpoints limit movement, and transitions involving `N` remain fixed. This tests a timing correction without reclassifying chords.

The evidence comparison instead fixes the detected onset partition. It compares the frame closest to each segment midpoint with the duration-weighted mean of its normalized frame chroma. Both use the same templates, segment RMS gate and duration weighting. Raw labels, a shared switch penalty of 8 and independently calibrated penalties are retained. Fixed quarter- and three-quarter-position samples check sensitivity to the single-frame choice.

For a nonzero mean vector m, normalizing after averaging multiplies every segment score by 1/||m||₂. It cannot change the raw maximizing labels, but can change their weight relative to the switching penalty. Linear and normalized means are therefore a separate scale comparison, not two independent ways of ranking the segment's chords.

## Development and confirmation

The original eight paired performances supplied development data. They selected a global shift of +0.1 s, an onset-search radius of 0.3 s for both detectors, and penalties of 2/4 for simple/learned midpoint evidence. Mean and normalized-mean evidence retained 8. The [choices and source hashes](freeze.json) were frozen before scoring new recordings.

Confirmation uses **12 additional performances, 24 audio files**, selected from unused Klangio IDs using annotation rates. Their event-derived reference covers 1,419.25 seconds and 400 chord changes. Only 2.12% of scored time is minor, so the pooled result mainly describes major-chord changes. Both channels stay together in paired analyses. The released neural model used the parent corpus for training or validation; these recordings are reserved from the new processing choices, not from those weights. The [data note](../../docs/research/onset_mechanisms_2026-12-04/data_notes.md) records selection and reference construction.

## Timing correction transfers

A labelled change requires the correct before/after chords within 100 ms. Within-chord rates exclude 0.1 s at each end of constant-reference intervals.

| Boundary treatment | Chord accuracy | Labelled-change F1 | Within-chord changes/min |
| --- | ---: | ---: | ---: |
| Original frame output | 76.83% | 44.44% | 8.63 |
| Fixed +0.1-s shift | 77.95% | 58.03% | 4.41 |
| Nearest simple onset | 77.15% | 43.73% | 8.18 |
| Nearest learned onset | 77.54% | 51.99% | 6.47 |

The fixed shift adds 1.12 accuracy points. A descriptive bootstrap over the twelve performances, retaining paired channels, gives a 95% interval of 0.51–1.68 points. Performer independence has not been established. All four outputs retain **445 intervals** across the files: fewer switches inside constant-reference interiors mean better placement, not removal of predicted chord changes.

Learned onsets provide finer localization. On the 196 true changes correctly matched by both the shift and learned-onset correction, mean absolute error falls from 39.79 to 13.96 ms. However, the shift matches 37 additional changes that learned correction misses, while learned correction uniquely matches 13. The fixed shift has higher pooled accuracy and F1 here; learned correction has smaller errors on common matches.

A [post-confirmation inspection](confirmation/snap_failure_diagnostic.json) places 34 of those 37 failures near annotated repeated strums. Each also has an eligible detected onset near the true chord change, but the nearest-onset rule selects an onset near the repetition instead. Even when both onsets are available, the rule must distinguish a repeated strum from a chord change. This diagnosis did not change the frozen predictions.

## Pooling depends on decoding

Confirmation chord accuracy on identical onset partitions:

| Onset source | Midpoint, raw | Mean, raw | Midpoint, λ=8 | Mean, λ=8 |
| --- | ---: | ---: | ---: | ---: |
| Simple | 76.16% | 76.29% | 77.33% | 77.00% |
| Learned | 76.32% | 76.86% | 77.35% | 77.31% |

Raw averaging improves this confirmation sample slightly, particularly with learned onsets (+0.54 points), but the learned raw contrast went in the opposite direction on development (−0.73 points). Under shared decoding, averaging loses 0.34 points with simple onsets and 0.04 with learned onsets. Independently calibrated midpoint systems also remain ahead of the corresponding mean systems. These results do not support treating averaging as a consistent improvement over the specified single-frame control.

Mean and normalized-mean predictions are identical at the selected penalty of 8 in both splits. The development grid contains differences at other penalties, confirming that normalization can change the decoded path. Raw outputs agree as predicted by the score identity. The [complete grid](development/development_grid.csv), fixed sampling-position controls and [confirmation summary](confirmation/summary.csv) retain these qualifications.

## Why timing alone leaves root errors

The previously selected `recording_1012_phone` case supplies an exploratory diagnosis. Within reference E-major interiors, learned-segment E→B errors increase from 7.13 s before decoding to 15.97 s afterwards. Yet averaging separately within all thirteen true E intervals selects E. Those boundaries are used only for diagnosis.

For eight reference E intervals, every detected segment with a midpoint inside the interval was labelled B. Assigning those segments E increases accumulated acoustic scores, but by less than the extra switching cost. The saved Viterbi objective therefore prefers the wrong sustained label. This explains how fluctuating, weakly positive evidence can become a persistent error. The paired pickup signal has stronger margins; the physical reason for that difference remains untested. [Score and path diagnosis](root_diagnostic/README.md) includes all intervals and alternative-path calculations.

## What this establishes

A modest timing correction recovers part of the projection recognizer's error without changing its chords. Precise strum times help locate some changes, but neither nearest-onset selection nor averaging is sufficient to resolve the remaining errors. The complete joint model scores 87.90% on the same confirmation reference, above these projection variants, with the data-exposure qualification stated above.

The experiment supports separating boundary placement, acoustic evidence and continuity when explaining a combination. It does not assign additive percentages of the earlier gain to those operations. The fixed shift is an offline timestamp correction, not a streaming-latency result. No method or setting was revised after confirmation. Further method changes require another evaluation set; the present predictions, negative results and earlier studies are preserved.
