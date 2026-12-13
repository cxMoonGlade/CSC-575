# Strum Timing and Chord Continuity

Christopher Xu · CSC475/575 · 4 December 2026

**Does combining strum timing with chord continuity improve continuous guitar chord recognition?** This study compares the existing projection recognizer, automatic onset segmentation and the [joint strumming/chord model of Murgul et al. (2025)](https://arxiv.org/html/2508.07973v1). The combination improves on the original recognizer, but most of the gain is also available with simple onset detection and continuity. The complete joint model remains more accurate and faster than the combination.

[Playback examples](presentation/index.html) · [Comparison figure](presentation/metrics.pdf) · [Reproduction](REPRODUCE.md)

## Study design

Sixteen performances from the [Klangio strumming corpus](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) were selected from annotation structure before examining predictions. Each has paired phone and pickup recordings. Eight performances were used for development and eight for confirmation; both channels always stay together. Each split includes three performances containing minor chords. This selected sample increases minor coverage and does not represent the corpus distribution.

References hold each annotated chord until the next strum, merging repeated labels. Leading audio and the unbounded final event are excluded. These event-derived intervals have not been manually verified as continuous chord annotations. The confirmation set contains 994.88 scored seconds and 292 chord changes across its 16 audio files. Accuracy uses the same major/minor reference support for every method, with predicted `N` counted as wrong. A correct change requires the correct ordered labels within 100 ms. Within-chord changes count predicted switches more than 100 ms from the ends of constant-reference intervals; they can include mistimed genuine changes.

The [released model](../../docs/research/strumming_comparison_2026-12-04/external_notes.md) was pretrained on synthetic data and fine-tuned on this corpus. Its training recipe also uses the nominal test fold for validation. Confirmation here tests the added processing without feedback from its reserved predictions; it is **not an independent test of the pretrained weights**. The candidate, thresholds, penalties and source hashes were [frozen](confirmation_freeze.json) before confirmation inference. No settings were changed afterwards.

## Comparison and combination

The continuous baseline uses projected note strengths, octave folding, 24 triad templates and Viterbi decoding. Simple onset segmentation uses librosa onsets and averages the same normalized chroma within each segment. The combination replaces those onsets with the joint model's detected strum times, discards its chord labels, and applies duration-weighted Viterbi decoding to segment scores. All systems operate offline.

Two onset sources crossed with raw or decoded segment labels form the ablation. Development selection independently chose a switch penalty of 8 for both segment methods and the frame baseline. Segment averaging changes score distributions, so this shared value does not imply identical smoothing strength across frames and segments. The [method and metric notes](../../docs/research/strumming_comparison_2026-12-04/metrics_notes.md), [protocol](hybrid_protocol.json) and saved grids specify the computations.

## Confirmation results

| Method | Chord accuracy | Within-chord changes/min | Correct-change recall | Correct-change F1 | Matched MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frame + Viterbi | 87.70% | 7.65 | 52.74% | 52.92% | 54.26 ms |
| Simple onset segments | 88.20% | 8.10 | 66.44% | 55.75% | 29.58 ms |
| Simple onsets + Viterbi | 88.85% | 2.25 | 77.74% | 78.41% | 29.59 ms |
| Learned onsets + Viterbi (combined) | 89.09% | 2.25 | 78.08% | 77.82% | 18.51 ms |
| Complete joint model | 91.23% | 1.16 | 88.36% | 85.71% | 18.66 ms |

MAE includes each method's correctly matched changes, whose membership differs. On the **152 changes matched by both** the frame baseline and combination, MAE falls from 53.82 to 19.43 ms. Accuracy improves by 1.39 percentage points, with positive differences for all eight paired performances. A descriptive bootstrap that resamples performances, keeping channels together, gives a 95% interval of 0.53–2.24 points. Only eight performances are resampled, and performer independence has not been established.

The ablation separates the added processing:

| Onset source | Raw development accuracy | Decoded development accuracy | Raw confirmation accuracy | Decoded confirmation accuracy |
| --- | ---: | ---: | ---: | ---: |
| Simple | 92.53% | 94.28% | 88.20% | 88.85% |
| Learned | 93.66% | 94.52% | 88.73% | 89.09% |

Continuity reduces confirmation within-chord changes from 126 to 35 with simple onsets, and from 132 to 35 with learned onsets. Once continuity is included, learned onsets add only 0.24 accuracy points; the descriptive interval is −0.35 to 0.87 points and change F1 is slightly lower. Their clearer benefit is timing: MAE falls from 30.00 to 18.76 ms on 213 changes matched by both segment methods. Changing the onset source also changes feature averaging, so this comparison does not isolate a pure timestamp correction. The two components have overlapping gains, without a positive interaction in accuracy.

## What the comparison explains

The development diagnosis changed the original explanation. Of 119 switches inside constant-reference intervals from the smoothed frame baseline, 77 were correctly labelled changes placed 100–250 ms early. Thus, many apparent extra changes were boundary errors rather than repeated-strum label flicker. Event segmentation addresses this timing problem; continuity suppresses additional segment decisions. The [boundary diagnosis](development/boundary_diagnostic.json) retains the full breakdown.

Better timing does not recover labels that the templates misidentify. In the displayed `recording_1012_phone` failure, the combination repeatedly assigns B major during E-major reference spans that the complete joint model labels correctly. Across confirmation, the joint model is correct during 25.13 seconds where the combination is wrong; the reverse occurs for only 3.87 seconds. Their 223 commonly matched changes have identical timestamps, since the combination reuses the model's onsets. The slightly different overall MAEs therefore do not show better timing than the joint model.

## Cost and conclusion

Full audio-to-interval timing covers all 1,026.30 seconds of confirmation audio, recomputing features and onsets for every call. The frame baseline took 6.30 s, simple onsets with Viterbi 6.94 s, the joint model 8.04 s and the combination 14.34 s. The combination includes both feature extraction and network inference. These are single-pass measurements on a Core Ultra 9 285K with one CPU/BLAS thread and an RTX 5090; loading, warm-up and retained runtime caches are described in the [timing notes](../../docs/research/strumming_comparison_2026-12-04/timing_notes.md). Every timed prediction matched the saved intervals exactly.

The tested combination transfers useful timing information to the projection recognizer, but does not improve on the complete joint model. Simple onsets with continuity provide nearly the same chord accuracy at about half the combination's runtime. The next useful comparison requires recordings unused by the pretrained model and checked continuous annotations. It should retain the simple decoded baseline and test whether learned timing helps on rapid changes or difficult attacks, rather than adding complexity to recover the same gains.

Full [development](development/summary.csv), [confirmation](confirmation/summary.csv), [ablation](confirmation/hybrid_summary.csv) and [paired analyses](confirmation/analysis.json) preserve successful and unsuccessful comparisons. Earlier project results and reports remain unchanged.
