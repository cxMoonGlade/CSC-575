# Boundary Correction and Segment Evidence

Christopher Xu · CSC475/575 · 4 December 2026

## Question and prior evidence

Does onset-guided processing improve guitar chord recognition by correcting change times or by pooling acoustic evidence within segments?

The preceding comparison improved the projection recognizer using event segmentation and continuity. Simple onsets with Viterbi achieved nearly the same chord accuracy as learned onsets, while learned onsets localized matched changes more closely. Many apparent within-chord switches were correctly labelled changes predicted early. These observations motivate the following operational contrasts. They do not establish a physical cause of the errors.

## Comparisons

All variants use the existing projected chroma, 24 equal-weight triad templates and offline processing. The frame baseline keeps its selected penalty of 8. References never enter prediction.

| Comparison | Held fixed | Changed | Interpretation |
| --- | --- | --- | --- |
| Frame output → boundary correction | Ordered labels, number of intervals, audio features | Existing chord-change times | Tests whether a restricted timing correction is sufficient |
| Midpoint → mean evidence | Detected onset partition, templates, segment RMS gate, duration weights | One frame versus weighted mean chroma | Tests pooling within this partition |
| Mean → normalized mean | Partition, within-segment ranking, RMS gate | Segment emission scale | Tests the interaction of normalization with continuity |
| Raw → Viterbi | Partition and emissions | Switch penalty | Tests temporal continuity for each representation |

Boundary correction moves each major/minor transition to the nearest detected onset within a development-selected radius. It cannot cross the midpoints to adjacent original boundaries; endpoints and transitions involving `N` remain fixed. Open cell bounds give each selected onset a unique destination. If no onset qualifies, the boundary stays in place. The radius grid is {0, 0.05, 0.1, 0.2, 0.3} seconds. A global-shift control uses {−0.3, −0.2, −0.1, −0.05, 0, 0.05, 0.1, 0.2, 0.3} seconds, clipped inside the same cells. This tests whether correcting a constant timing bias is enough without onset information. Original boundary IDs and all moves are retained.

For each onset source, all event variants use identical segment boundaries and the same duration-weighted segment RMS gate. Midpoint evidence takes the closest frame to the segment midpoint. Mean evidence averages normalized frame chroma using the overlap of frame cells and segments. Both multiply template scores by segment duration in frame-hop units. Normalized mean also normalizes the average to unit L2 norm. Raw and shared-penalty (8) results are primary contrasts. Independent calibration uses the preceding study's eleven-value penalty grid and is reported separately. Sampling at the first and third quartiles provides two fixed raw sensitivity controls; neither position is selected by accuracy.

For a nonzero segment mean m, normalized scores equal linear mean scores divided by ||m||₂. Raw maximizing sets therefore agree; any numerical tie-breaking difference is reported separately. Their decoded outputs can differ because this scale changes the value of the acoustic evidence relative to a switch penalty. Mean versus midpoint also changes score norms, so its raw comparison gives the clearest test of segment label ranking.

These contrasts are not an additive decomposition of the preceding accuracy gain. Failure of nearest-onset correction would not rule out other timing corrections, and midpoint sampling is one specified alternative to averaging.

## Data and selection

Development uses the previous eight performances and their paired phone/pickup recordings. The prior confirmation set has already been inspected; it supplies only the declared exploratory `1012` root-error diagnosis. It is not reused as new confirmation.

Twelve additional Klangio performances are selected from unused recording IDs using annotation metadata, before prediction. Both channels stay together. Selection and source hashes are saved separately from the previous manifest. This reserves recordings from the added processing choices, but the released neural model used the parent corpus during training or validation. Any additional source with a verifiable independent training history will be identified explicitly rather than inferred from filename groups.

Radius, shift and independently calibrated penalties maximize pooled development duration accuracy. Within 1e−12 of the maximum, use the smaller radius, the smaller absolute shift (negative first if equal), or the smaller penalty. All conditions are retained. Choices and implementation hashes are frozen before new confirmation predictions; no candidate is revised using confirmation results.

## Outcomes and interpretation

All conditions share event-derived reference intervals and the existing 100-ms labelled-change matching rule. Report duration accuracy, within-chord changes per minute, labelled-change precision/recall/F1 and timing error. Also compare timing on changes matched by both methods and count changes matched by only one. A fixed label sequence can still change the number of predictions inside the scoreable support when boundaries move; whole-recording transition counts are checked separately.

The primary contrasts are baseline versus each selected timing correction, and midpoint versus mean versus normalized mean within each onset source at raw and shared decoding settings. Calibrated comparisons assess usable systems under the same development objective. Paired differences and descriptive resampling keep both channels of each performance together. The small selected corpus and unverified performer independence limit population inference.

If timing-only correction retains the benefit, a simpler boundary adjustment is supported. If mean evidence improves labels on an unchanged partition, pooling contributes beyond this specified single-frame control. If normalization helps only under shared decoding and its benefit changes after calibration, score scaling is implicated. Mixed results are allowed. Performance on the strongest complete model remains a separate comparison.

The `1012` diagnosis uses true intervals only to inspect scores and alternative paths. Full intervals and interiors trimmed by 0, 0.1 and 0.2 seconds are all retained. It distinguishes local score ordering from errors extended by decoding; it does not identify microphone or playing mechanisms from predictions alone.

## Records

New code, predictions, figures, checks and writing reviews live under `onset_mechanisms` paths. Earlier data, frozen implementations and results are preserved. The source-specific paper and training-history audit remains in the preceding comparison's research notes; this protocol makes no new field-wide claim.
