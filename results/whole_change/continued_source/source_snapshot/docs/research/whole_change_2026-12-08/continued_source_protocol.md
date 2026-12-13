# A controlled diagnostic of continued source material

Specification fixed before execution; status is recorded with the study outputs. The [earlier construction](../whole_change_2026-12-06/controlled_result_note.md) supplied no neural false switches on constant-chord clips, while the [fixed candidate learner](disagreement_choice_result_note.md) did not preserve original changes on real recordings. This diagnostic asks how continuing a known earlier source affects existing chord evidence and outputs when the later source is held fixed. It trains no method and searches no parameters.

## Material and construction

Use all 88 previously exposed recordings in the [source inventory](../whole_change_2026-12-06/controlled_protocol.json). Form 256 directed pairs: 88 exact-source repetitions; 88 opposite-quality pairs with the same root, instrument, fingering and shift; and 80 same-instrument/fingering/quality pairs with the new root equal to old root plus 5 modulo 12. Render each under three old-source conditions, giving 768 clips.

Keep each complete 2.5-second source. Align its earliest XML note onset to the nearest source sample at 0.5 seconds for the old source and 2.0 seconds for the new source. Render 4.5 seconds at 44.1 kHz with common gain 0.5, without condition-wise normalization. Apply a 441-sample reversed sin² fade at every source's original end. For `retain`, keep the old source through that end; for `at_remove` and `early_remove`, end it at 2.0 and 1.5 seconds respectively, using the same 441-sample fade immediately before removal and zeros afterwards. The new source is identical in all three conditions.

All 88 pre-annotation prefixes are non-silent; their largest absolute peak is 0.19238. Thus 0.5 and 2.0 seconds are annotated first-note times, not verified acoustic starts. All final XML note offsets equal the 2.5-second source end, so the retained material is not verified free decay. Adding two complete chord recordings is not a physical model of one guitarist changing fingering.

## Predictions and references

Freeze source hashes, pairing, rendering, configuration and implementation before processing. Shuffle lexically sorted clip IDs with seed 20261208. Retain the inherited checkpoint and configuration, including onset threshold 0.3. Generate complete joint-model and raw-projection outputs on native neural events; projection-Viterbi retains its fixed frame grid and penalty 8. Prediction tools receive audio and configuration, without source labels or construction times. Save every native prediction before reference-based evaluation or oracle diagnostics.

Match detected events one-to-one to the two annotated first-note times within ±0.1 seconds, separately in each condition. Retain missed matches. At the matched new-source event, compare neural and raw-projection labels against the new source: both correct, neural only, projection only, or neither. Also retain old/new/other labels, explicitly marking old=new in repetition pairs, and timing errors. A missing native match remains missing; oracle readouts do not replace it.

Evaluate complete outputs against a **source-intent reference**: the old label from its annotated first-note time until 2.0 seconds, then the new label until the new clip ends. This means the early-removal gap still carries the latest triggered source's label. It specifies the construction's target, not a unique physical instantaneous chord. Report complete supported-duration accuracy and post-2-second new-source duration accuracy separately, plus post-2-second stable-interior switches with the inherited 0.1-second trim, alongside complete output and change records. Unsupported prefix and trailing padding remain outside these denominators.

## Oracle diagnostics and interpretation

Read neural $E$ at the frame nearest 2.0 seconds as a diagnostic only. These are model pulse scores, not probabilities. For projection, define the common interval from the new source's mapped latest XML note onset to the old source's original tail-fade start. Average only frames whose entire 8,192-sample window at 22,050 Hz lies inside that interval; the half-window is $4096/22050$ seconds. Use identical frame support across conditions. Empty projection support is null, distinct from a missed native event. Save each clip's whole-recording tuning estimate. Exact E/P ties use the original class order's first index.

The `at_remove` and `early_remove` waveforms at 44.1 kHz are exactly equal from 2.0 seconds onwards. Geometric window support does not prove independence after resampling. Projection differences can reflect resampling or whole-recording preprocessing, including tuning; neural scores can depend on context. These do not isolate a network component. The retain-versus-at contrast measures the entire continuation/removal intervention. Subtracting the early-versus-at contrast does not isolate a pure ringing effect. Oracle scores are not a prediction grid, recognition result or truth-free selection rule.

## Reporting, stopping and cost

Preserve all pairs, conditions, missed events and null supports. Report descriptive paired differences by directed pair, instrument and the A2/E1 fingering families. Root-shift pairings connect the previous 22 groups into these two families; do not treat those groups or reused sources as independent replicates or report significance tests.

If there are no relevant errors or differences, or differences arise only from detection opportunity or truncation, this construction does not support the proposed mechanism. Do not change timing or mixing ratios to induce errors. Integrity failures stop interpretation until resolved and recorded. No outcome promotes a recognizer or establishes generalization to unexposed recordings.

Record rendering, I/O, resampling, features, neural inference, decoding, oracle/evaluation and independent audit costs, including loading and warm-up. Separate shared from method-specific costs without double counting. This study reuses exposed source audio but processes newly rendered mixtures; report that scope rather than claiming a fresh-data confirmation.
