# Comparing and Combining Chord Recognition Methods

Christopher Xu · CSC475/575 · Working experiment plan · 4 December 2026

This is the planning snapshot from before implementation. The [completed study](../../../results/strumming_comparison/README.md) records the final data policy, frozen comparison and results, including changes to the initial interpretation of within-chord switches.

## Research question

Can complementary chord and boundary estimates be combined to reduce false chord changes while preserving real changes in guitar recordings?

The study will first establish where existing methods agree and differ, then test a combination suggested by those differences. Complementarity and successful combination are separate questions. The completed seventh-tone experiments remain prior results; this document plans the next study.

## Initial comparison

| Method | Purpose |
| --- | --- |
| Projection features, triad scores and calibrated Viterbi | Existing continuous-recognition baseline |
| The same features and triad templates, with automatic onset segmentation, segment averaging, segment-wise argmax and repeated-label merging | Test what simple event segmentation contributes |
| Released joint strumming/chord model with repeated-label merging | Compare an existing learned system [1] |

All methods will receive the same recordings and produce timed major/minor labels. Each method's settings will be selected on development recordings. The first two share acoustic features to isolate temporal processing. The learned system supplies a complete-system comparison; its differences cannot be attributed to one component. The initial task is offline, and boundary error measures timestamp agreement rather than response latency.

## Data and scoring

Start with 6–8 paired phone/pickup recordings selected from annotation structure before viewing predictions. Include repeated strums and genuine chord changes. Check a sample of event annotations against the audio before defining continuous reference intervals. Score supported major/minor reference intervals; exclude rests, uncertain spans and unsupported regions using the same annotation-based mask for every method. This pilot is for development. Both channels and related excerpts from one performance stay together in every split.

The public model's training recipe uses its named test split for validation [2]. Resplitting those recordings can reserve labels from our new method development, but does not make the pretrained model independently tested. A later confirmation of generalization requires unused recordings or a clean retraining split. The confirmation source remains to be chosen before evaluating the combined method.

Report four outcomes on a common reference mask:

- Predicted label changes per minute of retained constant-label reference time, after excluding 100-ms neighbourhoods of true boundaries and gap edges.
- Recall of real changes, with one-to-one matching within 100 ms and the correct ordered pair of chord labels.
- Signed and absolute boundary errors for matched changes, alongside the number missed.
- Duration-weighted chord accuracy, retaining predicted `N` as an error on a reference chord.

Show recording-level paired differences and smoothing trade-offs. Frames and paired channels are repeated observations, not independent recordings. Measure full audio-to-interval runtime, including every branch required by a combination; report model loading separately.

## From comparison to combination

For each pair of methods, measure durations where both labels are correct, only one is correct, or both are wrong. Inspect repeated strums, true changes and sustained errors separately. Reference-guided selection can reveal potential label complementarity, but is only a diagnostic: a usable selector must rely on audio, model scores and the permitted context.

Choose one combination after the pilot. If label accuracy and boundary placement differ, test exchanging their sources. If errors concentrate around repeated strums, test onset-conditioned aggregation with persistent harmonic evidence. Check score scales before combining outputs. Include a simple averaging or selection rule where the outputs permit it.

For two selected components, compare the base system, each component alone and both together, holding the acoustic input and available context fixed. These ablations test whether the components help separately and in combination. Targeted audio interventions can then examine a suspected cause; error location alone does not establish one.

## Interpreting the result

A useful combination improves the false-change/recall/boundary-error trade-off while maintaining chord accuracy, or achieves comparable quality at lower total cost. Choose the primary comparison and acceptable trade-offs on development data before confirmation.

If complementary predictions cannot be combined successfully, examine selector errors, score mismatch and conflicting temporal decisions. If errors overlap, identify the shared failure conditions. A negative result concerns the tested methods, combination and recordings; it does not rule out other combinations. If a simple baseline performs equally well, retain it.

The first deliverables are a paired comparison table, shared playback timelines and an error analysis that motivates one candidate combination. No new-model results are available yet.

## Sources

[1] S. Murgul, J. Schimper and M. Heizmann. *Joint Transcription of Acoustic Guitar Strumming Directions and Chords*. ISMIR 2025. [Paper, §§2–6](https://arxiv.org/html/2508.07973v1); [implementation](https://github.com/Klangio/guitar-strumming-transcription). Paper-specific applicability is recorded in the [existing source audit](../recent_chord_literature_2026-11-15/guitar_and_systems.md).

[2] [Public training recipe](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/scripts/train_phone.py). The published checkpoint and the paper's best training configuration will be distinguished in the comparison.

