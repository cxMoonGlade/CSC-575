# Testing seventh templates

The preceding controlled study found that minor-seventh chords often selected a different root even when their same-root quality margin was positive. This extension asks whether modelling the seventh before reducing predictions to major/minor labels can recover those roots.

The candidate adds twelve dominant-seventh and twelve minor-seventh templates to the existing 24 triads. Each template has equal nonzero weights and unit length. A major label receives the larger of its triad and dominant-seventh scores; a minor label receives the larger of its triad and minor-seventh scores. Pooling happens before the original 25-state decoder, so changing the internal template at the same output label has no transition cost. Projection features, normalization, silence handling and the output vocabulary stay fixed.

## Ideal prediction and competing explanation

For ideal Cm7 with root, fifth and seventh strengths of 1 and third strength α, C minor and E♭ major triads tie. The added Cm7 template uses all four active pitch classes. On the tested ideal grid, its pooled C-minor score exceeds every other output-label score. Tests record ties and reference membership separately from deterministic predictions.

This advantage need not extend to arbitrary chords. C6 and Am7 have the same pitch-class set. Identical chroma cannot distinguish these labels, and the expanded templates can favour the minor-seventh interpretation of a major-sixth input. Major-sixth sequences therefore serve as a specific failure test.

## Development and confirmation

Both template sets select their own switching penalty from the original eleven-value grid on the original 864 synthetic development sequences, using duration-weighted chord accuracy. Ties within `1e-12` choose the smaller penalty. Both selected **λ = 0.25**. Previous confirmation banks 2–5 are excluded. The new manifest, source files and configurations were frozen before development; choices were frozen before rendering new confirmation audio.

| Collection | Source banks | Conditions | Sequences |
|---|---|---|---:|
| Primary | 6–9 | Third `{1, 0.5, 0.25}`; seventh `{0, 1}`; root position | 1,728 |
| Strength/voicing stress | 10–11 | Third `{0.125, 0.75}`; seventh `{0.5, 1.5}`; original or raised root | 1,152 |
| Major-sixth test | 10–11 | Root, third, fifth and sixth all 1; original or raised root | 288 |

Every collection crosses twelve tonics, three register bases and two timbres. Eight-second sequences retain the earlier envelope model and event-duration design, with new phases, decay parameters and duration assignments. Raising the root moves that component up twelve semitones; the generator also changes its phase because phase seeds depend on MIDI pitch. The stress comparison thus measures these generated voicings, not an isolated phase-preserving transposition. Strength pairs retain identical component waveforms.

The primary acceptance rule requires higher calibrated full-duration chord accuracy and lower seventh-present interior root error. Triad-only interior root error and overall interior quality error may each increase by at most 0.5 percentage points. Stress and major-sixth results are reported separately and do not select parameters. All source-bank effects are retained. These are descriptive comparisons over the specified synthesis grid; frames and derived conditions are not independent samples.

Scores and margins use each method's own pooled emissions. Root error includes predicted `N`; quality error requires the correct root. Interior scoring trims 0.216 seconds from each event end. Raw, shared-penalty and independently calibrated predictions remain separate.

## Recorded guitar

The same fixed candidate was calibrated separately on 119 GuitarSet development recordings, before an exploratory revisit of the previously used fast-IDMT collection. The triad and pooled methods selected penalties 4 and 2. These values are separate from the synthetic calibration. The [guitar results](guitar_notes.md) report all comparisons, including the calibrated regression. No parameters were revised after that revisit.

The machine-readable [protocol](../../../results/seventh_extension/protocol.json), [manifest](../../../results/seventh_extension/manifest.json) and [selection](../../../results/seventh_extension/selection.json) are the authoritative experiment records. This note explains their rationale. The experiment implements one template ablation within the existing project; it introduces no new literature or priority claim.
