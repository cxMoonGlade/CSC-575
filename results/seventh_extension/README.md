# Seventh-template experiment

Adding seventh templates recovered roots in the controlled triad/seventh sequences, but reduced accuracy on recorded guitar and failed on major-sixth inputs. The candidate remains a separate experiment; the default recognizer retains triad templates.

## Results

Both methods use the same projection chroma. The candidate, Pooled 48, compares 48 unit-length templates: 24 triads, 12 dominant sevenths and 12 minor sevenths. Each major/minor output receives the maximum of its two template scores before the existing decoder. The [design notes](../../docs/research/seventh_extension_2026-12-03/protocol_notes.md) explain calibration and the controls.

| Synthetic collection | Sequences | Triad accuracy | Pooled 48 accuracy | Change |
|---|---:|---:|---:|---:|
| Primary confirmation | 1,728 | 79.91% | 96.21% | +16.30 pp |
| Strength/voicing stress | 1,152 | 57.31% | 96.42% | +39.11 pp |
| Major-sixth test | 288 | 57.75% | 0.00% | −57.75 pp |

All scores cover the full eight-second sequences. Both methods selected λ = 0.25 on the original 864 development sequences. The new primary sequences used four fresh phase/envelope banks; their accuracy gains ranged from 16.25 to 16.39 percentage points. The stress and sixth tests used two additional banks and did not select parameters.

Seventh-present interior root error fell from 35.09% to zero in the primary collection. Triad-only interiors stayed correct. Full-duration quality error nevertheless increased from 1.83% to 2.24%; these errors occurred outside the trimmed interiors. The stress collection retained 0.11% interior quality error.

![Calibrated synthetic accuracy and error components](figures/synthetic_calibrated.png)

With calibrated decoding, major-sixth inputs exposed a systematic failure: every scored frame selected the wrong root. C6 and Am7 share a pitch-class set; chroma alone cannot distinguish identical activations assigned these two labels. Expanding the templates to include minor sevenths without modelling sixth chords favoured that interpretation throughout this test.

Separate GuitarSet development calibration selected λ = 4 for triads and λ = 2 for the candidate. Development accuracy fell from 78.02% to 76.95%. On the exploratory fast-IDMT revisit, accuracy fell from 67.80% to 66.78%: same-root quality errors decreased by 9.26 seconds, while other-root errors increased by 20.10 seconds. The [recorded-guitar analysis](../../docs/research/seventh_extension_2026-12-03/guitar_notes.md) gives raw, shared and calibrated results. These findings favour retaining the original model for recorded guitar. A useful next question is whether note register or bass evidence, retained before octave folding, can distinguish the competing interpretations.

![Recorded-guitar changes relative to triad templates](figures/recorded_guitar_changes.png)

## Listen and reproduce

The [audio demonstration](demo/playback.html) shows a triad sequence, its seventh-added counterpart and a major-sixth sequence. These examples were chosen before inspecting the confirmation results. Select raw, shared or calibrated decoding; click the timeline to seek. Audio is embedded in the HTML.

The [summary](summary.csv), [conditions](by_condition.csv), [source banks](by_bank.csv), [per-sequence measurements](per_sequence.csv) and [transition measurements](transitions.csv) retain the full comparison. Results are descriptive over this synthesis grid. The primary acceptance rule concerns the primary collection; it does not establish performance on other chord types or recordings.

The confirmation run took 156.37 seconds on one numerical thread, including 47.18 seconds of synthesis and 63.14 seconds of feature extraction. The total also includes scoring, evaluation, hashing and file output; it is not an inference benchmark. Recorded-guitar timings cover cached features only.

Reproduction uses a new output directory and the verified original development cache:

```bash
.venv/bin/python -m chordrec.seventh_study prepare --output results/seventh_repeat
.venv/bin/python -m chordrec.seventh_study development --output results/seventh_repeat
.venv/bin/python -m chordrec.seventh_study confirmation --output results/seventh_repeat --confirmation-cache /tmp/seventh-repeat-cache
.venv/bin/python -m chordrec.seventh_figures --study results/seventh_repeat --output results/seventh_repeat/figures
.venv/bin/python -m chordrec.seventh_demo --study results/seventh_repeat
```

The [independent audit](../../docs/research/seventh_extension_2026-12-03/checks.json) reconstructs aggregate results and checks the frozen acceptance rule. [Language and evidence notes](../../docs/research/seventh_extension_2026-12-03/language_audit.md) document the writing review separately.
