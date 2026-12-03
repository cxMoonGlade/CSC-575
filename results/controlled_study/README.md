# Controlled chord study

Completed on December 3, 2026. The study varies third strength and minor-seventh presence while holding the other note components fixed. All 864 development sequences were scored before the choices were frozen; the 1,728 confirmation sequences come from four different source banks. The [protocol](../../docs/research/finalization_2026-12-03/synthetic_protocol.md) defines pairing, waveforms and metrics.

## Findings

The synthetic development choices are λ = 0 for Long STFT and 0.25 for projection, NNLS and ideal inputs. GuitarSet calibration is a separate experiment and selected 4 for all three audio representations.

Within the defined event interiors, raw and calibrated same-root quality errors are zero. All corresponding triad-only predictions are correct. Added sevenths reduce mean quality margins while increasing competing-root errors. Ideal minor-seventh inputs have tied maximizing templates, so deterministic ideal-label accuracy is not an upper bound on audio accuracy.

Shared λ = 4 introduces interior quality errors. Synthetic calibration removes these errors but retains full-duration quality-error rates of 2.30%, 2.10% and 2.10% for Long STFT, projection and NNLS, outside the interiors. A lower same-root quality-error rate alone can reflect errors moving to another root. The [main README](../../README.md) and [final report](../../report/final_report.pdf) interpret both categories together.

## Files

| File or directory | Contents |
|---|---|
| `design.json`, `configuration.json`, `manifest.json` | Fixed conditions, front-end settings and all sequence assignments. |
| `protocol.json`, `source_snapshot/` | Pre-run hashes, source and environment. |
| `ideal_vectors.csv` | All 144 static ideal conditions, theoretical margins and maximizing sets. |
| `development_candidates.csv` | Complete fixed-grid comparison on development banks. |
| `development_per_sequence.csv`, `selection.json` | Per-sequence development scores and frozen choices. |
| `confirmation_started.json`, `completed.json` | Confirmation chronology and evidence hashes. |
| `confirmation_per_sequence.csv` | 82,944 duration-weighted rows, including both reference qualities and full/interior regions. |
| `confirmation_summary.csv` | Results by method, decoder, quality, region, timbre, third and seventh. |
| `confirmation_by_register.csv`, `confirmation_by_bank.csv` | The same comparisons separated by register or source bank. |
| `paired_contrasts.csv` | 41,472 matched seventh-present minus seventh-absent contrasts. |
| `transitions.csv` | Label-aware root/quality change matches, misses and false switches. |
| `figures/`, `figures_all/` | Interior and full-duration curves, exact plot data and pooled error tables. |
| `example_tracks/`, `demo/` | Preselected reference/prediction intervals and playable paired audio. |
| `development_costs.json`, `confirmation_costs.json` | Stage wall times and per-sequence synthesis/front-end costs. |

Each sequence lasts eight seconds and has four seconds per reference quality. Interior scoring trims `8192 / (2 × 22050) + 0.03` seconds from each event end, retaining 4.547846 seconds per sequence (56.85%). Errors use exact midpoint-frame-cell overlap with these intervals. A root error includes prediction `N`; a quality error requires the correct root. Acoustic margins use the reference root and therefore do not assert that the reference chord wins over all 24 templates.

Transition matches require the same ordered before/after labels within 100 ms. This differs from the label-independent boundary metric in the recorded-guitar comparison. Frames and treatment variants are not independent replicates; the tables describe the finite factorial grid.

## Reproduction

From the repository root, use a new output directory and a separate local feature cache:

```bash
.venv/bin/python -m chordrec.controlled prepare --output results/controlled_repeat
.venv/bin/python -m chordrec.controlled development --output results/controlled_repeat --cache /tmp/chord-repeat-cache
.venv/bin/python -m chordrec.controlled confirmation --output results/controlled_repeat --cache /tmp/chord-repeat-cache
.venv/bin/python -m chordrec.controlled_figures --results results/controlled_repeat --output results/controlled_repeat/figures
.venv/bin/python -m chordrec.controlled_figures --results results/controlled_repeat --output results/controlled_repeat/figures_all --region all
.venv/bin/python -m chordrec.controlled_demo --study results/controlled_repeat
```

The runner uses one numerical thread. The recorded development and confirmation stages took 198.71 and 369.42 seconds with no cache hits. These totals include synthesis, extraction, decoding, scoring and cache construction; they are not comparable with cached decoder-only timings. Synthesis and each front end have separate counters; decoding, scoring and file handling remain in the stage total. Full waveforms are regenerated from the design, with selected examples embedded in the player. Feature caches remain local.

The [independent check](../../docs/research/finalization_2026-12-03/controlled_validation.json) verifies all aggregates and pairings, frozen choices, ideal ties, and 288 interval-scoring comparisons from six predetermined sequences. No confirmation result was used to change the design, representations or penalties.
