# Seventh templates on recorded guitar

The fixed pooled-template candidate improved raw major/minor accuracy but reduced accuracy after sequence decoding. Independently calibrated penalties were 4 for the triad baseline and 2 for the candidate. At these penalties, accuracy fell from 78.02% to 76.95% on GuitarSet development and from 67.80% to 66.78% on the exploratory fast-IDMT revisit. The candidate therefore did not improve the calibrated recognizer on either collection.

## Comparison

Both methods used the unchanged settings in [`configs/note_projection.json`](../../../configs/note_projection.json) and the same cached projection chroma. The baseline retained 24 unit-length major/minor triads. The candidate added 12 dominant-seventh and 12 minor-seventh templates, with equal pitch-class weights and unit length. Each output label received the larger of its triad and corresponding seventh cosine scores before decoding. Dominant sevenths mapped to major; minor sevenths mapped to minor. Output remained the existing 24 major/minor labels plus `N`. The silence gate and 25-state switching rule were unchanged.

The 119 GuitarSet development recordings came from progression families 1 and 2. All files entered the run; 111 contained scoreable intervals, totalling 2,192.50 seconds. Progression-3 audio and annotations were excluded. The two methods independently selected a penalty from `{0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64}` by pooled correct duration divided by scoreable duration. Ties within `1e-12` selected the smaller penalty. The candidate, grid and selection rule were fixed before scoring; the grid was not refined.

The primary chord score includes supported reference `N`. Root accuracy excludes reference `N` and counts predicted `N` on a chord as wrong. Same-root quality error duration covers a correct root with wrong major/minor quality; its rate divides this duration by supported chord duration. The saved results also give quality accuracy conditional on a correct root. Unsupported labels and annotation gaps are excluded using the existing evaluator.

## GuitarSet development

| Templates | Decoder | Penalty | Chord accuracy | Root accuracy | Same-root quality error |
|---|---|---:|---:|---:|---:|
| Triad | Raw | — | 63.82% | 69.83% | 131.65 s (6.00%) |
| Pooled 48 | Raw | — | 64.73% | 70.64% | 129.58 s (5.91%) |
| Triad | Shared | 4 | 78.02% | 79.54% | 33.27 s (1.52%) |
| Pooled 48 | Shared | 4 | 76.67% | 78.83% | 47.42 s (2.16%) |
| Triad | Calibrated | 4 | 78.02% | 79.54% | 33.27 s (1.52%) |
| Pooled 48 | Calibrated | 2 | 76.95% | 78.80% | 40.49 s (1.85%) |

The raw gain was 0.91 percentage points. Independent calibration narrowed the candidate's deficit relative to shared penalty 4, but left a 1.07-point chord-accuracy deficit. At the calibrated penalties, other-root errors increased by 16.29 seconds and same-root quality errors increased by 7.23 seconds. These are development-set comparisons, including the data used to select each penalty. [Full grid](../../../results/seventh_guitar/development_grid.csv), [summary](../../../results/seventh_guitar/development/summary.csv) and [recording results](../../../results/seventh_guitar/development/per_recording.csv) retain all conditions.

## Exploratory fast-IDMT revisit

The frozen choices were applied once to the previously evaluated 64 acoustic-microphone fast recordings. Of these, 59 contained scoreable intervals. The primary denominator was 1,063.79 seconds, comprising 936.94 seconds of supported chords and 126.85 seconds of reference `N`. This collection had already informed earlier project analysis; its scores describe a revisit of existing material.

| Templates | Decoder | Penalty | Chord accuracy | Root accuracy | Same-root quality error |
|---|---|---:|---:|---:|---:|
| Triad | Raw | — | 57.96% | 69.52% | 49.64 s (5.30%) |
| Pooled 48 | Raw | — | 59.17% | 70.72% | 47.97 s (5.12%) |
| Triad | Shared | 4 | 67.80% | 78.32% | 27.41 s (2.93%) |
| Pooled 48 | Shared | 4 | 65.95% | 74.97% | 15.74 s (1.68%) |
| Triad | Calibrated | 4 | 67.80% | 78.32% | 27.41 s (2.93%) |
| Pooled 48 | Calibrated | 2 | 66.78% | 76.17% | 18.16 s (1.94%) |

The raw gain was 1.21 percentage points. At the calibrated penalties, the candidate reduced same-root quality errors by 9.26 seconds while adding 20.10 seconds of other-root errors. Chord accuracy fell by 1.02 points and root accuracy by 2.15 points. The quality-error reduction therefore did not yield better chord recognition. The frozen candidate and penalties were retained throughout this pass. [Summary](../../../results/seventh_guitar/idmt_fast/summary.csv) and [recording results](../../../results/seventh_guitar/idmt_fast/per_recording.csv) include boundary and error-component metrics.

## Timing and reproduction

The run reused projection arrays only after checking audio hashes, the original configuration and source hashes, metadata, and compressed-array hashes. The runner rejects a missing cache instead of extracting new features. Timings below cover scoring, decoding and interval construction from already loaded chroma on one numerical thread. Audio loading, resampling, tuning, spectral features, note projection, cache loading, metric calculation and result writing are excluded. Full audio-to-label runtime was not measured in this extension.

| Collection | Templates | Raw | Shared | Calibrated |
|---|---|---:|---:|---:|
| GuitarSet, 119 files | Triad | 0.0387 s | 0.3440 s | 0.3439 s |
| GuitarSet, 119 files | Pooled 48 | 0.0440 s | 0.3487 s | 0.3491 s |
| Fast IDMT, 64 files | Triad | 0.0204 s | 0.1705 s | 0.1705 s |
| Fast IDMT, 64 files | Pooled 48 | 0.0226 s | 0.1734 s | 0.1729 s |

The triad baseline exactly reproduced all 1,309 prior GuitarSet grid cells, all 357 development prediction/metric checks and all 192 IDMT prediction/metric checks. The maximum duration-component difference was zero. Development sources, inputs, choices and result hashes were saved by `2026-12-03T09:35:23.615629+00:00`, before the IDMT preflight at `2026-12-03T09:37:42.552939+00:00`. Final hash checks passed for both stages. The [protocol](../../../results/seventh_guitar/protocol.json), [selection](../../../results/seventh_guitar/frozen_selection.json), [development completion record](../../../results/seventh_guitar/development_complete.json) and [IDMT completion record](../../../results/seventh_guitar/idmt_fast/complete.json) preserve the evidence.

The [runner](../../../chordrec/seventh_guitar.py) uses separate development and IDMT commands. Reproduction requires the previously generated, verified cache and a new output directory:

```bash
.venv/bin/python -m chordrec.seventh_guitar development --output results/seventh_guitar_repeat
.venv/bin/python -m chordrec.seventh_guitar idmt --output results/seventh_guitar_repeat
```

The targeted template, calibration and runner tests passed: 55 tests. The original projection configuration and previous result files were preserved. This experiment evaluates one fixed template expansion with the existing representation and output task; fresh recordings would be needed to assess generalization of a later revised method.
