# Decoder calibration

The three front ends retain their existing feature settings. Each selects a switching penalty on the 119 GuitarSet development recordings (progressions 1 and 2). Selection maximizes pooled duration accuracy, including reference no-chord intervals, over the fixed grid `0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64`. Accuracies within `1e-12` of the maximum are tied; the smaller penalty wins. This rule was agreed before the sweep.

The protocol, input hashes and source snapshot precede the sweep. The selected penalties and development tables are frozen before opening the fast IDMT evaluation. GuitarSet progression 3 is not accessed. IDMT is an exploratory revisit of previously evaluated recordings. No grid refinement is planned.

Raw labels and the shared penalty of 4 remain comparison conditions. Available archived predictions must match in label sequence and boundaries; archived development scores for projection and NNLS must match within `1e-7` seconds. The existing decoder retains its normalization, silence handling and tie rules. Selection uses exact midpoint-cell durations, checked against the interval evaluator.

The run uses CPU inference and one numerical thread. A local cache preserves the extracted arrays and verifies audio, configuration, source and array hashes before reuse. Cached decoding times are not compared with earlier full-inference timings.

## Results

All three representations selected a penalty of 4. The selection was frozen at `2026-12-03T07:56:08Z`, before the IDMT stage. The selected decoder therefore reproduces the existing shared-penalty results.

| Representation | Selected penalty | GuitarSet development accuracy | Fast IDMT accuracy | Fast IDMT same-root quality error |
| --- | --- | --- | --- | --- |
| Long STFT | 4 | 71.9654% | 64.6978% | 19.0736 s |
| Projection | 4 | 78.0249% | 67.8021% | 27.4148 s |
| NNLS | 4 | 78.3656% | 66.9521% | 37.6655 s |

The projection–Long STFT quality-error gap remains 8.3412 s. Representation-specific selection on this development set did not change the comparison. This result concerns the fixed grid and pooled GuitarSet accuracy; it does not establish an optimal penalty for IDMT or eliminate sequence-dependent decoder effects.

Archive checks reproduced 238 GuitarSet and 384 IDMT prediction tracks. Projection and NNLS also reproduced all 238 archived development recording scores. Across 271 aggregate metric checks, the largest absolute difference was `5.69e-14`. Seven calibration tests passed, covering interval scoring, ties, progression exclusion, frozen evidence, archived tracks and cache integrity.

The main outputs are:

- `results/decoder_calibration/protocol.json`: prespecified grid and source/input hashes.
- `results/decoder_calibration/development_grid.csv`: all 33 representation–penalty combinations.
- `results/decoder_calibration/frozen_selection.json`: selected penalties and development-table hashes.
- `results/decoder_calibration/development/summary.csv` and `idmt_fast/summary.csv`: raw, shared and calibrated results.
- `results/decoder_calibration/archive_audit.json`: baseline comparisons and hashes of the archived evidence.

## Reproduction

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m chordrec.calibrate development --output results/decoder_calibration_repeat --cache /tmp/csc575-decoder-calibration-cache
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m chordrec.calibrate idmt --output results/decoder_calibration_repeat --cache /tmp/csc575-decoder-calibration-cache
```

The second command requires the first command to finish and rejects altered development evidence. Both commands reject an existing output for their stage.

## Language review

### Overall observations

The `nature-writing` and `academic-language-audit` skills were applied to the new module's comments and docstrings and to this note before integration. The wording describes selection and verification without claiming an accuracy improvement.

### Located findings

| Location and original wording | Issue | Evidence and effect | Priority | Conventional wording? | Action | Revision |
| --- | --- | --- | --- | --- | --- | --- |
| Module description: “Select decoder penalties on GuitarSet development data, then revisit IDMT.” | None | States the sequence and data roles directly. | Low | Yes; a concise module description. | Keep | Unchanged |
| Cache docstring: “Reuse only arrays whose inputs, implementation and saved bytes agree.” | None | Matches the hash checks. | Low | Yes; specifies the reuse condition. | Keep | Unchanged |
| Protocol note: “IDMT is an exploratory revisit of previously evaluated recordings.” | None | Defines the scope of the comparison. | Low | Yes; identifies the evaluation history. | Keep | Unchanged |
| Result interpretation: “Representation-specific selection on this development set did not change the comparison.” | None | All three selected penalties equal the existing penalty. | Low | Yes; reports the observed selection outcome. | Keep | Unchanged |
| Controlled-figure label: “Root error change (pp)” | Requires a defined contrast | A change needs a direction and denominator. | Medium | Yes, when the figure caption defines the contrast. | Retain label; define it in figure provenance | “Error rate with a seventh minus the paired triad rate, in percentage points; positive values mean more errors.” |

### Recommendations

The measured results are separate from the prespecified protocol. The text reports a completed calibration check rather than an accuracy improvement. No timing claim follows from cache reuse. No external citation claim was added in this technical note. These writing observations cannot establish whether text was generated by AI.

## Controlled-figure preparation

`chordrec.controlled_figures` reads the completed controlled-study summary. The main figure separates quality and timbre, with raw acoustic margins shown once. Two supplementary error figures separate the timbres and compare raw, shared and calibrated decoding. All figures retain the major/minor distinction. Root error includes no-chord predictions; quality error counts only the opposite quality at the correct root.

The vector PDFs and PNGs use a 6.8-inch full-width layout. Plot CSVs preserve the exact values; `provenance.json` records source and input hashes, metric definitions and the reproduction command. The default is the interior region. The sparse ideal input is an algebraic control; harmonic audio contains additional partials by construction.

The two writing skills were applied to labels, docstrings and metric descriptions. Fixture checks rejected missing pairs and decoder-dependent acoustic margins. Fixture plots were inspected visually under `/tmp`; they are not experiment results.

The completed confirmation run now supplies three figures each in `results/controlled_study/figures` (interiors) and `figures_all` (full duration). All six PNGs were inspected for label clipping and legend readability. Each folder contains exact plot values, a duration-pooled error table and provenance. The report table uses major/minor strata and raw/calibrated columns; the repository retains the shared-penalty comparison.

The interior statistics contain no negative same-root margin time, no quality-tie time, and no same-root quality errors for raw or calibrated predictions. Seventh tones increase root errors instead. The ideal minor-seventh results include deterministic choices among tied templates. Full-duration calibrated quality-error rates are 2.30%, 2.10% and 2.10% for Long STFT, projection and NNLS; these errors occur outside the retained interiors. Interior trimming retains 56.85% of sequence duration. A decrease in same-root quality error alone does not establish improved recognition when root error increases.

```sh
.venv/bin/python -m chordrec.controlled_figures --results results/controlled_study --output results/controlled_study/figures
.venv/bin/python -m chordrec.controlled_figures --results results/controlled_study --output results/controlled_study/figures_all --region all
```

For the four-page report, `--compact-margins` saves a 6.8 × 3.4 inch margin figure with unchanged fonts and explicit y ticks at 0, 0.1, 0.2 and 0.3. The report version is in `results/controlled_study/report_figures/final_margins.pdf` and `.png`, with provenance. Its plotting CSV is byte-identical to the original interior data. Visual inspection found no clipped labels or overlapping legends; the two existing figure sets retain their recorded hashes.
