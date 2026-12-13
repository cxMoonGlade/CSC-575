# Fixed-cell identity from frozen acoustic representations

Prospective protocol; frozen before new feature extraction and fitting. Following the [original plan](../strumming_comparison_2026-12-04/plan.md), test combined chord identification from local neural features and projected chroma over fixed cells. This does not attribute earlier errors causally to pulse supervision.

## Inputs and fixed comparisons

Use all 418 exposed natural recordings and 145 source groups. Preserve 26 zero-reference files, six zero-reference groups, all classes and existing annotations. Use F, the [verified](sustained_identity_source_feasibility_status.json) 768-dimensional first chord-GRU input. Freeze the pretrained backbone, normalization buffers and event locator. Extract F with the unchanged forward schedule and require exact original outputs, event arrays and CSVs, unchanged parameter/buffer hashes and finite captured tensors. Stop on mismatch. Keep the adapter's torch seed 0; seed 20261208 only orders recordings.

Cross point versus full-cell mean with F-only, chroma-only and concatenated F+chroma: six heads. Combined-cell is the sole candidate; no winning ablation replaces it. Chroma is the cached 12-dimensional projection, distinct from 24-template scores.

Cells span successive native times, last to audio duration; retain prefix N. Fail on nonpositive duration; repeated frame indices remain. F-point uses the original native frame index; fail on any index outside the original crop rather than clipping. F-mean integrates cropped 100-Hz frames as midpoint-bounded constant cells, with outer edges 0 and audio duration. Chroma uses its original midpoint cells: point lookup at the native event time, with exact-edge ties assigned right; mean integration over the complete event cell matches `projection_cells`. Do not L2-renormalize cell means. Save both readouts as [events,780], F first. Their acoustic supports remain different.

Freeze implementation, tests and complete input hashes before execution. Save all extracted/readout observations before `attach_targets` reads old n13 targets/references. Every head uses the same mixed class-coverage seconds t_jc; unsupported time contributes zero. Prefix support is reported separately and remains in full-output scoring.

## Training and prediction

Use leave-one-source-group-out fits over all 145 pooled groups: 870 fits, with related channels, instruments and tempi held out together. Each transform/head excludes its held-out group; that group's labels may train other fits. Keep old n13 folds/results unchanged; perform no all-real fit. [Coverage](../../../results/whole_change/sustained_identity_data_feasibility_final/logo_coverage.json) remains feasible, but classes supported by only two groups have limited diversity.

For each fit and input family, estimate mean and covariance from training inputs only. Weight each event by its complete cell duration normalized within its group, then average groups, including zero-reference groups. Compose covariance from group-centered covariances and between-group means. Use tol=eps*d*max(1,lambda_max), with float64 machine eps and d=768,12,780. Fail if lambda_min<−tol; retain eigenvalues >tol. Record rank/tolerance. Discarded directions map to zero at prediction: an extrapolation convention, not guaranteed invariance under training-only collinearity or near-cutoff redundancy.

Let h=[1,whitened(x)] and p=softmax(h Theta). Minimize

L = −sum_{training g:D_g>0} sum_{j,c in g} t_jc log(p_jc)/D_g + ||Theta||²_F/2,

where D_g=sum_{j,c in g}t_jc. Zero-support groups contribute zero data loss. Penalize all coefficients, including bias; whitening makes this the average training-group event-time logit-energy penalty. Use unbounded, zero-initialized L-BFGS-B, ftol=1e−12, gtol=1e−8, maxiter=1000. Require optimizer success and finite quantities. Use fixed GPU torch float64; acceptance uses a NumPy float64 objective/gradient recheck with gradient infinity norm ≤1e−6. Retain failures without backend retry.

Prediction uses only inputs and fitted transformations/coefficients: logit argmax with first-class-index exact ties, original times, N prefix and adjacent-label merging. Save every held-out score/path before evaluation. Add no smoothing or switching threshold.

## Evidence and costs

Primary evidence requires combined-cell group-mean held-out cross-entropy lower than both cell single-source heads by >1e−9 in each dataset; compare combined-point to interpret aggregation. Exclude undefined group losses from averages; retain nulls and counts. The complete goal additionally requires fewer stable switches, correct seconds ≥baseline−1e−9 and preservation of every original labelled/timing identity versus original E in each cohort. Use [central metrics](../../../chordrec/strum_metrics.py) with 0.1-second matching/stable margins. Probability gains alone do not suffice.

Measure extraction, I/O/storage, preprocessing, fitting, prediction, evaluation and audit. Recovery needs 3,480 segment forwards and approximately 15.54 GiB segment-plus-raw float32 payload before other artifacts; solver cost is unknown. These development comparisons require separately frozen fresh confirmation for generalization. Chroma is cached, so these costs exclude original projection extraction; confirmation must time both branches from audio to intervals, separately from this research capture workflow.
