# Cell-based readouts lower loss but fail the sequence goal

The predeclared combined-cell candidate failed the complete output criteria on both datasets. It lowered group-mean cross-entropy relative to both cell single-source heads on Klangio, but not IDMT. Cell-based neural-feature and combined heads had lower CE than their point counterparts. The candidate nevertheless lost accuracy and original changes relative to E.

The [fixed study](cell_identity_protocol.md) used one frozen representation F: the 768-dimensional input to the first chord-branch GRU. Chroma was the existing 12-dimensional projected representation. Point and complete-cell mean inputs were crossed with F, chroma and their combination, using the same mixed reference targets and regularized linear softmax heads. The combined-cell head remained the sole candidate.

All 418 exposed recordings and 24 classes were retained. Each of 145 source groups was held out once, giving 870 fits; related channels, instruments and tempi stayed together. Training transformations and heads excluded the held-out group. All 26 zero-reference files and six zero-reference groups remained included. Reported CE averages use 81 defined Klangio groups and 58 defined IDMT groups; undefined losses remain null.

| Readout and input | Klangio group CE | IDMT group CE |
| --- | ---: | ---: |
| Point F | 1.036532 | 2.839165 |
| Point chroma | 0.675160 | 1.457065 |
| Point F+chroma | 0.696473 | 1.757844 |
| Cell F | 0.654035 | 1.689901 |
| Cell chroma | 0.649402 | 1.472632 |
| **Cell F+chroma: candidate** | **0.637663** | **1.482471** |

Each point/cell comparison refits its whitening and head, so it does not isolate averaging. Chroma-cell was slightly worse than chroma-point on IDMT. The candidate beat both cell single sources only on Klangio; on IDMT it exceeded chroma-cell CE by 0.009839. Thus the prescribed evidence for combining sources did not hold in both cohorts. No ablation was promoted after evaluation.

Complete outputs were compared with the original joint model E on the same reference support, including the initial N prefix. Accuracy is supported-duration accuracy. Lost identities are original reference matches, not net changes in match counts.

| Cohort | Accuracy: E → candidate (%) | Stable switches: E → candidate | Lost labelled IDs | Lost timing IDs |
| --- | ---: | ---: | ---: | ---: |
| Klangio | 93.0213 → 87.9867 | 233 → 1,766 | 644 | 254 |
| IDMT | 65.1039 → 62.0342 | 2,103 → 4,263 | 204 | 73 |

Correct duration fell by 481.588 seconds on Klangio and 126.795 seconds on IDMT. Keeping event times fixed therefore did not preserve chord-change identities after the new labels were merged. [Complete summaries](../../../results/whole_change/cell_identity_r3/evaluation/summaries.json) retain all eight methods, populations, source groups and original-match losses.

These findings concern one fixed local representation, linear-head family, penalty and readout design on exposed material. They do not show that all neural representations lack useful complementary information, or identify pulse supervision as the cause of earlier errors. The held-out groups do not undo prior representation/corpus exposure; some classes occur in only two source groups.

The [independent audit](../../../results/whole_change/cell_identity_fit_audit_r3/run.json) passed for all 870 models, 2,508 predictions and 3,344 metric rows. [Numerical recovery](cell_identity_numerical_status_note.md) remains separate. R3 fitting/prediction took 830.06 seconds. The [cost and storage ledger](../../../results/whole_change/cell_identity_cost_storage/run.json) records 1,515.97 process/test-wall seconds across producers, failures, audits and validations, plus 0.62 seconds of bookkeeping, and 24.40 GiB of study files. These are not elapsed workflow or deployment inference costs; cached chroma excludes its original extraction.
