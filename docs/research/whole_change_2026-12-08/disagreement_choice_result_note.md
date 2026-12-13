# Disagreement supervision still loses true changes

Learning which of two disagreeing chord candidates to choose did not meet the sequence goal. The declared both-margin learner reduced Klangio accuracy, increased stable-region switches in both datasets, and lost previously matched changes despite improving IDMT accuracy.

The [fixed study](disagreement_choice_protocol.md) compared the top neural and projection labels using an intercept and nonnegative weights on their opposing margins. Agreements retained their label; disagreements selected projection only when the fitted score was positive. All 24 fits under the [separate R2 numerical procedure](disagreement_choice_r2_protocol.md) passed the fixed acceptance criteria, with maximum projected KKT residual $8.98\times10^{-9}$. Numerical acceptance establishes that these fits meet the prescribed conditions, not that their outputs meet the research goal.

The table compares complete outputs with the original neural recognizer. Accuracy measures correct supported duration; lost identities count original labelled and timing-only reference matches individually.

| Dataset | Accuracy (%), original → both | Stable switches, original → both | Lost labelled / timing identities |
| --- | ---: | ---: | ---: |
| Klangio | 93.0213 → 92.2223 | 233 → 316 | 49 / 30 |
| IDMT | 65.1039 → 68.9019 | 2,103 → 2,475 | 50 / 29 |

IDMT gained 61 new labelled matches while losing 50 originals; its net increase of 11 does not preserve those lost changes. Klangio gained nine labelled matches while losing 49. The unchanged requirement to preserve every original identity therefore fails in both datasets.

The projection-margin weight was exactly zero in all five fold fits and the all-real fit. Both and E-margin produced identical hard outputs across all 1,122 instances; their conditional cross-entropy differences were numerical. E-margin still needs projection to nominate the competing label, and uses the neural score of that label. Zero weight is specific to this penalized fit: the [unpenalized P-direction gradients](../../../results/whole_change/disagreement_choice_r2/fits/) remained negative. The result therefore does not establish added value from the projection margin under this fixed loss, penalty and monotonic model; it does not show that projection information is absent.

The [complete eight-output comparison](../../../results/whole_change/disagreement_choice_r2/evaluation/summaries.json) retains intercept-only, E-margin, P-margin, both, raw E/P, and the previous full and two-candidate calibration outputs. Restricting the previous calibration to two candidates also failed the complete-output criteria in both datasets. No ablation replaces the declared primary learner.

On 704 constructed clips, both reached 99.4815% accuracy, one stable switch and 695 labelled matches. Projection alone remained better on all three measures: 99.5503%, zero and 703. These constructions never trained the models and remain dependent through 22 fingerings and 88 source recordings.

The real-data comparison used 418 files with source-group out-of-fold fitting; related channels and piece versions were excluded together. All material was already exposed, including the 26 retained zero-support files and unchanged disputed labels. These development results constrain this fixed choice family, not learned combination generally.

R2 preparation, fitting/prediction and evaluation took 1.83, 9.06 and 14.34 seconds. Its [independent audit](../../../results/whole_change/disagreement_choice_r2_audit/run.json) passed in 14.06 seconds without refitting. The earlier [R1 numerical failure](../../../results/whole_change/disagreement_choice_failure_audit/run.json) remains separate: preparation, interrupted fitting/prediction and failure audit took 1.58, 2.00 and 1.40 seconds, without outcome evaluation. These cached costs exclude acoustic and neural extraction.
