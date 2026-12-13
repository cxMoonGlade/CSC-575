# Projection helps the sequence model, but original changes are lost

Projection improved the [fixed sequence model](structured_sequence_protocol.md), but the joint candidate failed against original E. Group-mean expected block negative log-likelihood per positive cell decreased in both datasets, including every valid single-group omission.

| Dataset | Valid groups | Neural sequence | Neural + projection | Difference |
| --- | ---: | ---: | ---: | ---: |
| Klangio | 81 | 0.194413 | 0.183752 | −0.010661 |
| IDMT | 58 | 0.820291 | 0.798713 | −0.021578 |

All 418 exposed recordings, 145 source groups, 26 zero-reference files and six null-loss groups retained their original five-fold assignments. Ten models and 836 paths preceded held-out evaluation. The models shared E and training; the joint model added the centered projection transition term.

Full-output scoring followed primary success. Losses count original matched reference identities, not net match changes.

| Dataset | Output | Accuracy (%) | Stable switches | Lost labelled / timing IDs |
| --- | --- | ---: | ---: | ---: |
| Klangio | Original E | 93.0213 | 233 | 0 / 0 |
| Klangio | E sequence | 91.9895 | 65 | 43 / 66 |
| Klangio | E+P sequence | 92.1132 | 63 | 37 / 58 |
| IDMT | Original E | 65.1039 | 2,103 | 0 / 0 |
| IDMT | E sequence | 54.8133 | 252 | 259 / 532 |
| IDMT | E+P sequence | 55.0133 | 220 | 257 / 517 |

Projection improved accuracy, stable-switch counts and original-match retention relative to the same E sequence model. Nevertheless, the joint candidate lost 86.861/416.803 correct seconds on Klangio/IDMT relative to original E, alongside the identity losses. Thus its conditional probe-loss advantage did not establish change preservation. Neither sequence model met the complete goal; no candidate proceeds to fresh confirmation.

[Conditional summaries](../../../results/whole_change/structured_sequence/evaluation/summary.json) and [full outputs](../../../results/whole_change/structured_sequence/full_output/summary.json) retain all groups. Independent [conditional](../../../results/whole_change/structured_sequence_audit/run.json) and [complete-output audits](../../../results/whole_change/structured_sequence_output_audit/run.json) passed. [Recorded costs](../../../results/whole_change/structured_sequence_output_audit_cost_supplement.json) were 33.55 process-wall seconds plus 6.14 seconds of tests, excluding earlier extraction and scoring.
