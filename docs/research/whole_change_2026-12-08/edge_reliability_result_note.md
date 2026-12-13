# Projection change rank does not outperform the neural reliability control

Projection change ranks were above chance but below the neural change-versus-stay margin in both datasets, failing the [fixed reliability test](edge_reliability_protocol.md).

All 38,149 edges from 418 exposed recordings and 145 source groups were retained, including 26 zero-reference files. Primary A comprised original neural label changes with a singleton inherited N-top change pair. Correctness meant equality to the local ordered reference target; wrong identities at matched changes and stable-region false changes were negatives.

Both scores used identical targeted edges. AUC was defined within recordings containing both classes, then averaged equally over recordings within groups and over valid groups within datasets.

| Dataset | Defined groups / recordings | Paired edges: correct / wrong | Projection AUC | Neural-margin AUC |
| --- | ---: | ---: | ---: | ---: |
| Klangio | 26 / 42 | 454 / 378 | 0.718239 | 0.743833 |
| IDMT | 32 / 93 | 329 / 1,307 | 0.733379 | 0.743635 |

These 832/1,636 edges are the defined-AUC subsets. The full A inventories contained 3,075/4,413 candidates: 2,927/2,889 had targets and 148/1,524 had unknown targets. No full-support projection rank was missing. The requirement to pass every single-group omission also failed.

For correct N pairs without uniquely correct S identities, median projection ranks were 0.920863/0.864563, close to 0.922608/0.866600 when both were correct. Thus temporal evidence co-occurred with useful neural identities without outperforming N's margin. Secondary internal S-change candidates included 7/89 correct, 1,527/2,346 wrong and 5/1,012 unknown cases; this descriptive analysis cannot rescue A. Dataset pairs above are Klangio/IDMT. [Complete summaries](../../../results/whole_change/edge_reliability/annotations/summaries.json) retain all categories and original identity flags.

The [independent audit](../../../results/whole_change/edge_reliability_audit/run.json) confirmed the scores, targets and summaries. This rejects the specified scalar comparison, not all conditional complementarity. No threshold or policy was selected. [Recorded costs](../../../results/whole_change/edge_reliability_audit_cost_supplement.json) were 23.21 process-wall seconds plus 1.06 seconds of tests, excluding inherited extraction/scoring.
