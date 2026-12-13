# Native endpoint order does not improve the fixed target ranking

The [fixed endpoint-order test](action_order_protocol.md) failed: native AUC was lower than reversed-order AUC in both datasets.

The signed contrasts were inherited; this study added the paired order comparison. It retained all 1,955 ABA actions, 418 exposed recordings and 145 source groups, including 214 neutral actions. The control reversed complete cell-width/E/P tuples within each run, preserving run means, n21 features and original action outcomes. AUC measures whether T ranks preservation failures above strong actions and is defined only within groups containing both targets; other groups remain null/descriptive.

| Dataset | Mixed groups / decisive actions | Native AUC | Native − reversed AUC |
| --- | ---: | ---: | ---: |
| Klangio | 8 / 155 | 0.416459 | −0.042046 |
| IDMT | 34 / 683 | 0.599444 | −0.019905 |

The requirement to pass after every single eligible-group omission also failed. Individually, zero of eight Klangio omissions and two of 34 IDMT omissions passed.

Projection T was unchanged for 15 Klangio and 175 IDMT actions. Complete tuples were unchanged for five and 108 actions, respectively, all having singleton runs. These cases remained included. [Complete summaries](../../../results/whole_change/action_order/annotations/summaries.json) retain all sign, class and identity-loss descriptions.

The [independent audit](../../../results/whole_change/action_order_audit/run.json) confirmed endpoints, preserved means/features, targets and rankings. This closes the specified endpoint-order explanation; it does not exclude other timing evidence. Artificial reversal cannot establish temporal causality or certify deletion safety. No statistic was inverted or replacement rule selected.

[Recorded costs](../../../results/whole_change/action_order_audit_cost_supplement.json) were 6.61 process-wall seconds plus 1.08 seconds of formal tests. These cached costs exclude inherited extraction, training and scoring.
