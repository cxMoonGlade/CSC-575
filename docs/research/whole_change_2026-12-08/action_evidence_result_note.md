# Fixed action features do not establish conditional source complementarity

The combined E+P branch failed the predeclared evidence criteria. Its group-mean cross-entropy (CE) exceeded all three controls on Klangio. On IDMT it improved on geometry and E+geometry, but remained worse than P+geometry.

The [fixed study](action_evidence_protocol.md) used six run-duration/count features and six original run-score contrasts per source. All branches used the same E-defined ABA actions and geometry. Four linear softmax heads were evaluated with source groups held out: 145 assignments, 111 with test actions, giving 444 fits. All 418 exposed recordings and 1,955 actions remained included; 214 neutral actions retained scores with zero supervised weight.

The loss measures strong versus failure conditional on a decisive action. The following means use 48 Klangio and 53 IDMT groups with decisive cases; undefined losses remain null.

| Branch | Klangio group CE | IDMT group CE |
| --- | ---: | ---: |
| Geometry | 0.129280 | 0.554510 |
| E + geometry | 0.118602 | 0.539152 |
| P + geometry | 0.135774 | 0.442499 |
| **E + P + geometry** | **0.136640** | **0.449477** |

The additional strong-group check also failed: omitting a single strong-supporting group did not consistently leave positive mean strong-case advantages over geometry/E on Klangio or over P on IDMT. This check only addresses single-group concentration; eight Klangio and 38 IDMT strong-supporting groups do not by themselves establish adequate evidence. [Complete summaries](../../../results/whole_change/action_evidence_r2/evaluation/summaries.json) retain all class/group losses and neutral scores.

These results do not support conditional source complementarity in this fixed action-relative representation and regularized linear family. They do not show that all action evidence is uninformative. No threshold, edited path or joint-action policy was evaluated, and no ablation was promoted.

The [independent audit](../../../results/whole_change/action_evidence_audit_r2/run.json) passed for all 444 models and 7,820 scores. [Numerical recovery](action_evidence_r2_protocol.md) preserved R1 and restarted every fit. [Recorded costs](../../../results/whole_change/action_evidence_audit_r2_cost_supplement.json) were 23.39 process-wall seconds, including failed R1 and both audits, plus 3.91 seconds of formal tests; prior extraction, scoring and unrecorded development are excluded.
