# Duration gains do not ensure complete action protection

The completed inventory shows that duration-based targets and complete action protection select different actions. Preserving and beneficial deletions also exist outside the old eligibility gate; whether existing observations can identify them remains untested.

The [fixed inventory](whole_action_targets_protocol.md) covers 1,955 natural ABA triples across 418 exposed recordings and 145 source groups, retaining zero-support recordings and the unchanged 4013 annotations, whose validity remains unresolved. Each action independently changes the original middle B run to flank A. The producer reused 922 complete outcomes and computed 1,033 missing outcomes; the [independent audit](../../../results/whole_change/whole_action_targets_audit/run.json) reconstructed all 1,955.

A strong target requires correct-duration change ≥−1e−9 seconds, preservation of every original matched labelled/timing reference identity, and fewer stable switches. Failure means correct-duration loss beyond this tolerance or any original identity loss; remaining cases are neutral.

| Dataset | Actions | Strong actions (groups) | Failures (groups) | Neutral |
| --- | ---: | ---: | ---: | ---: |
| Klangio | 860 | 34 (8) | 826 (48) | 0 |
| IDMT | 1,095 | 337 (38) | 544 (49) | 214 |

Among correct-duration gains, 28 of 55 Klangio actions and 29 of 250 IDMT actions lose original identities. Even requiring nonloss of duration and fewer stable switches leaves 24 and 46 actions, respectively, that lose identities. Net match counts cannot replace this protection.

The old gate includes only 4 of 34 strong Klangio actions and 19 of 337 strong IDMT actions. Its 36 natural B→A deletion targets are distinct from the earlier 37 full-state actions, which included one construction and other operations. [Complete summaries](../../../results/whole_change/whole_action_targets_r2/summaries.json) retain both selected and unselected cases.

Every source-group omission leaves both strong and failure targets in the remaining same-dataset groups. This establishes target availability, not statistical adequacy or predictability. No classifier or joint deletion policy was evaluated; the 498 adjacent-centre conflicts remain metadata.

The [recorded process/test-wall total](../../../results/whole_change/whole_action_targets_audit_cost_supplement.json), including the preserved [R1 failure](whole_action_targets_r2_protocol.md), was 14.87 seconds; this excludes prior extraction, scoring and development, and is not elapsed workflow time.
