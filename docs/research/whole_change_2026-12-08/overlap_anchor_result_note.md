# Context contradiction and the limits of anchor agreement

Context contradictions were associated with more incorrect anchor duration even where neural and projection argmax labels agreed. The association was stronger on Klangio, but also appeared in middle runs and coincided with smaller original neural margins. The saved actions show why this observation alone does not establish a safe whole-run decision.

The [frozen diagnostic](overlap_anchor_protocol.md) included all 418 exposed natural recordings: 38,567 events, 7,906 runs and 1,955 A–B–A triples. A separate seven-event construction completed the 37-action inventory without entering natural summaries. All 26 zero-support natural recordings remained included. Shared anchors were counted once within each role; repeated triple occurrences were retained separately.

The table concerns anchor events where the original neural and projection argmax labels agreed. “Same” means the alternate context retained that label; a strict flip placed it below another class. Percentages divide non-A reference seconds by supported seconds inside stable reference interiors, not by event counts. Core requires complete local support and two unpadded contexts.

| Dataset / scope | Same events | Strict-flip events | Non-A duration: same (%) | Non-A duration: strict flip (%) |
| --- | ---: | ---: | ---: | ---: |
| Klangio / all | 5,084 | 92 | 5.38 | 70.54 |
| Klangio / core | 4,338 | 75 | 5.13 | 81.07 |
| IDMT / all | 3,029 | 106 | 11.17 | 19.15 |
| IDMT / core | 2,262 | 63 | 11.57 | 25.25 |

No tied flips occurred. Missing alternates, projection disagreements, mixed cells and full-reference coverage remain in the [complete summaries](../../../results/whole_change/overlap_anchor/annotations/summaries.json). Time trimmed from stable interiors remains supported, not missing.

The same direction appeared in middle cells: core non-A fractions for strict flips versus unchanged contexts were 76.40% versus 4.56% on Klangio and 49.26% versus 14.51% on IDMT. This does not isolate an anchor-specific mechanism. For core flipped anchors with E/P agreement, the alternate median rank was already second in original E, and ninth/fifth in original P for Klangio/IDMT. Median original neural winner margins were 0.295 versus 0.811 for unchanged contexts on Klangio, and 0.052 versus 0.638 on IDMT. These comparisons do not establish information beyond the original full score vectors.

Among core agreed anchors, 71 of 75 Klangio flips came from five previously identified performances. Across 17 IDMT groups with defined contrasts, full-supported non-A differences (flip minus same) were positive in nine, negative in six and zero in two: median +1.54 percentage points. The stable-duration median was zero. [Complete regrouping](../../../results/whole_change/overlap_anchor/interpretation/summary.json)

Action consequences remain a separate axis. Across the 37 saved actions, 23 increased correct duration, six decreased it and eight were unchanged; three duration gains still lost original timing identities. Nineteen met the predefined isolated strong criterion: preserve correct duration and every original labelled/timing match while reducing stable switches. These are classifications of old actions, not results of a new veto or decoded path.

IDMT fast rock 7/run 10 had two flips in a fully correct left anchor, yet its action gained 0.508513 seconds, reduced stable switches by two and preserved all old matches. Recording 4025 phone/run 12 had no flips in either fully observed anchor, yet deletion lost 0.572350 seconds. Anchor contradiction alone does not determine action safety. The unresolved reference concern in 4013 remains.

No new selector or path was evaluated on these exposed, dependent sources. Cached analysis took 18.42 seconds; [independent audit](../../../results/whole_change/overlap_anchor_audit_r3/run.json) passed on its third attempt, with two audit-only errors retained. [Stages and all audits](../../../results/whole_change/overlap_anchor_audit_r3/costs_supplement.json) total 59.73 seconds; [regrouping](../../../results/whole_change/overlap_anchor/interpretation_process_time.txt) and [cost bookkeeping](../../../results/whole_change/overlap_anchor_audit_costs_time.txt) add 0.34 and 0.02 seconds: 60.09 recorded seconds, excluding prior replay and development. Saved observation/annotation artifacts occupy 533.76 MiB.
