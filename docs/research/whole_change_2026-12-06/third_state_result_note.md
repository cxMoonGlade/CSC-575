# Retaining the time, reconsidering the chord

The fixed method addresses a missing alternative in anchored deletion: a neural A–B–A can represent A–C–A. It keeps the eligibility predicate and projection means over original neural runs. Among 26 eligible centres, 22 still had top class A and retained deletion. Four had a third class. `full_state_relabel` assigns C; the fixed `third_state_veto` control retains B. Both preserve these boundary times, separating identity assignment from retention. The inference is restricted to qualified runs. [Protocol](third_state_protocol.md)

![Fixed constructed case: retain neural times and replace Em with Gm.](../../../results/whole_change/third_state_case/third_state_case.png)

*The previously identified G–Gm–G construction illustrates the mechanism. Projection supports Gm within the original neural middle; relabelling changes Em→Gm at the unchanged 2.01575/2.51518-s boundaries. The reference changes are at 2.0/2.5 s. Projection has not independently located these times.*

The table retains all four third-class cases. Differences compare relabelling with veto; their timing-only matches and stable switches were identical across all 912 files.

| Original middle and projection alternative | Case | Correct-duration difference | Labelled-match difference |
| --- | --- | ---: | ---: |
| Em → Gm | Constructed G–Gm–G | +0.4843 s | +2 |
| Dm → Bm | IDMT `classical_7`, slow | +1.1910 s | +1 |
| Dm → Bm | IDMT `classical_7`, fast | +1.0453 s | +1 |
| Dm → Bm | IDMT `classical_3`, slow | 0 | 0 |

The last case remains wrong: its reference is G major. Both B and C disagree with it, and retaining the interval forgoes the old deletion's 0.5968-second gain. The three beneficial cases comprise one constructed source and two tempi of one IDMT piece. They do not establish general reliability of the highest projection class. [Complete action effects](../../../results/whole_change/third_state_exposed_r2/evaluation/isolated_actions.json)

The pooled results compare the joint model with relabelling at the unchanged 100-ms matching tolerance. The stronger endpoint requires fewer stable switches, preserved correct duration and no lost labelled or timing-only reference identity.

| Exposed pool | Accuracy | Stable switches | Labelled matches | Timing-only matches | Strong endpoint |
| --- | ---: | ---: | ---: | ---: | --- |
| Klangio, 40 performances | 90.9947→91.0673% | 178→161 | 1156→1156 | 1257→1254 | Failed |
| 704 constructions | 98.4125→98.4297% | 7→7 | 639→641 | 647→647 | Not met |
| IDMT, 128 files | 65.8825→66.2576% | 921→898 | 242→244 | 423→423 | Met |

Constructions passed every clip's preservation checks but showed no stable-switch reduction. Both new actions passed IDMT's stronger endpoint; relabelling added identity gains beyond veto. The earlier relative decoder still had higher IDMT accuracy (66.5595%) and 247 labelled matches, although it lost five original labelled identities. Klangio outputs were unchanged from anchored deletion: the three timing losses in 4013 and the loss of 0.572 correct seconds in `4025_phone` remain. The third-state change addresses one failure mechanism while the complete preservation goal remains unmet. [Pool and subgroup results](../../../results/whole_change/third_state_exposed_r2/evaluation/summary.csv)

These are exposed-data comparisons: constructions reuse 44 source pairs, IDMT tempi share 64 pieces, and all 13 zero-support IDMT files remain included. This development comparison used no fresh material. R2 changed only numerical reconstruction validation after the first harness stopped before scoring. The successful cached experiment took 5.26 seconds of process wall time, including 4.8526 instrumented internal seconds; it performed no acoustic extraction or neural inference. The failed attempt's total cost was unmeasured and is not reconstructed. [Recovery record](third_state_recovery.md), [process timing](../../../results/whole_change/third_state_exposed_r2/process_time.txt)
