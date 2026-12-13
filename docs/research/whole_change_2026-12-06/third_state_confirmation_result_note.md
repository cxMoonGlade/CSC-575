# When fewer switches erase a correct chord

The fixed whole-excursion method reduced stable-interior switches in both new recording groups, but preserved accuracy and previously matched changes only on IDMT. It assigns the highest-scoring projection chord to an eligible neural A–B–A middle, deleting the middle when that chord is A. A fixed `third_state_veto` control retains B when projection selects a third chord. The [prospective protocol](third_state_confirmation_protocol.md) froze both actions and all 210 files before inference; all six methods' predictions were saved before reference scoring.

The criterion required fewer stable-interior switches, preserved pooled correct duration, and retention of every original labelled and timing-only reference match within each file. Matching and stable-region trimming used 100 ms. The two cohorts were judged separately.

| Cohort: joint model → `full_state_relabel` | Chord accuracy | Stable switches | Labelled matches | Timing-only matches | Criterion |
| --- | ---: | ---: | ---: | ---: | --- |
| Klangio, 40 paired performances | 94.8900→94.7915% | 55→51 | 1380→1378 | 1454→1452 | Failed |
| IDMT Ibanez, 64 pieces at two tempi | 64.2849→64.3758% | 1182→1177 | 225→225 | 393→393 | Met |

All three Klangio edits occurred in `4027_line` and replaced F major with C major. Together they removed 4.6420 seconds of correct recognition. Two erased previously matched C→F changes at 10.08336 and 29.23982 s. The third deleted a correctly labelled F interval at 20.19657–20.57436 s inside a longer reference F region. Its two interior switches disappeared because the brief correct prediction became the surrounding wrong C prediction. Agreement on the anchors therefore did not establish that deleting the middle was safe. [Complete action effects](../../../results/whole_change/third_state_confirmation/evaluation/isolated_actions.json)

![All three Klangio edits](../../../results/whole_change/third_state_confirmation_figure/all_klangio_edits.png)

*All three Klangio edits; dotted lines mark the removed neural boundaries.*

On IDMT, three of five deletions added 1.8298 correct seconds and removed five stable switches; two occurred outside scoreable intervals. Every original labelled and timing-only match survived, with no new or reassigned match. The three third-class assignments covered 0.9711 scoreable seconds, but all retained an incorrect middle:

| IDMT case | Original → assigned middle | Reference |
| --- | --- | --- |
| `fast_rock_8` | A major → G♯ minor | E major |
| `slow_classical_3` | D minor → B minor | G major |
| `slow_rock_7` | E♭ minor → C minor | E♭ major |

Relabelling and veto had identical change times and identical chord accuracy, stable-switch counts and match counts in this comparison. Thus, the identity gains observed in [development](third_state_result_note.md) did not recur here. Klangio supplied no third-class action. The earlier anchored deletion achieved higher IDMT accuracy (64.4240%) and fewer stable switches (1171), while retaining all original matches on these recordings. The relative decoder reached 65.5051%, but lost one original labelled and twelve timing-only identities despite larger aggregate match counts. [All six methods and subgroups](../../../results/whole_change/third_state_confirmation/evaluation/summary.csv)

Both channels of the separate constant-chord control, `4011`, retained their correct durations and had zero stable switches. Each retained one initial N→C transition outside the stable interior. There was no eligible edit or true change, so this control provided no removal or change-retention opportunity. All 13 IDMT files without supported reference labels remained included.

These descriptive results concern new recordings for the method choices: Klangio's parent corpus was used to train or validate the released network, and IDMT reuses known pieces and an instrument model. Paired channels and tempi remain dependent observations. Scores measure agreement with the unchanged annotations. The method still fails the combined preservation goal; the three historical Klangio timing losses also remain.

Across all 210 recordings (8,949.57 s), fresh audio-to-interval calls totalled 68.47 s for the joint model and 121.60 s for `full_state_relabel`. Each primary-method call recomputed both acoustic branches; all 420 outputs matched the saved predictions. These are offline costs. Startup, warmup, checking, result writing and acquisition are recorded separately. [Timing](../../../results/whole_change/third_state_confirmation/timing/summary.csv), [independent audit and cost records](../../../results/whole_change/third_state_confirmation_independent_audit/), [failed invocation](../../../results/whole_change/third_state_confirmation_timing_invocation_cost_audit.json)
