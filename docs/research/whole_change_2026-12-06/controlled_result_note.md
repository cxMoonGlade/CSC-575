# Repeated excerpts did not reproduce false excursions

The fixed construction separated repeated attacks from scheduled chord changes, but produced no neural label changes in the 352 constant-chord clips. It therefore supplied no positive examples for testing false-excursion removal. The complete study used 704 clips derived from 88 previously exposed IDMT recordings, grouped into 44 major/minor source pairs. Accuracy covered all 2,816 seconds of constructed chord material. [Protocol](controlled_protocol.md)

| Fixed method | Chord accuracy | Matched true changes / 704 | Both ABA edges retained / 352 | Stable-interior switches |
| --- | ---: | ---: | ---: | ---: |
| Joint model | 98.4125% | 639 | 312 | 7 |
| Projection Viterbi, penalty 8 | 89.5677% | 86 | 43 | 0 |
| Relative-evidence decoder | 98.4302% | 641 | 313 | 7 |

Projection Viterbi removed every 0.5-second middle chord. Its lack of stable-interior switches therefore came with substantial loss of true changes. The joint detector matched 3,869 of 3,872 scheduled attacks, and every clip contained detected events. Its 603 unmatched labelled changes comprised 588 initial N-to-chord entries and 15 chord-to-chord changes; these are distinct from the seven stable-interior switches. [Complete results](../../../results/whole_change/controlled/evaluation/summary.csv)

Two of the 639 correctly matched joint-model changes had nonpositive local projection contrast. Both occurred near the return from major to minor. A preceding detected event, only 4.66 or 7.84 ms earlier, already lay after the constructed change while retaining the old neural label. The relative decoder moved the return to that earlier event, preserving its reference match. Both final evidence cells included trailing silence. Comparing their chord-material component alone with the preceding cell gave a positive contrast in one case and a small negative contrast in the other. These cases expose sensitivity to event-cell partitioning and boundary support. They do not demonstrate recall loss in this experiment. [Independent numerical audit](../../../results/whole_change/controlled/independent_numerical_audit.json)

All 312 correctly matched neural ABA excursions had positive centre-versus-both-flanks projection contrast and positive absolute centre margin. Each right anchor included trailing silence, leaving zero true excursions in the padding-free stratum. Among the other seven ABA excursions, the bilateral contradiction selected one wrong-root middle prediction. Its isolated deletion recovered 15.18 ms of correct duration and removed no stable-interior switch. Across all clips, the relative decoder changed three event labels: the two timing relocations above and one wrong-root correction accounting for its two additional matched changes. [Path audit](../../../results/whole_change/controlled/path_audit.json)

The controlled result does not establish a deletion rule. It leaves the original requirement intact: identify observable evidence that separates false excursions from real changes, including mixed label-error cases. The [transition-preservation constraint](transition_preservation.md) can prevent newly introduced changes, but the present evidence does not yet justify choosing which excursions to remove. No new method was promoted.

## Recorded cost

Rendering and construction checks took 1.904 s; pre-inference audio verification took 1.358 s. The neural stage took 32.956 s including model loading, warm-up and output writing. Evaluation took 30.032 s, including 25.907 s of projection extraction. These stage measurements exclude command startup, checks outside the timers and final manifest writing; decoder times are not separate end-to-end method runtimes. Source reuse, repeated conditions and reciprocal chord directions remain dependent observations. [Cost records and scope](../../../results/whole_change/controlled/evaluation/run.json)
