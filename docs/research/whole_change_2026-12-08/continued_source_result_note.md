# Source removal changes neural decisions without testing source choice

The fixed removal intervention changed neural decisions, while projection identified the new chord at all 743 matched new-source events and all 768 common-window probes. Complete projection paths still contained errors. No neural-only-correct or both-wrong readout occurred, leaving no contrasting projection-error cases for validating a deployable source-choice rule.

The [frozen diagnostic](continued_source_protocol.md) rendered 256 directed source pairs under three conditions: retain the earlier source, remove it at the new source's annotated first-note time (2 seconds), or remove it early (1.5 seconds). All 768 mixtures reused exposed recordings. The later source was unchanged; no recognizer was trained or modified.

The table reports new-source duration accuracy after 2 seconds, not whole-clip accuracy or correctness at a selected event.

| Earlier-source condition | Joint model (%) | Raw projection (%) | Projection Viterbi, penalty 8 (%) |
| --- | ---: | ---: | ---: |
| Retain | 95.7513 | 98.4198 | 98.3255 |
| Remove at 2 s | 97.2720 | 98.4451 | 98.9944 |
| Remove at 1.5 s | 97.8213 | 98.5770 | 99.8764 |

All 25 missing new-event matches remained in the records. Among 246 pairs matched in both retain and at-removal conditions, three neural errors became correct and none changed oppositely. Among 245 pairs matched in both at- and early-removal conditions, two became correct and one became wrong. Projection labels did not change. At the fixed 2-second oracle neural readout, the corresponding corrections/new errors were 13/1 and 27/1; these are diagnostic changes, not native accuracy gains. [Complete paired analysis](../../../results/whole_change/continued_source/interpretation/analysis.json)

The at- and early-removal audio is identical after 2 seconds at 44.1 kHz. Nevertheless, 70 pairs changed both their whole-recording tuning estimate and common-window projection scores; the other 186 changed neither. Every projection top label remained the new chord. This association does not isolate tuning from the complete preprocessing pipeline, nor identify a particular neural context mechanism.

The two remaining early-removal neural errors shared the same new A♯-minor source and predicted F minor. One followed F minor, while the other repeated A♯ minor. Matching the old label in the first case therefore does not establish persistent old sound or model memory as the cause.

Full and post-2-second errors also differ. Early removal produced 459 whole-clip stable switches for projection Viterbi but zero after 2 seconds. The former reflects its response to the artificial removal gap, whose source-intent reference still holds the old label; it must not be presented as new-source false switching. [Complete metrics](../../../results/whole_change/continued_source/evaluation/summaries.json)

These paired observations concern a fixed mixture intervention, not natural single-guitar fingering changes or verified free decay. Reused sources connect the constructions into two fingering families, so summaries remain descriptive. The missing projection-error cases limit the diagnostic; timing and mixing levels were not changed to induce them. No new selection method or fresh-data generalization follows.

The recorded [core workflow](../../../results/whole_change/continued_source_audit/costs.json) took 80.42 seconds, including a 0.02-second failed environment startup. The [independent audit](../../../results/whole_change/continued_source_audit/run.json) took 7.68 seconds and checked 8,770 hashes and 2,304 metric rows. These sum to 88.10 seconds; [subsequent regrouping](../../../results/whole_change/continued_source/interpretation/run.json) added 0.07 seconds, with an earlier internal-only regrouping time of 0.05 seconds retained separately. All mixtures underwent feature extraction and neural inference. These are recorded experiment costs, not complete historical research costs.
