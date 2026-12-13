# Probability gains depend on the fitted input mapping

The four-comparison probability-transfer criterion failed. On both datasets, each fixed mapping had lower group-mean cross-entropy (CE) with the input type used in its training. Cell inputs increased CE through the point-trained mapping and reduced it through the cell-trained mapping. The earlier diagonal advantage of the combined-cell head therefore cannot be attributed to averaging alone.

The [fixed diagnostic](cross_readout_protocol.md) reused the completed point_FC and cell_FC models and their original whitening, coefficients and discarded-direction rules. Both inputs concatenate 768 neural features with 12 chroma components. Each record used its source-group-held-out model. All 418 exposed recordings, 145 groups, 24 classes, 26 zero-reference files and six zero-reference groups remained included. No model, feature extraction or dataset was added. All four outputs were saved before attaching references; the two diagonal outputs reproduced the original logits, log probabilities, paths, ties and times exactly.

In each name below, the first letter denotes the fixed mapping and the second its input. CE averages retain 81 defined Klangio groups and 58 defined IDMT groups; undefined losses remain null.

| Mapping and input | Klangio group CE | IDMT group CE |
| --- | ---: | ---: |
| pp: point, point | 0.696473 | 1.757844 |
| pc: point, cell | 1.523494 | 2.440612 |
| cp: cell, point | 3.087953 | 4.878780 |
| cc: cell, cell | 0.637663 | 1.482471 |

The point-trained swap, pp→pc, lost 1,664.474 correct seconds and added 2,954 stable switches on Klangio; IDMT lost 612.607 seconds and added 807 switches. It also lost 1,043 labelled/368 timing reference matches on Klangio and 218/128 on IDMT. These are losses of existing matched identities, not net match changes.

The cell-trained swap improves on the poorly transferred cp output, yet loses 52 labelled/278 timing identities on Klangio and 16/133 on IDMT. Recovery from cp is not improvement over the original joint model E: all four outputs fail its complete sequence criterion. [Complete summaries](../../../results/whole_change/cell_identity_cross_readout/evaluation/summaries.json) retain original-E comparisons and separate within-head lost, new and reassigned identities.

Cross-input evaluation can fall outside a mapping's training distribution. This result limits probability transfer through these fixed mappings on exposed material; it does not identify a physical cause or exclude other temporal representations. No output was promoted.

The [independent audit](../../../results/whole_change/cell_identity_cross_readout_audit/run.json) passed for all 1,672 predictions and 836 within-head comparisons, including 836 exact diagonal reproductions. [New process/test-wall costs](../../../results/whole_change/cell_identity_cross_readout_audit_process_binding.json) totalled 47.52 seconds: preparation 6.14, prediction 10.85, evaluation 6.45, audit 22.96 and pretests 1.12. These exclude earlier extraction/training and untimed post-exit bookkeeping; they are not elapsed workflow or deployment inference costs.
