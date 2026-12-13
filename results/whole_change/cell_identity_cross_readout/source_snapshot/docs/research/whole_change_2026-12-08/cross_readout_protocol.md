# Probability transfer across fixed point and cell mappings

Prospective protocol, ready for source/test checks and preparation-stage freezing; no real predictions have begun.

The [cell-identity study](cell_identity_result_note.md) found lower cross-entropy for the combined-cell head than the combined-point head, but each used its own fitted whitening and classifier. Test whether the lower CE associated with cell inputs transfers across these two fixed mappings. This separates a change of input within a mapping from refitting that mapping; it does not identify physical persistence or establish a safe sequence correction.

## Fixed material and observations

Reuse all 418 exposed natural recordings, 145 source groups and 24 classes from the completed R3 study. Retain the 26 zero-reference files and six zero-reference groups. Use only the saved point and cell F+chroma inputs, with 768 neural features followed by 12 chroma components, and the corresponding group-held-out `point_FC` and `cell_FC` models. Each record uses the model whose training excluded its whole source group. Require verified R3 completion, the [full audit](../../../results/whole_change/cell_identity_fit_audit_r3/run.json) and its external process binding.

Preserve each model's training mean, whitening basis, rank truncation, discarded-direction convention, bias and fitted coefficients. Evaluate four combinations: pp, pc, cp and cc; the first letter denotes the fitted mapping and the second its input. Thus pc applies the point-trained mapping to cell inputs, while cp applies the cell-trained mapping to point inputs. There is no new optimization, covariance estimation or feature extraction.

Use the original event grid, class order, logit argmax with first-index exact ties, initial N prefix and adjacent-label merging. Reconstruct pp and cc logits, log probabilities, paths, ties and times exactly against their saved R3 counterparts. Any mismatch stops the diagnostic. Complete and save all four outputs for every record before reading target/reference semantics. Bind source, tests, feature/model inputs, prior completion records and target/reference byte hashes before observation; hashing does not authorize early target inspection.

## Fixed comparisons

After the complete observation marker, attach the original mixed-cell target seconds. For each fixed mapping and dataset, compute group-mean CE(cell input) minus group-mean CE(point input), using the original group support denominators. The sole probability-transfer criterion requires all four differences—two mappings by two datasets—to be below −1e−9. Treat differences within ±1e−9 as numerical ties. Undefined zero-support group losses remain null and are excluded only from the corresponding mean, with their counts retained. Report duration-pooled CE separately.

Retain dataset, population, source-group and per-record summaries for all four combinations. For each of pp, pc, cp and cc, report full-output accuracy, correct duration and stable-interior switches against original E, with every lost, newly matched and reassigned labelled/timing reference ID per record. Separately retain these identity traces for each fixed mapping's point-to-cell comparison. Use the original reference support, including prefix support, and central 0.1-second matching/stable margins. A CE gain cannot substitute for preservation of original chord changes. These are diagnostic outputs; none replaces the predeclared n18 candidate or becomes a new selected method.

## Interpretation and costs

Cross-input predictions may lie outside a mapping's training distribution, including directions that its original whitening discarded. A positive result would show probability improvement within these fixed mappings on exposed material; it would not establish why the input carries that information. A negative result would constrain this transfer test, without excluding other representations or temporal methods. Group omission does not remove the pretrained backbone's earlier corpus exposure.

Record preparation, cache loading, transformation/prediction, saving/hashing, evaluation and independent audit costs, with failures preserved. Separate these new costs from the original neural extraction, chroma extraction and head training. Do not interpret reuse of stored features as zero-cost deployment. This diagnostic performs no new data collection, learning, threshold search or output selection.
