# Projection evidence for neural change reliability

Prospective protocol; input bindings and implementation remain under review.

The [ordered-pair diagnostic](identity_pair_result_note.md) already found correct identities at some reference-matched neural event edges. We now test whether existing projection change ranks distinguish correct neural change candidates better than the neural change-versus-stay margin. Use all original native edges from 418 exposed natural recordings and 145 source groups, including zero-support records.

Save all observables before attaching existing n12 targets. Inherit N and S pair scores/top sets from the [pair protocol](identity_pair_protocol.md), including its max−1e−12 top-set tolerance. The projection observable is the [temporal diagnostic's](anchor_temporal_protocol.md) full-support, own-grid rank of cosine distance between renormalized cell-chroma means. N/S identity scores retain their original event inputs. The sole control is the saved N maximum-change minus maximum-stay score; combine no scores.

Primary A comprises original neural E-label changes whose inherited N top set contains only one pair, a change. On edges with known targets and finite projection ranks, a positive has that N pair equal to the ordered target. Every other targeted N pair is negative, including wrong labels at matched changes and changes inside stable reference regions. Both AUCs use exactly the same edges, higher scores predicting correctness; exact score ties contribute one half.

Compute AUC within each recording containing both classes. Average defined record AUCs equally within each source group, then average valid groups equally within each dataset. Require projection AUC greater than 0.5+1e−9 and paired projection-minus-N AUC greater than 1e−9, in both datasets, for the full set and after each single valid-group omission. At least two valid groups are required. Retain undefined records/groups as null.

Secondary B comprises E-internal edges whose inherited S top set contains only one pair, a change; report correct/wrong targeted rank distributions and coverage only. It cannot rescue A. Across all targeted edges, report uniquely correct N-only/S-only/both/neither by original boundary/internal status and reference category. Retain projection-rank quantiles, including A's N-only-correct versus both-correct cases, full/internal-support descriptions, original labelled/timing identity flags and all unmatched references. All-grid matching differs from original-path matching; unmatched references do not imply absent event candidates.

This cached diagnostic creates no audio, fitted model or path. The offline association does not establish information beyond full E or a safe editing policy. Failure closes this fixed hypothesis without changing scores, directions, filters or windows. Record new stage runtime/storage separately from inherited extraction costs.
