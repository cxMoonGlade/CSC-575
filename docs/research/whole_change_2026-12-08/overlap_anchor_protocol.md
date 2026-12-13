# Fixed-run anchor-context evidence diagnostic

Specification fixed before observation; execution status is recorded with the outputs. Following the [anchor review](overlap_anchor_review.md), examine whether existing context contradictions track unreliable anchors and how those observations relate to saved whole-run actions. Reference support of an anchor and consequences of replacing a middle chord are separate questions. No selector or new prediction path is produced.

## Material and separation of phases

Observe all 418 exposed natural recordings from the completed [context diagnostic](overlap_context_protocol.md), retaining its 38,567 native events, 26 zero-support records and source groups. Also observe the one specified legacy construction needed for the old-action inventory: a 4.5-second clip with seven events. It has no alternate context and is excluded from primary natural-recording summaries. Do not create a window to supply one.

Before execution, freeze the protocol, implementation, tests and complete input bindings. Bind target, reference and old-outcome files by opaque byte hashes during preparation. Observation may read original scores, paths, event geometry and saved reference-free full-state observables, but not n13 target/reference values or n11 old-action outcomes. Save all observations and completion markers before attaching either. Failure of a binding or consistency check stops the stage; retain partial artifacts without changing definitions.

## Runs, opportunities and score observations

Merge consecutive equal original E-path labels into runs using their saved event boundaries. Enumerate every original A–B–A, including previously eligible and ineligible triples. Verify run identities and old eligibility against the frozen full-state observables without rerunning a decoder. Preserve unique run IDs, every event's anchor/middle membership, and each triple's left/middle/right occurrences. An anchor shared across triples is one unique run, not several independent cases; a run may belong to both roles.

For each event, let a be its original run label, b the original projection argmax and z the alternate neural argmax when available. Preserve original E/P winners and runners-up, their labels and score differences, the signed projection margin P_a−max_{c≠a}P_c, and all exact top-tie sets. Argmax and runner-up ties use the original class order's first index; scores remain on their original scales.

For z, retain its score and ranks in both original full 24-class vectors. The ordinal rank is 1+#greater+#equal-with-smaller-class-index; the tie interval is [1+#greater, #greater-or-equal]. No epsilon changes score ordering. These observations check whether the alternate merely selects an existing secondary candidate. Agreement of E/P argmax labels makes the earlier a-versus-b margins zero and does not establish confident agreement or independent information.

Classify the alternate as `missing`; `same` when z=a; `flip_original_tied` when z≠a but a remains tied for the maximum in the alternate vector; otherwise `flip_original_below_top`. A tied flip does not strictly reject a. Keep missing alternate quantities null. Group projection agreement by b=a, separately retaining whether a belongs to P's top-tie set.

Inherit all/core geometry from the completed context diagnostic. Core requires an alternate, complete local front-end support, real-input support and two unpadded contexts. Retain all other coverage flags. Save event counts, cell opportunity seconds and per-ABA left/middle/right coverage; longer runs offer more opportunities for contradiction. Do not choose among any-event, majority or proportion aggregation rules after observing outcomes.

## Reference attachment and fixed summaries

After observations are complete, attach mixed reference coverage to the unchanged cells. Use the central normalized chord reference, merging adjacent same-label intervals and excluding N/unsupported labels. Report A, non-A and unsupported seconds across complete event cells. For stable interiors, shrink each resulting reference interval by the inherited 0.1-second margin at both ends. Report stable A/non-A seconds; empty interiors contribute zero. Reference support comprises stable and other supported time; cell duration adds unsupported time. Preserve mixed cells, missing support and the unresolved reference concern in 4013; do not relabel or remove recordings.

The primary table is dataset × all/core × role (unique anchors or unique middles) × projection agreement × the four alternate categories: 64 natural-recording rows. Count each event/run once within its role and table stratum; role tables may overlap. Report counts, opportunity seconds, reference-coverage seconds and original margin/rank quantiles. Use no new bins or predictive thresholds. Retain 580 source-group rows (145 groups × all/core × role), each with eight projection/alternate categories, plus the complete inventory and per-ABA occurrence tables. Do not assume independent events, channels, tempi, pieces or shared anchors.

Separately attach all 37 saved `full_state_relabel` actions: 36 natural cases and the one construction. For each, show its left/middle/right observations alongside saved correct-duration change, stable-switch change and every lost original labelled and timing-match identity. Keep other branch traces without counting them as additional action cases. Missing views are not agreement.

Define preservation as correct-duration change ≥−1e−9 seconds and no lost original IDs of either type. Record stable-switch change <0 separately; their conjunction is the descriptive `isolated_strong_criterion`. The tolerance is numerical, not a selection threshold. Neither flag edits a path or validates a new method. Correct anchors can surround a genuine middle chord; an imperfect anchor can neighbour a beneficial replacement. A duration gain cannot cancel a lost original match.

## Interpretation and costs

Compare the two evaluation axes without substituting one for the other. Contradictions must be interpreted against original projection disagreement, full-vector uncertainty, observation opportunities and source concentration. Patterns shared by harmful and useful actions do not supply a deterministic selection guarantee. Apparent selectivity confined to known failures, or benefits retained only through missing views, does not establish the intended premise. Do not add a veto, learner, voting, changed windows or new paths to rescue separation.

This is an exposed-data diagnostic using saved arrays and traces, not fresh confirmation. Record loading, hashing, joining, validation, annotation, export/storage and independent audit costs separately from the completed inference replay. No new neural inference is required; cached analysis is still measured work.
