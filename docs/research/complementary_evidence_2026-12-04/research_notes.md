# Research decisions

## Continuity with the existing plan

The original question concerns complementary chord identity and change timing. The prior combination used learned onset times but discarded the learned chord scores. This study retains those scores and tests a different role for projection: checking whether acoustic evidence moves toward a proposed new chord. It uses the same corpus, vocabulary, event reference policy and evaluation code as the preceding studies, with a newly reserved confirmation subset.

The creative-thinking-for-research analysis uses two frameworks. **Problem reformulation** changes the projection task from selecting the correct absolute chord to evaluating a proposed change. **Constraint manipulation** replaces a uniform switch cost with acoustic conditions on permissible transitions. The former supplies a measurable hypothesis; the latter supplies an explicit sequence objective. Neither framework supplies evidence that the resulting recognizer improves.

## Alternatives and decision

| Idea | Evidence or obstacle | Decision |
| --- | --- | --- |
| Select whichever recognizer is correct | Requires the reference; the joint model dominates the existing overlap comparison | Diagnostic only |
| Reuse learned onset times with projection labels | Already tested; leaves substantial label errors | Retain as a baseline |
| Require absolute projection agreement before and after a change | Rejects many correctly labelled neural changes in the exposed data | Fixed control |
| Use changes in relative projection evidence | Permits most matched changes; rejects some false changes, concentrated in two performances | One fixed candidate |
| Adjust its threshold or add a switch penalty after seeing results | Would obscure whether the proposed evidence is sufficient | Not performed |

The two-sentence hypothesis is: the projection recognizer can misidentify a chord while still indicating a change toward the new chord. A path through learned chord scores constrained by this directional evidence may suppress false changes while retaining correctly labelled ones.

An additive chord-specific score bias cancels algebraically. A persistent wrong prediction alone does not imply such a bias, and the diagnostic already contains genuine changes with negative contrasts. This distinction separates the method's mathematical property from its empirical premise.

The full-path check adds a second distinction: permitting most correct local transitions does not guarantee a good global sequence. The solver can route around a prohibited transition through an intermediate label. A three-state test demonstrates this possibility exactly; the exposed-run transition accounting measures its occurrence in the recordings. The candidate was not revised after this failure or after confirmation.

## Evidence and reading scope

This session read the original plan, both completed follow-up summaries, source and data notes, saved predictions, model adapter, decoder, feature integration and evaluation implementations. New diagnostics use their verified local arrays. The neural model's paper and training-history assessment is inherited from the [saved source audit](../strumming_comparison_2026-12-04/external_notes.md); no new full-paper reading or novelty claim is made here. The study reports a tested algorithmic choice, not a field-wide overview.

Both branches use one audio channel and offline context. The output is timed major/minor labels with initial N. Errors are duration agreement, labelled changes within 100 ms and switches inside trimmed reference interiors; these are empirical measures. Dynamic programming guarantees the constrained score optimum only. Total measured cost includes the network, projection extraction, cell construction and decoding. Conditions that can fail include missed onset candidates, weak or reversed projection contrasts, shared recognition errors and intermediate-label paths.

## Writing choices

The terminology is fixed: **joint model** means the released neural event recognizer; **relative constraint** means the proposed decoder; **within-chord switches** means the established trimmed-interior metric; **correctly matched changes** requires the ordered chord pair and 100-ms tolerance. Main text receives the diagnostic premise, confirmation comparison, path failure and cost. Individual transitions, bootstrap intervals, source hashes and language checks remain separate. The existing seventh-tone report is unchanged.

## Continuation state

The fixed candidate has completed confirmation and failed its joint criterion. The twelve confirmation performances are now exposed, bringing the project total to forty performances. Their predictions must not be treated as untouched evaluation for a revised method. The next unresolved issue is whether a whole-change decision can use the observed relative evidence without creating replacement transitions or losing correct predecessor labels. That remains a design question; no revised method or further parameter search has been run.
