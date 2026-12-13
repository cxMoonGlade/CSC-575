# Endpoint order in existing action evidence

Prospective diagnostic, fixed before observation.

Following the [run-mean result](action_evidence_result_note.md), test whether native endpoint alignment is more strongly associated with whole-action targets than under a run-mean-preserving reversal. Signed projection contrasts inherit the relative-gate/[episode diagnostic](../whole_change_2026-12-06/episode_protocol.json); no new acoustic feature is introduced. Retain all 1,955 ABA actions, 418 exposed recordings and 145 source groups.

For source S=E or P, use original scores and flank/middle labels A/B:

\[
d_j^S=S_j(B)-S_j(A),\quad u^S=d_{\mathrm{firstB}}^S-d_{\mathrm{lastL}}^S,\quad v^S=d_{\mathrm{lastB}}^S-d_{\mathrm{firstR}}^S,\quad T^S=\min(u^S,v^S).
\]

The sole paired control reverses complete (cell width,E,P) tuples within each original run. Take endpoints from the reversed rows; reconstructing the within-run clock is conceptual only. Preserve counts, durations, weighted means and n21 features, checking means with rtol=0, atol=1e−12. References, original paths and action outcomes remain unchanged. E's positive direction follows from its native argmax winners under either order; treat it as a structural check. Projection ++ does not prove B is top or correct; other signs do not authorize deletion. Describe all nine entry/exit sign pairs using the inherited 1e−12 zero tolerance.

Freeze sources and input bindings; save all native/reversed observations before joining n20 targets. Within each source group containing both failure and strong actions, compute P's AUC for failure having larger T than strong. Exact score ties receive one half. Average eligible groups equally by dataset. Feasibility gives eight Klangio groups/155 decisive actions and 34 IDMT groups/683 decisive actions. All other groups remain null/descriptive; a zero reversal effect contributes zero difference, not an exclusion.

Require native AUC>0.5 by more than 1e−9 and native-minus-reversed AUC>1e−9 in both datasets, on the complete eligible set and after every single eligible-group omission. No fitting or significance claim follows. Retain all group/class/neutral summaries, separating correct-duration losses from identity losses, with unchanged action support.

Failure closes this fixed endpoint-order test without trying another reversal, shift or statistic. Add no audio, window, threshold, head or prediction path. Original score-support windows are unchanged, but ordering is artificial: the comparison cannot establish temporal causality, conditional information beyond E/geometry, or safe deletion. Record loading, observation, target joining, evaluation, storage and audit costs separately from inherited extraction and scoring.
