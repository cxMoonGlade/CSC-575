# A fixed candidate for removing complete excursions

6 December 2026. This protocol fixes one candidate before its implementation is evaluated. It continues the relative-evidence study: replace independent transition restrictions with complete edits whose interactions are controlled. All previous negative results remain part of the evidence.

## Evidence and unresolved assumptions

The local decoder introduced replacement transitions. Removing a complete A–B–A excursion avoids that route, but earlier bilateral projection contrast alone selected many harmful edits. Some anchors described a third chord better than the proposed replacement A. Exact projection agreement on both anchors addresses this specific failure condition.

The existing conjunction selected ten exposed episodes: five isolated edits improved reference accuracy, three harmed it and two were neutral; none removed an originally matched change. In one selected G–C–G episode from `4005_line`, raw spectra from all three runs retained G/B/D components, consistent with the proposed G replacement. Raw spectra also raised reference-consistency questions in the three harmful cases. These observations neither reverse their recorded losses nor establish general deletion reliability. The new reason to implement the conjunction is its interaction property: qualified edits cannot have adjacent centres. Its recognition value remains an empirical question. [Anchor diagnostic](../../../results/whole_change/diagnostic/anchor_reliability/), [source audit](../../../results/whole_change/false_excursion_source_audit/)

## Frozen rule

Use the unchanged released neural event times and 24 chord scores, their event argmax path, and the existing projection scores for each onset cell. Merge repeated neural labels into runs. For each original run, average its projection-cell vectors with weights equal to cell durations. The last cell retains its existing extension to the audio end. Keep the inherited FFT, tuning, frame integration and initial N convention.

For each consecutive original A–B–A triple, define x_L, x_M and x_R as the run-mean projection score for B minus that for A. Delete the entire middle run only when:

1. The exact `argmax` of both anchor vectors is A, using the existing label order for ties.
2. x_M < min(x_L, x_R) − 10⁻¹².

Compute every decision once from the original runs. Replace every qualifying middle run by A simultaneously, then merge repeated labels. Do not recompute means or iterate. Add no duration filter, confidence cutoff, relaxed near-maximum rule, alternative feature resolution or tuned weight. Construction labels and reference annotations are absent from prediction.

## Structural property and limits

Anchor agreement implies x_L and x_R are nonpositive. A selected middle therefore has x_M < 0, so its projection argmax cannot be B. An adjacent B–A–B candidate would require that same original run to be a B anchor, a contradiction. Candidates two runs apart may share an unchanged anchor and remain compatible. Ties in the exact argmax do not affect this reasoning; replacing argmax agreement by an approximate maximum set would invalidate it.

Each selected centre removes exactly two original changes. Every retained change preserves its timestamp and ordered labels. The output change set is equal to the original set when nothing is selected, and otherwise a strict subset. Stable-interior switch counts consequently cannot increase. True-change matching can stay equal or decrease, and duration accuracy can move in either direction. Neither agreement nor the strict contrast proves that A is acoustically correct. Whole-run evidence also retains the documented STFT-support and global-tuning dependencies. [Support audit](../../../results/whole_change/frame_support_real/)

## Development evaluation and confirmation gate

First reconstruct the complete candidate outputs on all 40 exposed Klangio performances and all 704 exposed constructed controls. Then compare the unchanged joint model, projection Viterbi with penalty 8, old relative decoder and this candidate on all 128 already exposed IDMT acoustic-microphone recordings (64 pieces at two tempi). Preserve the existing annotation loader and chord-only scoring mask, including all 13 zero-support files. This is additional development evidence. The IDMT guide provides beat-associated chord labels, with no verified 100-ms acoustic boundary guarantee. [Material inventory](idmt_continuous_inventory.md)

The primary development comparison pools all 40 Klangio performances (80 channel files). Its gate is the original joint criterion: fewer stable-interior switches, no reduction in matched true changes and no reduction in duration accuracy, with the inherited 10⁻⁹-second numerical tolerance for correct duration. Accuracy is total correct duration divided by total scoreable duration within this pool. In addition, every formerly matched reference-change identity must remain matched in its original file; gains elsewhere cannot offset a loss. Report the four original strata separately; do not select a stratum after seeing the result.

Keep the 704 constructions and 128 IDMT files as two separate development comparisons. Every constructed clip must preserve correct duration and all its originally matched reference-change identities. IDMT must preserve pooled correct duration and every original matched identity within its file. Use the same duration tolerance throughout. Report the full joint criterion in each pool too; passing preservation alone does not establish transfer effectiveness. Do not pool these sources with Klangio to offset a failed gate.

A pool with no selected edit, no edit overlapping scoreable material, or no false excursion is uninformative about false-excursion removal. Such a result in controls or IDMT does not block fresh confirmation if all preservation checks and the primary Klangio gate pass, but it supplies no evidence of removal effectiveness. A measured failure of any required gate blocks confirmation of this fixed candidate. Record its failure before considering further research.

Trace all deleted transition triples, per-recording effects and source/tempo groups. Retain mixed-error cases, empty candidate sets and detector misses. Aggregate dependent tempi within their 64 piece groups; do not treat frames, channels or variants as independent performances. These gates are descriptive development checks, not statistical noninferiority claims. Existing reference-consistency questions remain attached to the Klangio results and do not authorize changing their labels or discounting a measured loss.

This single candidate receives no condition or parameter revision from these results. A failure or uninformative comparison is recorded as such. A new confirmation source and its inputs must be frozen before new confirmation inference; neither the 40 Klangio performances, the 704 constructions nor these 128 IDMT recordings can serve as untouched confirmation. No new confirmation recordings are selected by this protocol.

## Implementation and cost

Implement and review the pure decoder in an isolated local worktree. Tests must check the observable predicate, exact argmax ties, simultaneous shared-anchor edits, event-set inclusion and counterexamples to any accuracy or recall guarantee. Freeze its code, tests, configuration and evaluation inputs before execution.

For N events and K chord classes, run construction and scoring take O(NK) time. Retaining run vectors and diagnostic decisions takes O(NK) space in the worst case; the edited path takes O(N). These are decoder costs. Report neural inference, projection extraction, loading, file I/O and full pipeline cost separately, including both required acoustic branches. This is an offline method using both flanking runs. All work stays local.
