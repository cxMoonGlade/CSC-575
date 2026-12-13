# Fixed-event overlap-context evidence diagnostic

Specification fixed before replay; execution status is recorded with the outputs. Following the [context review](overlap_context_review.md), test whether a discarded context moves incorrect neural identities towards the original projection candidate without similarly disrupting correct neural identities. This is an evidence diagnostic, not a new recognizer.

## Material, bindings and replay

Use all 418 exposed natural recordings: 162 Klangio channels and 256 IDMT files. Preserve all 26 zero-support records and existing source groups. Do not replay the single-window constructions; natural projection errors and both-wrong cases are required. Short natural recordings remain included even when no alternate view exists. No reference is corrected or removed.

Freeze inputs, checkpoint, configuration, implementation and the original saved baseline artifacts. Bind previously unbound `raw_outputs`, frame, event and CSV files now and record when their bindings were established; do not claim historical freezes covered them. Bind every original target/reference byte hash before preparation; hashing permits no semantic use before observations are complete.

Replay the unchanged pretrained model once per recording with its original 10-second windows, 5-second step and padded layout, exporting segment outputs already computed by that forward schedule. Require every key in original raw/frame/event archives to reproduce exactly in dtype, shape and values. Require original event and prediction CSV bytes to match and parsed intervals to equal the saved joint-model intervals. Compare stable model/source/configuration metadata, not historical runtime fields. Verify original event scores, projection cells and neural labels against their existing evidence bindings.

All recordings must pass before a replay-completion marker is published. Preserve failures and partial artifacts; do not relax the gate after inspecting outcomes. The original detector runs solely to verify reproduction. Analysis uses the old native times, frame indices and cells throughout, with no alternate-context detection or substituted grid.

## Views and reference-free observations

Use the [verified mapping](overlap_context_source_audit.json): segment $i$ starts at sample $80000i$, and local frame $k$ maps to global frame $f=500i+k$. With multiple segments, discard local frame 1000 from view eligibility following the author's deframe rule, recording its removal in metadata. With one segment, retain all 1001 frames. Add no windows or views. Identify the selected original view and any alternate by geometry alone.

For every original event, fix $a=\arg\max E$ and $b=\arg\max P$ from its original neural and projection-cell scores. Save the full 24-class context vectors, original margins $d_E=E_a-E_b$, $d_P=P_b-P_a$, alternate difference $E^{alt}_b-E^{alt}_a$, and alternate argmax $z$ classified as a, b or third when a≠b. Exact argmax ties use the original class order's first index. Preserve agreements, unavailable alternatives and frame indices outside the saved true-frame crop.

Keep independent geometry flags and assign coverage in this order: `no_alternate`; `local_edge` if either local index is outside 15–985; `real_frontend_padding` if $[160f-2304,160f+2304)$ exceeds real resampled audio $[0,L)$; `context_padding` if either complete 160,000-sample segment extends beyond real audio; otherwise `core`. Thus core requires an alternate, complete local front ends, real-input support and two unpadded full contexts. Other categories remain in every inventory; compare all observations with core rather than discarding them.

Before reading targets, calculate each dataset's median $d_E$ and median $d_P$ over **all** original a≠b events. Fix four low/high margin cells, with equality assigned low. Use these same cuts for all observations and core; empty cells remain null. Do not recalculate cuts for subgroups or compare alternative binnings. These are descriptive controls, not prediction thresholds, and do not remove continuous margin confounding.

Publish every observation, cutpoint and provenance record before opening target/reference values.

## Reference attachment and summaries

Then attach n13 mixed-cell reference seconds $t_a,t_b,t_z$ and total support $S$. Preserve all mixed coverage. Let $g=t_b-t_a$: positive above $10^{-9}$ seconds, negative below $-10^{-9}$, otherwise numerical zero. This inherited zero tolerance is not a signal threshold. Classify $S=0$ as unsupported and $S>0,t_a=t_b=0$ as both-wrong. Remaining numerical-zero cases are supported zero differences. Report these separately; neither a zero-support cell nor two wrong candidates is a harmless tie.

For original disagreements with an alternate, report a/b/third argmax against positive, negative and zero g, with unsupported and both-wrong cases distinguished. Retain agreements and no-alternate cases separately. Third-class support is descriptive; never use it to select a view or label. Report counts and separate positive/negative duration totals by dataset and source group, using full continuous g without cancellation; $10^{-9}$ affects category labels only. Show all/core comparisons unstratified and within the same four margin cells. No independence-based confidence intervals or significance tests are planned.

Attach existing joint-output boundary flags. Match legacy timestamps exactly first; otherwise require a unique match within `JOIN_EPS=1e-8` seconds. This is solely a numerical join convention, not a signal threshold. A secondary disagreement-only table uses priority `initial/no_switch/labelled_match/timing_only/stable_interior/other`, retains independent flags and is not crossed with margin cells. Stable switches do not prove current labels wrong, as the briefly correct middle in 4027 illustrates. Cell-level g cannot establish adjacent-boundary or original-match preservation. Generate no new path or claimed accuracy/F1 change.

## Interpretation and cost

Selected central and discarded edge views are unequal, dependent pulse-score estimates, not calibrated class probabilities. Overlapping gains and losses prevent treating that relation alone as a guaranteed correction. Compare all positive, negative and error groups, including disruption of correct identities. Low-margin, edge or source-group concentration alone establishes no additional predictive signal. Associations may motivate further mechanism tests, but cannot directly promote a selector. Do not change segmentation, add windows, select contexts by reference, average, vote, train or introduce fallback to rescue results.

Measure complete recovery costs: loading/warm-up, resampling and forward computation, export, storage, hashing, observation, reference attachment and independent audit. Retaining the original forward count does not make export or later use free. Current recovery requires a full rerun; no method benefit is assumed. All sources remain exposed development material, not fresh confirmation.
