# Relative evidence for chord changes

4 December 2026 · Continuation of the strumming comparison

## Question and design evidence

Can the projection recognizer help the released joint model reject false changes while retaining real changes? The original [plan](../strumming_comparison_2026-12-04/plan.md) separates observable complementarity from reference-guided selection. The completed [comparison](../../../results/strumming_comparison/README.md) favoured the joint model for chord identity, while the [onset study](../../../results/onset_mechanisms/README.md) found that nearest-onset movement could select repeated strums. The next method therefore keeps the learned event times and chord scores, and asks projection evidence to judge changes between chords.

The diagnostic uses all 28 previously evaluated performances, with their original strata retained. At each predicted joint-model change a→b, it computes the change in the projection score difference between b and a across adjacent detected-onset cells. References classify the resulting observations only after those scores are computed. Positive differences permit 264/270, 256/258 and 302/317 correctly matched changes in the three strata. They reject 0/18 within-chord changes in the earlier confirmation and 45/89 in the later confirmation; original development has none. All 45 rejections, and all 15 rejected correct changes in the last stratum, occur in performances 4005 and 4025. This is a usable but uneven signal to test, with a known risk of suppressing real changes. [Diagnostic rows and provenance](../../../results/complementary_evidence/diagnostic/).

Requiring the projection scores to prefer a before the event and b afterwards retains only 191/270, 232/258 and 208/317 correct changes. This motivates testing relative movement separately from absolute label agreement.

## Method fixed before new confirmation

Input is one audio channel. The released model supplies detected times t_j and 24 independent sigmoid chord scores E_j(c). The project supplies normalized projection chroma. P_j(c) is the triad score of its duration-weighted mean within [t_j,t_(j+1)); the final cell ends at the audio duration. P is neither renormalized after averaging nor multiplied by cell duration. Each neural event has equal weight, preserving the released model's event decision unit.

Define d_j(c)=P_j(c)−P_(j−1)(c). A change a→b is allowed when d_j(b)−d_j(a)>10^−12. Staying is always allowed. Dynamic programming maximizes sum_j E_j(z_j) over these paths, with no switch penalty. The numerical tolerance resolves effectively equal scores and is not selected from outcomes. Ties prefer staying, then the lowest predecessor index; the final tied state uses the lowest index. Intervals retain the detected onset times and initial N convention. Predictions never receive annotations or the other audio channel.

A fixed chord-specific additive bias in P cancels from d. This exact property motivates the method; it does not establish that actual acoustic errors have that form. The constrained maximum is computable exactly, but has no accuracy guarantee. Weak real changes can be blocked, noise can permit false changes, and the global path can introduce intermediate labels and extra changes. Missing detected onsets cannot be recovered. Equal event weighting gives repeated strums additional votes.

## Fixed comparisons

The primary comparison is the relative constraint against the complete joint model. All following controls are retained, without selecting a winner as a revised method:

| Output | Purpose |
| --- | --- |
| Joint model | Unrestricted event argmax; must reproduce saved output |
| Relative constraint | Proposed use of projection change evidence |
| Absolute constraint | Permit a→b only if P_(j−1)(a)≥P_(j−1)(b)−10^−12 and P_j(b)>P_j(a)+10^−12 |
| Rolled differences | Shift the M−1 projection difference vectors cyclically by floor((M−1)/2), preserving their values while breaking temporal alignment |
| Projection frame Viterbi | Existing feature and decoder baseline, penalty 8 |
| Simple-onset Viterbi | Existing simple event baseline, penalty 8 |
| Learned-onset projection Viterbi | Previous combination, penalty 8 |

Neural-only differences are an implementation check. A strict event-argmax path already satisfies their relative constraint, so this check should reproduce the joint model. Tiny numerical ties are checked and reported. The relative constraint and the rolled control share the same path solver; worse rolled performance would support a role for temporal alignment, while similar gains would leave generic restriction as an alternative explanation. The fixed cyclic shift can retain some alignment in periodic passages. No threshold, penalty or window search is performed.

## Confirmation and outcomes

The new manifest reserves twelve performances, four selected from each filename group 1/2/4 using seed 20261204, after excluding all 28 exposed performances. Eligibility requires at least two chord changes and repeated strums, with supported event labels. Both channels remain together. The reference policy is unchanged. These recordings contain only major references. They were unused by this project's method choices, but belong to the corpus used to train or validate the released network. Filename groups do not identify independent performers.

Before new inference, save the protocol, implementation, input manifest, model checkpoint/source and exposed-run hashes. Confirmation then runs once with no method revision. A positive primary result requires fewer switches in reference interiors trimmed by 100 ms, with no reduction in labelled-change recall or duration accuracy relative to the joint model. This is a descriptive joint criterion, not a noninferiority test. Also report change precision/F1, unlabelled boundary matching, transitions introduced and removed, lost and gained correctly matched changes, and timing on common matches. Lower switch counts alone do not establish success.

Report paired performance effects with both channels pooled inside each performance, plus channel summaries. A descriptive paired bootstrap uses seed 20261204 and 10,000 draws; it does not establish performer-level population inference. All three exposed strata remain design evidence, not additional confirmation.

## Cost and verification

Before confirmation, the complete candidate failed the joint criterion in every exposed stratum. In the onset-study stratum it removed 49 existing within-chord switches but introduced 47 others, and lost 16 correctly matched changes while gaining two. Its accuracy fell by 1.259 percentage points. This supports the predicted failure through alternative paths. The new confirmation remains a single fixed test of the method's scope; this evidence is not used to revise its rules, and a favourable confirmation alone would not erase these failures.

The complete method requires both projection extraction and network inference, onset-cell construction and path decoding. The direct solver uses O(M K²) time and O(M K) backpointers for K=24; feature and network costs must be measured separately as well as in the complete pipeline. Cached diagnostic timings are not inference costs. Report fresh audio-to-interval timing with model loading and warm-up separately, and verify timed predictions against saved intervals.

Checks include exhaustive small-path optimization, exact unrestricted reproduction, neural-only identity, bias invariance within numerical precision, equality with direct cell integration, and empty/short inputs. Prior results and implementations remain unchanged. If confirmation fails the joint criterion, preserve the failure and diagnose which assumption failed before proposing another method.
