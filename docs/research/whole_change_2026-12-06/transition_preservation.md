# Preserving original transitions

The relative-evidence decoder can replace a rejected change with a path through another chord. To exclude this failure by construction, an edited prediction can retain only original changes, including their times and ordered chord pairs. This restriction describes an admissible output family; choosing a useful member still requires acoustic evidence.

Let the original merged prediction have labels \(z_0,\ldots,z_m\), with \(z_{i-1}\ne z_i\) at boundary \(t_i\). An edited path uses labels \(x_0,\ldots,x_m\) on the same intervals. Fix \(x_0=z_0\) and \(x_m=z_m\). At each boundary allow exactly

\[
x_i=x_{i-1},\qquad\text{or}\qquad
(x_{i-1},x_i)=(z_{i-1},z_i).
\]

After merging adjacent equal labels, every edited change is an original triple \((t_i,z_{i-1},z_i)\). No new intermediate label change or replacement ordered pair can appear. Merely restricting the labels to an original subsequence would be weaker: removing B from A–B–C creates A–C, an ordered transition absent from the input.

A maximal deleted block of boundaries \(p,\ldots,q\) must form a closed excursion: \(z_{p-1}=z_q\). Before this block, the edited state is \(z_{p-1}\), either from the preceding retained edge or the fixed initial label. Staying keeps that state throughout the block. The next retained edge requires its input state to equal \(z_q\); if no edge remains, the fixed terminal condition requires the same equality. Conversely, replacing a closed excursion by its common endpoint label satisfies the rule. Multiple edits must satisfy the rule jointly: deleting both inner labels of A–B–A–B independently produces A–A–B–B, with A–B at the original B–A boundary.

For a fixed reference, the edited stable-interior switch count cannot increase, because its change set is a subset of the original set. The maximum number of matched true changes also cannot increase: every matching available after deletion was already available before deletion. Retaining true-change recall therefore requires deleting only edges that leave a maximum matching intact. Neither property guarantees chord accuracy. Replacing an excursion by an incorrect anchor can lengthen a label error, as the exposed-data diagnostics show.

This representation isolates the remaining research question: which closed excursions can be rejected using the audio and model outputs alone? The original per-event neural scores cannot strictly prefer a different path under their unchanged additive objective, because the original event argmax already maximizes that objective; other paths can at most tie. The projection evidence must add a reliable distinction. The current bilateral contrast and anchor-agreement diagnostics do not yet establish one. A [fixed candidate](anchored_excursion_protocol.md) now combines these observables in a rule whose qualifying centres cannot be adjacent; its recognition benefit remains to be tested.

Checking a proposed path takes O(m) comparisons. Given interval scores \(s_i(c)\) with O(1) access and objective \(\sum_i s_i(x_i)\), searching this family can use K chord states and one permitted changing edge per boundary, taking O(mK) time and O(mK) backpointer storage. This excludes feature extraction and evidence construction; their costs depend on the eventual selector and must be measured with it.
