# Ordered chord identity from existing event evidence

Specification to freeze before the recording diagnostic, 8 December 2026. The question is whether existing event evidence can identify an ordered chord pair, beyond permitting a transition or detecting acoustic change. The [temporal diagnostic](anchor_temporal_result_note.md) found useful variation already present in projection features, while continuity left replacement identity unresolved. This study ranks fixed pair explanations without assuming either neural anchor is correct. It introduces no new acoustic signal or decoder.

## Algebra and its scope

Let $T_c$ be the existing unit-length major/minor template, $m_j$ the original duration-weighted event-cell chroma mean, and $P_j(c)=T_c^\top m_j$. The mean is not renormalized after pooling. Write $D=P_{\mathrm{right}}-P_{\mathrm{left}}$ and $\Delta m=m_{\mathrm{right}}-m_{\mathrm{left}}$. The old relative evidence is

$$R_{ab}=D_b-D_a=\Delta m^\top(T_b-T_a).$$

Its sign compares forward and reverse explanations; it does not identify the correct pair. If all 24 entries of $D$ differ, exactly 276 of 552 directed changes have positive $R$; equal entries reduce that count. A fixed unit-template fit gives

$$Q_{ab}=2R_{ab}-\lVert T_b-T_a\rVert^2
=-\lVert\Delta m-(T_b-T_a)\rVert^2+\lVert\Delta m\rVert^2.$$

The final term is common to every candidate ([derivation](template_difference_derivation.md)). The fixed scale of one makes the squared template distance a change penalty that depends on the candidate pair. No scale, weight or decision threshold is fitted.

The separate [exact template enumeration](../../../results/whole_change/template_difference_geometry/result.json) found template rank 12 and difference-span rank 11. Among 552 changes, 504 differences are distinct: 456 occur once and 48 occur twice. With ideal $\Delta m=T_b-T_a$, $R$ has a unique maximum for 264 pairs, four tied maxima for 216, and 36 for 72. $Q$ has a unique maximum for 456 pairs and two for 96. For ideal C-major→F-major, $R$ also ties C-major→D-minor, E-minor→F-major and E-minor→D-minor; $Q$ selects C-major→F-major uniquely. These are finite algebraic results. Actual means have norm at most one and need not equal unit templates; mixed content, finite windows, reverberation and repeated attacks can violate the ideal model. For $\Delta m=\alpha(T_b-T_a)$, a correctly directed ideal change with $0<\alpha<1/2$ makes $Q$ prefer stays; unequal attenuation is outside this calculation.

## Material and fixed scores

Use all 1,122 exposed audio instances and their 41,930 original own-grid event edges, preserving nine populations and source groups. Retain all zero-support files and dependent channels, tempi, pieces and construction variants. Read the original evidence files listed in the [temporal diagnostic manifest](../../../results/whole_change/anchor_temporal/manifest.json), whose bindings were inherited from the two completed third-state studies; use their event times, neural scores $E$ and projection scores $P$. Do not substitute the temporal diagnostic's renormalized vectors. Keep the existing 24-class order; neural outputs remain independent sigmoid event scores.

Evaluate all 576 ordered pairs $(a,b)$, including 24 stays, at every edge:

| Score | Fixed definition |
| --- | --- |
| Neural $N_{ab}$ | $E_{\mathrm{left}}(a)+E_{\mathrm{right}}(b)$ |
| Projection $S_{ab}$ | $P_{\mathrm{left}}(a)+P_{\mathrm{right}}(b)$ |
| Relative $R_{ab}$ | $D_b-D_a$ |
| Template fit $Q_{ab}$ | $2R_{ab}-\lVert T_b-T_a\rVert^2$ |

All stays score zero under $R$ and $Q$. At $\Delta m=0$, $R$ ties all 576 pairs and $Q$ ties the 24 stays. Inclusion of a reference pair therefore differs from unique identity selection.

## Observation before reference attachment

First save every edge's original inputs, template-difference norms and other arrays needed to reconstruct all four score matrices, complete top sets, and maximum change/stay scores. Hash the completed observation pass before reading targets or old outcomes.

Use $\epsilon=10^{-12}$ only for numerical ties. For score vector $s$, the top set is $\{k:s_k\ge\max(s)-\epsilon\}$. A target's one-based best rank is $1+\#\{k:s_k>s_{\mathrm{target}}+\epsilon\}$; its worst rank is $\#\{k:s_k\ge s_{\mathrm{target}}-\epsilon\}$. Report strict change when the largest off-diagonal score exceeds the largest diagonal score by more than $\epsilon$, strict stay for the reverse, and tie otherwise. Preserve the complete maximizing set rather than one label-order argmax. Record the 505 template-difference equivalence classes, including zero; within-class score differences in $R$ and $Q$ must not exceed $\epsilon$.

After completion, reuse the audited temporal diagnostic's one-to-one reference matching and disjoint edge categories. A matched change targets its ordered reference pair; a stable-interior edge targets $(a,a)$ for its reference chord. Unmatched nonstable and outside-reference edges have null targets and remain included. Reference information never changes scores.

## Reporting and interpretation

For population, recording and source group, cross-tabulate original run-boundary/internal status with reference category. Report totals, target rank distributions, top-set coverage, uniquely correct selections, tie multiplicities and strict change/stay/tie counts. Compare $Q$ with $R$, $S$ and $N$ on the same edges, retaining every comparison. A uniquely correct selection has a top set containing only the target. For each targeted edge, report the fraction of each original cell covered by its target label and by any supported reference label, using complete cell duration as denominator. At edge $t_i$, the cells are $[t_{i-1},t_i)$ and $[t_i,t_{i+1})$; the final cell ends at audio duration. These fractions expose pooling contamination; they do not filter observations.

Ideal identifiability does not establish recording accuracy. Better pair ranks would still leave when to switch, briefly correct middles and whole-sequence replacement errors unresolved. Gains without support across sources, or change preferences also occurring at stable repeated attacks, do not justify a method. No prediction path, score combination, parameter search or reference correction follows this diagnostic.

Freeze this protocol, code, tests, original evidence/cache bindings and annotation inputs before one execution. Record preparation, observation, reference attachment, validation and output costs with phase timers and whole-process GNU time. Reused evidence makes these diagnostic costs, not end-to-end recognition runtimes. Preserve failed attempts and independently audit scores, ties, reference joins and summaries before interpreting results.
