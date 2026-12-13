# Pair coverage and unique chord identity diverge

The fixed template-fit score $Q$ covered more reference chord pairs than the relative score $R$, but had fewer uniquely correct maxima across the exposed audio. $Q=2R-\lVert T_b-T_a\rVert^2$ uses the existing unit templates; $N$ and $S$ sum the original neural and absolute projection endpoint scores. The [frozen diagnostic](identity_pair_protocol.md) evaluated all 576 ordered pairs, including 24 stays, on 41,930 event edges.

Reference changes were matched one-to-one to all original event edges, including repeated-label events. A covered target belongs to the complete top set; a uniquely correct target is its sole member. The table reports local pair rankings, not output recall. No new chord sequence was generated.

| Pair score | Covered / uniquely correct: all matched changes (4,675 edges) | Covered / uniquely correct: matches inside unchanged neural runs (535 edges) | Change preference inside stable reference regions (32,915 edges) |
| --- | ---: | ---: | ---: |
| Neural $N$ | 3,616 / 3,616 | 0 / 0 | 2,325 |
| Absolute projection $S$ | 2,832 / 2,832 | 157 / 157 | 4,891 |
| Relative $R$ | 623 / 623 | 16 / 16 | 32,915 |
| Template fit $Q$ | 712 / 284 | 51 / 18 | 2,813 |

$Q$ preferred stays at 1,353 reference-matched changes, including 234 inside unchanged neural runs. Its 30,102 stay preferences in stable regions tied all 24 same-state pairs, leaving chord identity unresolved. $R$ preferred changes at every stable edge because nonconstant projection-score differences have a positive directed pair score. These preferences describe the fixed scores, rather than switches made by a recognizer. [Complete summaries](../../../results/whole_change/identity_pair/annotations/summaries.json)

The internal-edge results retain both local successes and their concentration. All 18 uniquely correct $Q$ pairs came from five IDMT pieces; 11 came from `pop_7` across two related recording sets. In the 61 constructed internal matches, $Q$ covered 31 targets but selected none uniquely, while $S$ selected all 61 uniquely. Among 42 internal matches in the latest Klangio group, $Q$ covered none and preferred stays at 29. At nine reference-matched change endpoints of the earlier whole-excursion actions, $Q$ covered none of the target pairs and preferred stays at seven. [Action records](../../../results/whole_change/identity_pair/annotations/records/)

Absolute projection evidence therefore supplied candidate identities within some constant neural runs, although the neural score was more often uniquely correct across all matched edges. Of $S$'s 157 internal matches, 151 lacked an original timing match; this potential complementarity has not been converted into a reliable selection rule. The stable-region results show why choosing projection whenever it disagrees is insufficiently justified. The diagnostic does not establish when to trust either identity or how to preserve a briefly correct middle.

All 1,122 instances were already exposed. The nine populations, 26 zero-support files and 37 prior action cases were retained; channels, tempi, repeated pieces and constructions remain dependent. No scale, threshold, score combination or new decoder was chosen from these results.

Preparation, observation and reference attachment took 0.81, 6.82 and 17.07 seconds; the independent audit took 33.43 seconds. The [audit](../../../results/whole_change/identity_pair_audit/run.json) passed all recorded pair scores, ties, targets and summaries. Original neural and projection evidence was reused, so these are cached diagnostic costs rather than complete recognition runtimes.
