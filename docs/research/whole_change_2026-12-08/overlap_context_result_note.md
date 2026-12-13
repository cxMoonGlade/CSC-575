# Additional identity candidates in original overlapping contexts

Alternative overlap contexts sometimes selected a reference-supported label outside the two original argmax candidates. Its support for projection was associated with a better candidate more often than retaining the neural label, but this association varied by dataset and margin stratum. These observations provide evidence to investigate, not a reliable correction rule.

The [frozen study](overlap_context_protocol.md) replayed 418 exposed natural recordings and exactly reproduced the original outputs at all 38,567 native events. Unlike the earlier [mixture diagnostic](continued_source_result_note.md), these recordings included projection errors and both-wrong candidates. Observations and margin cutpoints were saved before reference attachment. All 26 recordings without reference support remained included.

At each event, a and b denote the original neural and projection candidates. For disagreements where the alternate context's top label was b, the table separates positive and negative differences in reference-covered seconds, g=t_b−t_a. “Both wrong” means neither candidate covered any reference duration in a supported cell; “unsupported” means the cell had no reference support. These are local comparisons, not gains from a new prediction path.

| Dataset / scope | Positive cells | Negative cells | Both wrong | Unsupported | Positive / negative seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Klangio / all | 44 | 198 | 30 | 0 | +16.989 / −75.472 |
| Klangio / core | 38 | 151 | 24 | 0 | +14.233 / −56.562 |
| IDMT / all | 117 | 30 | 57 | 39 | +33.829 / −6.797 |
| IDMT / core | 81 | 23 | 40 | 28 | +21.763 / −5.110 |

Core requires complete local acoustic support and two complete, unpadded contexts. It covered 17,712/23,477 Klangio events and 10,750/15,090 IDMT events. Agreements, third labels, unavailable alternatives and other geometry strata remain in the [full summaries](../../../results/whole_change/overlap_context/annotations/summaries.json).

Five Klangio performances contributed 201/213 core P-support events and 146/151 negative cases. IDMT positive cases spanned 22/64 pieces. Within IDMT's fixed low-neural/high-projection-margin stratum, positive fractions among nonzero effects were 37/48 when the alternate supported P and 353/452 when it retained E (77.1% versus 78.1%). In the low/low stratum, these were 34/43 versus 181/335 (79.1% versus 54.0%). Thus coarse margin control neither establishes an additional predictive signal nor explains away every association.

Third labels carried information and risk. Across all 161 Klangio events where E and P agreed but the alternate differed, reference coverage increased in 61 and decreased in 66 (+20.577/−29.562 seconds). The 94 core events instead had 51 increases and 20 decreases (+17.286/−7.256 seconds); 47 covered identity absent from the shared candidate, 43 within the same five performances. IDMT's 168 corresponding core events included 13 such new-coverage cases, but 14 increases and 93 decreases. Among 506 core IDMT disagreements producing a third label, 57 covered identity absent from both candidates, while 344 supported cells gave the third label no coverage. Relative to E, coverage increased/decreased in 65/77 cells; relative to P, in 59/155. Partial coverage is not whole-cell correctness. [Complete regrouping](../../../results/whole_change/overlap_context/interpretation/summary.json)

The dependent contexts and exposed recordings support descriptive mechanism analysis. No selector, new path or boundary-preservation result was produced. This does not establish information beyond the original full 24-score vectors. Whether context differences distinguish useful from harmful changes remains unresolved.

Four stages took 168.78 seconds. The [independent audit](../../../results/whole_change/overlap_context_audit/run.json) passed, checking 9,664 paths; with its storage check, costs reached 179.67 seconds. Regrouping and its read-only review added 0.39 and 0.54 seconds. The [saved stage artifacts](../../../results/whole_change/overlap_context_audit/storage.json) occupy 830.80 MiB, including 343.09 MiB of captured segment outputs. Recovery required full inference replay. These totals exclude historical research and development costs.
