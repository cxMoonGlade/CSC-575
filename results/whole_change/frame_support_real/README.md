# Time support of whole-run projection evidence

The cache-only audit retains all **397 real-recording A–B–A episodes**: 259 true, 13 false and 125 other, using the unchanged reference-based categories. All 80 exposed audio files were checked; 44 contain these episodes. The 1,191 left/middle/right run instances represent 787 distinct predicted runs. No features, predictions or remaining recordings were changed or evaluated. [Frozen protocol](../../../docs/research/whole_change_2026-12-06/frame_support_protocol.md), [input hashes and checks](audit.json)

The actual STFT uses an 8,192-sample Hann window at 22,050 Hz, a 512-sample hop, centred frames and constant padding. Its nominal window spans 371.519 ms. A frame counts as internal only when that entire window lies within the predicted run. The reported fraction sums those frames' original frame-cell intersection weights and divides by the complete run weight.

| Original episode category | Episodes | Middle runs with no complete internal window | Median middle duration | Median internal cell-weight fraction |
| --- | ---: | ---: | ---: | ---: |
| True | 259 | 0 | 2.986 s | 87.49% |
| False | 13 | 5 | 0.421 s | 11.08% |
| Other | 125 | 13 | 2.410 s | 84.40% |

Across all categories, 17 left, 18 middle and 16 right run instances have no complete internal window. Every participating STFT window in those instances crosses at least one **predicted run boundary**. This describes the temporal support of the saved averages; it does not establish that a true acoustic chord boundary was crossed.

The category difference is confounded with duration: shorter runs leave less room for a complete 371.519-ms window. The fraction is therefore not an independently validated signal of false changes. It is also **not a linear fraction of chord-score evidence or acoustic energy**. The extractor estimates tuning over the full recording, so even an internal STFT window does not make the complete processing independent of outside audio.

Direct pooling from cached frame chroma reproduces the saved duration-weighted event-cell means across all 24 labels, with maximum absolute error **2.09×10⁻¹⁴**. The original run-table A/B margins agree within **1.53×10⁻¹⁴**. Acoustic and geometric rows were saved before attaching the original categories. [All run instances](run_support.csv), [full left/middle/right summaries](summary.csv), [observables before categories](observables_before_categories.json)

These results identify where the existing “whole-run” average lacks any window confined to that run. They motivate checking evidence support; they neither supply a new decoder nor resolve the disputed source labels.
