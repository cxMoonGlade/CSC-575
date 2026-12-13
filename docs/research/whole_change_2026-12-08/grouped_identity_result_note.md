# Better probability estimates do not yet preserve chord changes

Combining neural and projection scores reduced group-held-out cross-entropy relative to both calibrated single sources in Klangio and IDMT. The resulting chord sequences did not meet the research goal: Klangio accuracy fell, IDMT gained false switches, and both datasets lost previously matched changes.

The [frozen study](grouped_identity_protocol.md) fitted two global nonnegative scales to the original neural scores $E$ and projection scores $P$, with fixed single-source ablations. Training used reference coverage; prediction used only scores and fitted scales. The 18 prescribed fits comprised three models across five folds and three all-real fits for constructions. All met the fixed numerical acceptance criteria. Outputs used argmax at original onsets, without smoothing or a switching threshold. E-only reproduced the original neural output.

The table separates mean group cross-entropy (CE; lower is better) from complete-output duration accuracy and stable-region switches. CE averages 81 Klangio performance groups and 58 IDMT piece groups with defined loss. Lost identities count original reference matches individually, under labelled and timing-only criteria.

| Dataset / model | Group CE | Accuracy (%) | Stable switches | Lost labelled / timing identities |
| --- | ---: | ---: | ---: | ---: |
| Klangio E-only | 0.494466 | 93.0213 | 233 | 0 / 0 |
| Klangio P-only | 1.048399 | 87.1456 | 1,554 | 868 / 265 |
| Klangio E+P | 0.488462 | 92.1101 | 234 | 34 / 31 |
| IDMT E-only | 1.729043 | 65.1039 | 2,103 | 0 / 0 |
| IDMT P-only | 1.449989 | 70.4885 | 3,355 | 168 / 61 |
| IDMT E+P | 1.383563 | 70.2041 | 2,247 | 20 / 26 |

Klangio's combined CE improved only modestly over E-only while accuracy declined by 0.91 percentage points. Across Klangio groups, CE improved over E-only in 34 of 81 performances and worsened in 47. IDMT accuracy improved by 5.10 points, but stable-region switches increased by 144. Its labelled match count rose from 467 to 523 despite losing 20 original matches; 76 new matches do not restore those lost identities. Klangio similarly gained ten timing matches in total while losing 31 originals. [Complete summaries and records](../../../results/whole_change/grouped_identity/evaluation/)

The 704 constructed clips were excluded from training and scored using the all-real fits. E+P improved the neural output, but P-only had higher accuracy (99.5503% versus 99.3951%), fewer stable switches (0 versus 2), and more labelled matches (703 versus 686). Their lower combined CE therefore did not establish superior hard decisions either. These clips remain dependent through 22 fingerings and 88 source recordings.

The real-data evaluation covered 162 Klangio channels from 81 performances and 256 IDMT recordings from 64 pieces. Each prediction's training excluded its whole source group. All material was already exposed; this development split does not undo earlier design choices or the released network's training exposure. All 26 zero-support files and the disputed `4013` labels were retained. On Klangio, the [cellwise breakdown](../../../results/whole_change/grouped_identity/interpretation/summary.json) attributes CE gains mainly to cells with unchanged labels; cells reassigned to projection's top label lost correct duration overall. Reliable identity selection remains unresolved. This does not rule out other learned combinations.

Preparation, fitting/prediction and evaluation took 2.38, 9.22 and 7.19 seconds; the [independent audit](../../../results/whole_change/grouped_identity_audit/run.json) took 8.10 seconds and passed checks of folds, objectives, predictions, identity traces and summaries. The cellwise breakdown took 2.22 seconds; its [separate audit](../../../results/whole_change/grouped_identity_interpretation_audit.json) took 15.46 seconds, with two earlier audit-script failures retained. These cached stages exclude acoustic and neural extraction.
