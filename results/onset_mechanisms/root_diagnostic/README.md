# Why the phone recording keeps the wrong root

The `recording_1012_phone` failure is not explained by uniformly wrong template scores. Averaging within each of its thirteen reference E-major intervals selects E major, yet the frozen decoder often holds B major across the interval. The accumulated advantage for E is then too small to pay the cost of additional label changes.

This is an exploratory diagnosis of the case selected in the [previous comparison](../../strumming_comparison/README.md). Its paired pickup recording provides a within-performance comparison, not another independent performance. No settings were changed from the previous experiment.

## Scores and decoding

For L2-normalized chroma $c$, the equal-weight templates give

$$s(E\mathrm{maj})-s(B\mathrm{maj})
=\frac{c_E+c_{G^\sharp}-c_{D^\sharp}-c_{F^\sharp}}{\sqrt{3}}.$$

The two templates share B. This contrast differs from the same-root major/minor margin used in the earlier study.

The diagnosis uses fixed trims of 0, 0.1 and 0.2 seconds at both ends of each reference E-major interval. A 0.2-second trim exceeds half the analysis window plus half a frame cell and retains 25.915 of 31.115 seconds. Durations and score means use exact overlap with frame support cells.

| Method | Phone: E-major interior labelled B major | Pickup: same error |
| --- | ---: | ---: |
| Frame raw | 6.321 s | 0 s |
| Frame Viterbi | 15.910 s | 0 s |
| Simple segments, raw | 7.443 s | 0 s |
| Simple segments, Viterbi | 15.910 s | 0 s |
| Learned segments, raw | 7.128 s | 0 s |
| Learned segments, Viterbi | 15.970 s | 0 s |
| Complete joint model | 0 s | 0 s |

On phone interiors, B outscored E for 6.657 seconds, although the duration-weighted mean E-minus-B gap was positive (0.0799). The pickup gap was 0.3224 and remained positive throughout these interiors. Reference-segment averaging selected E in all thirteen intervals on both channels at every trim. These reference boundaries were supplied only to inspect the scores; this is not a recognition result from an available-input method.

With learned segments, decoding turned 9.389 seconds of correct interior labels into errors and corrected 1.438 seconds of raw errors. The persistence therefore involves both fluctuating phone scores and the continuity objective. It cannot be attributed only to misplaced boundaries or to an incorrect score ordering throughout each chord.

## Why a positive score advantage can lose

The saved learned-segment path was reconstructed exactly. For each E-major reference interval, an alternative path assigns E to detected segments whose midpoints lie inside that interval, retaining every other state. Emissions, durations and the switch penalty remain unchanged. The objective change is

$$\Delta J=\Delta\text{emission}-8\,\Delta\text{switch count}.$$

Eight phone intervals had B on all selected segments. Their E-for-B emission gains were positive, from 0.093 to 6.804, but smaller than the additional switching cost. Seven alternatives added one switch; the interval with B on both neighbouring segments added two. Examples from the complete [path table](final/counterfactual_paths.csv) are:

| E interval | Original B emission sum | Forced E emission sum | Extra switching cost | Objective change |
| --- | ---: | ---: | ---: | ---: |
| 2 | 70.488 | 73.377 | 8 | −5.110 |
| 5 | 71.527 | 78.331 | 8 | −1.196 |
| 11 | 70.996 | 75.327 | 16 | −11.669 |

All 26 channel/interval alternatives had nonpositive objective changes, consistent with the Viterbi maximum. This identifies the algorithmic trade-off in the saved prediction. It does not establish why the phone signal yields weaker margins, or whether changing the penalty would improve other recordings.

![Paired score and error diagnosis](final/root_diagnostic.png)

## Reproduction

```bash
.venv/bin/python -m chordrec.onset_root_diagnostic \
  --output results/onset_mechanisms/root_diagnostic_repeat
.venv/bin/python -m pytest -q tests/test_onset_root_diagnostic.py
```

The command reads the previous feature archives and predictions, verifies feature hashes, records prediction hashes and refuses to overwrite an output directory. [Final outputs](final) retain all three trims, every reference interval, decoding changes, path contrasts and a source snapshot. The initial analysis and the intermediate expanded run remain alongside them. Five focused tests passed, and the final figure was visually checked.
