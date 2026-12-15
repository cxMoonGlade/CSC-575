# Can a third label recover time when Stages 2 and 3 both fail?

The earlier selective edit chooses between two predictions. We examine one additional model on the same previously examined performances. Keep the original source groups, five folds, network scores, strum times, Stage 1 chroma and Stage 3 acoustic change ranks fixed. Use the same feature definitions and unit L2 penalty for all folds. No held-out score selects a model or threshold.

For each of 24 candidate chords, fit a shared linear score with ten inputs. Two inputs are the frozen network score and its logarithm. Four are the duration-weighted mean chroma values at the root, third, fifth and competing third. The last four are the neighboring network scores for this candidate, both raw and multiplied by one minus the intervening acoustic change rank. Neighbors come from the same recording. The next strum and the within-recording rank require offline inference.

Fit one set of ten coefficients per fold by minimizing softmax cross-entropy weighted by the reference seconds of each chord in each strum interval plus half the squared coefficient norm. Longer supported intervals have more influence. The features and weights are shared across chord roots and qualities. The network and Stage 3 predicted labels do not enter the training targets. Only training groups supply labels. Decode each strum by the largest score. Keep the original prefix and all files with no reference support.

Compare with Stage 2, Stage 3 and the post-presentation selective rule on each dataset. Report full duration accuracy, switches inside stable spans, labelled changes matched within 100 ms, original matches lost and gained, and group-level variation. Count how much of the time where both Stage 2 and Stage 3 failed is recovered, together with correct time lost elsewhere. Prior labels and their accuracy are used only for evaluation. This is an exploratory comparison on reused material.

## Results on the same 418 recordings

| Data | Output | Duration accuracy | Stable switches | Matched changes | Lost / gained vs Stage 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Klangio | Frozen network | 93.021% | 233 | 2,536 | 0 / 0 |
| Klangio | Sequence | 92.042% | 66 | 2,515 | 41 / 20 |
| Klangio | Selective | 93.050% | 190 | 2,549 | 2 / 15 |
| Klangio | Rescored | 91.957% | 212 | 2,507 | 43 / 14 |
| IDMT | Frozen network | 65.104% | 2,103 | 467 | 0 / 0 |
| IDMT | Sequence | 54.923% | 227 | 228 | 257 / 18 |
| IDMT | Selective | 65.122% | 1,796 | 449 | 26 / 8 |
| IDMT | Rescored | 70.011% | 1,983 | 506 | 36 / 75 |

The [scores](../../results/standard_chroma/rescore/summary.csv) use full supported chord duration, including the prefix before the first detected strum. Losses and gains track individual labelled reference changes within 100 ms. The two datasets contain 2,856 and 1,430 such changes respectively. Stable spans exclude 100 ms on each end.

Against the selective rule, rescoring gained 201.93 correct seconds on IDMT. The gain appeared in all five folds and in 44 of the 58 supported source groups. Eight groups lost time and six tied. Six additional groups had no supported chord time. Klangio lost 104.55 correct seconds, with a decline in each fold. Four of 81 groups gained time, 16 lost and 61 tied. The new classifier made more switches inside stable regions than the selective rule on both datasets. The original requirement to retain every matched change remains unmet.

The [error decomposition](../../results/standard_chroma/rescore/per_recording.csv) answers two different questions. Across all strums, a third label recovered 165.14 s on IDMT and 46.95 s on Klangio where neither Stage 2 nor Stage 3 was correct. Among the previous rule's 454 edits, 369 had supported time. Both candidates missed all supported time on 149 of those edits. Rescoring recovered at least some time on 32 of these 149. The classifier considers all strums, so it can also change correct labels outside that subset.

The frozen score and its logarithm contribute jointly. All five raw-score coefficients are negative and all log-score coefficients are positive. The combined contribution is nonmonotonic. Neither term alone measures trust in the network. The comparison changes several inputs and the objective together, so no single feature can be credited with the overall result.

The [earlier projection study](../../docs/research/whole_change_2026-12-08/grouped_identity_result_note.md) already reported 70.20% on IDMT using a different input representation. The present increase concerns the STFT walkthrough and its selective rule. The original network has seen Klangio material. This comparison supplies no new test set and cannot justify choosing the winner separately for each dataset.

## Replay from a dev checkout

Use the existing local cache created by the [five-fold walkthrough](README.md). Training reads the original event targets and never reads reference labels for the group being predicted. Evaluation additionally needs the local reference JSON files under the main checkout. The saved [fits](../../results/standard_chroma/rescore/fits/) can also be passed to the evaluation script without training.

```bash
main=/home/cx/Documents/csc475/Proj
py="$main/.venv/bin/python"
data="$main/runs/standard_chroma_2026-12-15"
scripts=experiments/standard_chroma
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$py" "$scripts/rescore.py" --data "$data" --output "$out/fits"
"$py" "$scripts/rescore_eval.py" --main "$main" --data "$data" --fits "$out/fits" --output "$out/evaluation"
"$py" -m pytest -q tests/test_strum_rescore.py tests/test_selective_edits.py tests/test_structured_sequence.py tests/test_strum_metrics.py
```
