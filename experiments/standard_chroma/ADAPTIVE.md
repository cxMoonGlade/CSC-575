# When should a strum follow the network or the template?

The same score pattern favored different sources across these recordings. When the network had a small lead and the template a large lead, the template alone was right for 185.71 s on IDMT and the network alone for 102.12 s. On Klangio those times were 18.85 and 156.58 s. In the other three [margin combinations](../../results/standard_chroma/adaptive/strata.csv), the network earned more correct time on both datasets.

A lead is the difference between the two highest raw scores from one source. A small lead falls below that source's median across all detected strums in the file. The bins describe disagreements after fitting. They are absent from the classifier. When only the template had a large lead, both proposals missed the chord for 157.97 s on IDMT and 24.84 s on Klangio.

## Comparison

We reuse the frozen network's strum times. The acoustic proposal averages Stage 1 STFT chroma over each strum, weighting frames by overlap, and takes the highest unit triad score. The original framewise Stage 1 can switch inside a strum. These two acoustic paths therefore have different time resolution.

Agreement preserves the common label. On disagreements a three-outcome logistic regression estimates how the annotated time divides between the network chord, the template chord and all other chords. A strum crossing a change can contribute to several outcomes. Zero-coverage strums supply no target. The classifier picks the proposal with the larger fitted score, breaking ties in favor of the network. It cannot recover a third chord, even when the third outcome scores highest.

- **Fixed** fits only intercepts. All five folds favor the network.
- **Local** adds the two leads and each source's score difference between its own proposal and the competing proposal. A close runner-up can differ from the chord proposed by the other source.
- **Adaptive** also uses each source's mean lead and the fraction of strums on which the two sources agree within this recording. These features require the whole file and may indirectly identify recording conditions.

All fits minimize summed cross-entropy weighted by seconds plus half the squared coefficient norm. Standardization uses covered training disagreements. The original five folds keep the versions of each IDMT piece and the channels of each Klangio performance together. Prediction uses neither source IDs nor reference labels. The 418 files cover 145 groups. Six IDMT groups have no scored time. The [saved fits](../../results/standard_chroma/adaptive/fits/) list group membership.

## Results

[Accuracy](../../results/standard_chroma/adaptive/summary.csv) pools correct seconds over all scorable time, including the prefix before the first detected strum. The disagreement totals exclude that prefix. The fixed model reproduces the network. Recovered and spoiled time in the [per-recording table](../../results/standard_chroma/adaptive/per_recording.csv) compare each method with the network.

| Dataset | Network | Strum template | Local | Adaptive | Adaptive recovered / spoiled | Groups improved / worse / tied¹ |
|---|---:|---:|---:|---:|---:|---:|
| IDMT | 65.10% | 59.28% | 68.60% | 68.11% | 219.38 / 95.37 s | 34 / 10 / 14 |
| Klangio | 93.02% | 80.40% | 92.36% | 92.43% | 25.76 / 82.35 s | 0 / 8 / 73 |

¹ Adaptive versus network for groups with scored time. Ties have absolute differences below one microsecond.

Adding file context to the local model cost 20.47 correct seconds on IDMT and recovered 6.88 s on Klangio. Against the network, adaptive selection gained correct time on all five IDMT folds and lost time on four Klangio folds, tying on one. On IDMT, switches inside stable regions rose from 2,103 to 2,595. Label-aware change F1 fell from 19.66% to 18.80% on IDMT and from 85.13% to 84.66% on Klangio.

The network and template both pick G major at 5.126 s in `recording_1023_line`. The reference moves from D major to A major within that strum. A two-way choice leaves the error in place. The [24-chord classifier](RESCORE.md) and Stage 3 can propose other labels.

All recordings had been examined during development. The [network checkpoint](https://github.com/Klangio/guitar-strumming-transcription#pretrained-checkpoint) was fine-tuned on Klangio audio. This comparison cannot isolate the effects of training exposure, repertoire or microphones, or establish a policy for unseen recordings. The original walkthrough models remain unchanged.

## Replay from a dev checkout

Use the local STFT cache from the [five-fold rerun](README.md) and the reference intervals in the main checkout.

```bash
main=/home/cx/Documents/csc475/Proj
py="$main/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$py" experiments/standard_chroma/adaptive.py --main "$main" \
    --data "$main/runs/standard_chroma_2026-12-15" --output "$(mktemp -d)/comparison"
"$py" -m pytest -q tests/test_adaptive.py tests/test_strum_rescore.py tests/test_selective_edits.py tests/test_structured_sequence.py tests/test_strum_metrics.py
```
