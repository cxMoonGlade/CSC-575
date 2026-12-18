# Reusing Stage 1 chroma in the sequence model

On 15 December 2026 we reran the framewise baseline, then used its chroma to refit the sequence model. The original folds and predictions remain available. The [rerun results](../../results/standard_chroma/) use previously examined recordings. They describe performance on those recordings. No new test set or parameter search was involved.

## What changed

Stage 1 computes fixed-tuning STFT chroma from log-compressed power and chooses the closest triad in each frame. Stage 3 averages the chroma over each Stage 2 strum interval, weighting frames by overlap duration. It ranks cosine distances between adjacent averages within the recording. Only the feature computation changed. The old model used pure-note projections.

The original 145 source groups stayed in their five folds. Each fit used four folds to center the ranks and learn the network weight, base switch score and chroma weight. The sequence control fixed the chroma weight at zero. All ten fits passed the original numerical checks. The control reproduced every saved path. We reused all 38,567 strum times and their 24 network scores, with no update to the network.

## Duration accuracy on the same 418 recordings

| Dataset | Stage 1 | Stage 2 | Sequence without chroma | Old Stage 3 | New Stage 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Klangio | 74.50% | 93.02% | 91.99% | 92.11% | 92.04% |
| IDMT | 51.76% | 65.10% | 54.81% | 55.01% | 54.92% |

The [comparison](../../results/standard_chroma/stage3/summary.csv) divides correctly labelled seconds by all supported chord seconds. All 162 Klangio recordings and 230 of 256 IDMT recordings contribute time. The remaining 26 have predictions and zero scoreable duration. The five columns correspond to `stage1`, `joint_model`, `E_sequence`, `E_P_sequence` and `stage3_fmp`. The new fits keep the training code's method names and carry the feature tag `chroma_stft_fmp`.

Compared with Stage 2, new Stage 3 reduced switches inside stable reference spans from 233 to 66 on Klangio and from 2,103 to 227 on IDMT. It also lost 41 and 257 previously matched chord changes and gained 20 and 18, respectively. A match requires both chord labels and a time within 100 ms. Stable spans exclude 100 ms at each end. The original full-output success criterion was unmet on both datasets.

[Conditional loss](../../results/standard_chroma/stage3/conditional/summary.csv) averages the loss per supported strum interval within each group and gives each supported group equal weight. Adding the new chroma cue reduced this loss relative to the sequence control on both datasets, including after omitting any one group. The original projection cue gave lower loss still. The full-output comparison measures a different quantity and includes the time before the first strum.

## Stage 1 checks

The [synthetic rerun](../../results/standard_chroma/stage1/controlled/summary.csv) kept the original 864 development and 1,728 confirmation sequences. On the reused confirmation split, Stage 1 achieved 56.38% over all chord time and 59.52% away from chord boundaries. The [archived projection baseline](../../results/controlled_study/confirmation_summary.csv) scored 76.97% and 80.09% with framewise decisions, or 79.46% and 82.50% with its calibrated switch penalty.

The [original recording splits](../../results/standard_chroma/stage1/recordings/summary.csv) retain their scoring conventions. GuitarSet uses progressions 1 and 2 only. GuitarSet and the acoustic IDMT splits include reference `N` in duration accuracy. The 418-recording comparison excludes reference `N`, gaps and unsupported labels. It includes 160 recordings from the smaller splits. Their predictions agree exactly across runs. Keep these evaluations separate.

## Reproduce in this workspace

Run from a separate checkout of `dev`. The example assumes the main checkout is in `../CSC-575`. Adjust that path if your clone has a different name. The recordings script expects the local datasets at `docs/datasets` in this checkout as well. A symlink to the main dataset directory works. Full scoring also needs the existing local references under `$main/results/whole_change/grouped_identity/references`. The archived inputs under `results/whole_change/structured_sequence` supply the folds, targets, frozen events and original predictions.

```bash
main=$(cd ../CSC-575 && pwd)
py="$main/.venv/bin/python"
fit="$main/../.venv-strumming/bin/python"
scripts=experiments/standard_chroma
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
set -e
"$py" "$scripts/controlled.py" --main "$main" --output "$out/stage1/controlled" --workers 6
"$py" "$scripts/recordings.py" --main "$main" --output "$out/stage1/recordings"
population="$out/stage1/population"
"$py" "$scripts/population.py" --main "$main" --output "$population"
"$fit" "$scripts/refit.py" --main "$main" --stage1 "$population" --study "$out/stage3"
"$fit" "$scripts/conditional.py" --study "$out/stage3"
"$py" "$scripts/compare.py" --main "$main" --stage1 "$population" --study "$out/stage3"
```

Use the frame classifier on `main`. It has the same feature extractor and decoder as the original run. The rerun writes intermediate frames, targets, event arrays and both sets of predictions to the output directory. Git retains the summaries, detailed scores, fits and new joint paths. The archived control paths are identical.

## Which changes did Stage 3 remove?

[Pairwise error analysis](../../results/standard_chroma/error_analysis/pairs.csv) splits scored time at every reference and prediction boundary. Each interval falls into one of five categories. Both labels can be correct, only the first or second can be correct, or both can be wrong with equal or different labels. The net gain in correct seconds equals second-only time minus first-only time. The run breakdown covers only disagreements between Stages 2 and 3. A repeated label spans at least two consecutive Stage 2 strums. We distinguish a single event at an endpoint from one with two neighbors.

On IDMT, Stage 3 corrected 242.84 s and spoiled 663.36 s of Stage 2 labels. Repeated Stage 2 labels accounted for 327.57 s of the 420.52 s net loss. On Klangio, the corresponding loss on repeated labels was 97.46 s, partly offset by gains elsewhere. We tested one change to how the two predictions are used. The original stages and weights remain available.

Start with Stage 2. Accept a Stage 3 replacement only for an isolated interior strum when the top two network scores are closer together than at either neighbor and Stage 3 chooses a neighboring label. Read both neighbors from the unmodified Stage 2 path. This rule requires no reference at inference time, no refit and no threshold search. It was designed after inspecting these errors. Grouping protects the original sequence fits from their held-out groups, but the rule has no independent test here.

| Dataset | Method | Duration accuracy | Switches inside stable spans | Labelled changes matched | Lost / gained vs Stage 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Klangio | Stage 2 | 93.021% | 233 | 2,536 / 2,856 | 0 / 0 |
| Klangio | Stage 3 | 92.042% | 66 | 2,515 / 2,856 | 41 / 20 |
| Klangio | Selective | 93.050% | 190 | 2,549 / 2,856 | 2 / 15 |
| IDMT | Stage 2 | 65.104% | 2,103 | 467 / 1,430 | 0 / 0 |
| IDMT | Stage 3 | 54.923% | 227 | 228 / 1,430 | 257 / 18 |
| IDMT | Selective | 65.122% | 1,796 | 449 / 1,430 | 26 / 8 |

Compared with Stage 2, the [selective rule](../../results/standard_chroma/error_analysis/summary.csv) gained 2.72 of 9,565.51 scored seconds on Klangio and 0.75 of 4,130.62 on IDMT. Relative to Stage 3, it restored much more correct time but allowed more switching. The original requirement to retain every matched change still fails. Of 58 IDMT groups with support, 21 gained time, 21 lost time and 16 stayed level against Stage 2. On Klangio the counts were 6, 3 and 72. Treat these as descriptive comparisons on reused material.

To reproduce the follow-up, use the same main checkout and Python interpreter as above. The input directory holds the completed rerun, including local frame predictions, events and the manifest. Choose a fresh output directory. The script verifies all three original timelines against their stored scores. It writes interval-level disagreements locally along with the five tables saved in Git.

```bash
data="$main/runs/standard_chroma_2026-12-15"
"$py" experiments/standard_chroma/error_analysis.py --main "$main" --data "$data" --output "$(mktemp -d)/comparison"
"$py" -m pytest -q tests/test_selective_edits.py tests/test_strum_metrics.py tests/test_structured_sequence.py
```

The [follow-up classifier](RESCORE.md) considers all 24 chords at each strum and records gains and losses against the selective rule.

The [disagreement study](ADAPTIVE.md) compares a fixed choice with selectors that use the current strum or the full recording.
