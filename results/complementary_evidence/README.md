# Relative Evidence for Chord Changes

CSC475/575 · 4 December 2026

**Projection scores can help assess a proposed chord change, but the tested combination did not preserve all the joint model's correct changes.** On twelve reserved performances, a decoder constrained by relative projection evidence reduced within-chord switches from 71 to 60. Correctly matched changes fell from 311 to 308, and chord accuracy fell from 88.41% to 88.29%. The result identifies a failure in turning local change evidence into a complete chord sequence.

[Protocol](../../docs/research/complementary_evidence_2026-12-04/protocol.md) · [Research decisions](../../docs/research/complementary_evidence_2026-12-04/research_notes.md) · [Reproduction](REPRODUCE.md)

## From differences to an observable signal

The [earlier comparison](../strumming_comparison/README.md) favoured the released joint model for chord identity. In the [onset study](../onset_mechanisms/README.md), nearest-onset snapping sometimes selected repeated strums instead of chord changes. This study asks whether projection scores can confirm a change even when their preferred chord is wrong.

For a proposed change from a to b, the diagnostic compares the projection score difference b−a before and after the detected onset. A positive change means the evidence moved toward b; it does not require b to become the highest-scoring chord. In the most recent exposed set, this condition permitted 302 of 317 correctly matched changes and rejected 45 of 89 within-chord switches. Those rejections all came from two performances. In an earlier set, all 18 within-chord switches passed. The [full diagnostic](diagnostic/summary.csv) therefore supports a conditional signal, with clear counterexamples.

## Method

The released network supplies onset times and 24 event chord scores. Projection chroma is averaged within each detected-onset interval and scored against the same triad templates. Let P_j(c) be that mean score and d_j(c)=P_j(c)−P_(j−1)(c). A transition a→b is allowed when d_j(b)>d_j(a), using a fixed numerical tolerance of 10^−12. Staying is always allowed. Dynamic programming finds the allowed path with the largest sum of neural event scores. It uses no switch penalty, selected threshold or reference labels.

This rule cancels a fixed additive bias for each chord in the projection scores. Actual recording errors need not have that form. The solver guarantees the best permitted score, while weak real changes and alternative paths can still produce errors. The [implementation](../../chordrec/complement_decode.py) retains the released model's event times and initial N convention.

## Frozen confirmation

Twelve previously unused performances provide 24 phone/pickup files, 1,410.84 scored seconds and 396 reference changes. Both channels remain together. All references are major chords, and continuous intervals are derived from event annotations without a new manual listening audit. These recordings were reserved from the new method choices; the released network had used the parent corpus for training or validation. [Frozen choices and hashes](freeze.json) preceded inference.

| Method | Chord accuracy | Within-chord switches/min | Labelled-change recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Joint model | 88.41% | 3.21 | 78.54% | 74.14% |
| Relative constraint | 88.29% | 2.71 | 77.78% | 75.03% |
| Absolute projection confirmation | 86.57% | 3.71 | 60.61% | 61.38% |
| Cyclically shifted differences | 84.45% | 6.42 | 59.09% | 54.55% |
| Projection frame Viterbi | 81.81% | 9.95 | 46.21% | 42.91% |
| Simple-onset projection Viterbi | 83.22% | 6.92 | 45.71% | 46.17% |
| Learned-onset projection Viterbi | 84.98% | 3.57 | 61.11% | 61.42% |

Matched changes require the correct ordered chord pair within 100 ms. Within-chord counts exclude 100 ms at each reference interval end. The relative constraint improves F1 but fails the predefined joint criterion: fewer within-chord switches with no loss of recall or accuracy. Ten performances have identical event paths; the two changed performances both lose accuracy when their channels are pooled. [Performance effects and descriptive paired intervals](confirmation/analysis.json) retain this concentration.

## Why local evidence was insufficient

The method removes 47 existing within-chord switches but introduces 36 others. It loses four correctly matched changes and gains one. All 307 commonly matched changes keep identical times, so there is no improvement in their localization.

In `4028_phone`, the joint model correctly changes C→F at 29.286 s. The constraint rejects that step, then permits C→G at 29.896 s and G→F at 30.481 s. Both new transitions occur inside the reference F interval. This [saved example](confirmation/path_cases.json) shows how a path can satisfy each local condition while creating a wrong intermediate chord. Similar losses were already present in the exposed runs; the method was unchanged for confirmation.

![Removed and introduced transitions](figures/transition_accounting.png)

Relative evidence preserves more correct changes than requiring absolute projection agreement, and its aligned version performs better than the cyclic-shift control. These comparisons support its relevance to change decisions. The tested path constraint still fails to turn that evidence into the desired joint improvement. A subsequent design must address whole transition sequences and check whether rejecting one change creates replacement errors.

## Cost and checks

Processing all 1,461.60 seconds of confirmation audio took **11.14 s for the joint model and 20.20 s for the relative constraint**. The added projection extraction took 8.99 s; cell construction and constrained decoding together took 0.031 s. This single-round measurement used one CPU thread on a Core Ultra 9 285K and an RTX 5090. [Fresh pipeline timings](timing/summary.csv) include both branches and process communication; model loading and warm-up are separate, and runtime caches may remain warm. All 48 timed predictions exactly match their saved intervals. [Settings and verification](timing/) retain the complete cost record.

The full test suite passed 436 tests. Metrics were reconstructed from saved intervals, and small decoder problems were checked by exhaustive enumeration. Full metrics, changed intervals and source snapshots are retained here. The existing recognizer and earlier report remain unchanged.
