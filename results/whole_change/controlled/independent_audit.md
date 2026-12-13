# Independent controlled-study check

6 December 2026. The audit passed without changing any prediction, reference or frozen implementation. [Machine-readable checks](independent_audit.json) retain input hashes and the independently recomputed summaries; the [audit script](../../../docs/research/whole_change_2026-12-06/audit_controlled_results.py) does not call the study's metric functions.

All **9,462 recorded hashes** match, including source audio/annotations, execution snapshots, checkpoint, constructed audio and evaluation artifacts. Every rendered sample was checked against its source crop and fade, including exact zero padding. All 704 waveforms differ; the 352 A–A–A/A–B–A pairs have identical outer-block bytes.

There are exactly 704 clips and 2,112 method rows. Direct interval integration and independent ordered-edge counts reproduce every per-clip result and all 159 requested summary rows: three overall, 24 factor-by-method and 132 source-pair-by-method rows. Each method scores 2,816 seconds and 704 true changes; 352 clips contain two true changes. No sample has zero detected neural onsets.

| Method | Chord accuracy | Stable-interior switches | Matched true changes | Both edges retained |
| --- | ---: | ---: | ---: | ---: |
| Joint model | 98.4125% | 7 | 639/704 | 312/352 |
| Projection Viterbi, penalty 8 | 89.5677% | 0 | 86/704 | 43/352 |
| Relative constraint | 98.4302% | 7 | 641/704 | 313/352 |

The joint model's 603 unmatched changes comprise **588 initial N-to-chord entries and 15 chord-to-chord changes**. The relative method has the same 588 initial entries and 13 chord-to-chord changes. These totals should not be described as 603 or 601 false chord switches. All seven stable-interior switches are chord-to-chord changes. This decomposition explains the existing counts; it does not change their scoring rule.

Each of the 44 source pairs contributes 16 variants, covering reciprocal anchors and eight conditions. The 704 clips are dependent constructions. The summaries preserve source-pair grouping and make no inferential significance claim; this check supports neither new-recording generalization nor independent acoustic verification of the source annotations.

The measured, nonoverlapping **stage walls sum to 66.249 seconds**: rendering/verification 1.904, pre-inference validation 1.358, neural processing including loading/warm-up/output I/O 32.956, and evaluation 30.032. Shared projection extraction accounts for 25.907 seconds inside evaluation. Costs have one row per clip, not one shared-extraction charge per method. Component times and loading/warm-up must not be added again to these stage walls. The sum excludes Python/module startup, CLI freeze checks outside the timers, final manifest writing and this audit. It is neither the complete command elapsed time nor a separate end-to-end runtime for each method; the December 4 method timings remain a different measurement.
