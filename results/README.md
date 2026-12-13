# Saved experiments

The original runs use GuitarSet accompaniment recordings and performed chord labels. Follow-up studies add IDMT-SMT-Guitar and paired Klangio guitar recordings.

| Directory | Recordings | Purpose |
|---|---:|---|
| `dev_initial` | 20 | Initial implementation and trigger check |
| `parameter_selection` | 119 | Development-only parameter selection |
| `dev_frozen` | 119 | Full development comparison with the selected settings |
| `test_frozen` | 59 | Test comparison after the settings were frozen |
| [optimization_v2](optimization_v2/README.md) | 119 development; 64 IDMT | Window and feature follow-up |
| [root_optimization](root_optimization/README.md) | 119 development; 88 isolated + 64 fast IDMT | Note profiles, root errors and complete inference cost |
| [complementary_evidence](complementary_evidence/README.md) | 28 exposed + 12 new paired performances | Relative change evidence, constrained decoding and its failure through intermediate labels |
| [whole_change](whole_change/README.md) | 40 development performances; 704 first constructions; 768 additional mixtures; 128 development IDMT files; 210 confirmation files | Confirmation preserves changes on IDMT but loses two Klangio changes. The [research index](whole_change/README.md) retains temporal, identity and learning diagnostics on 1,122 exposed instances, plus 768 new mixtures from exposed sources. The [context](../docs/research/whole_change_2026-12-08/overlap_context_result_note.md) and [anchor-context](../docs/research/whole_change_2026-12-08/overlap_anchor_result_note.md) diagnostics reuse 418 natural recordings; the latter retains all 37 old actions, including one construction, without validating a new selection rule. The [cell-identity](../docs/research/whole_change_2026-12-08/cell_identity_result_note.md) and [cross-readout](../docs/research/whole_change_2026-12-08/cross_readout_result_note.md) studies failed their fixed criteria. The [whole-action inventory](../docs/research/whole_change_2026-12-08/whole_action_targets_result_note.md) distinguishes duration gains from complete protection; the subsequent [fixed action-evidence study](../docs/research/whole_change_2026-12-08/action_evidence_result_note.md) did not establish conditional E/P complementarity. [Endpoint order](../docs/research/whole_change_2026-12-08/action_order_result_note.md) did not outperform the fixed reversal, and [projection change rank](../docs/research/whole_change_2026-12-08/edge_reliability_result_note.md) did not outperform the neural reliability margin. The [local pair targets](../docs/research/whole_change_2026-12-08/reference_path_feasibility_result_note.md) cannot all serve as exact path supervision. [Conditional sequence evidence](../docs/research/whole_change_2026-12-08/structured_sequence_result_note.md) improved the same sequence model, but the joint candidate lost correct duration and original true-change matches relative to E on both datasets. |

The original GuitarSet test comparison remains here as a historical experiment. The current [progress report](../report/progress_report.pdf) focuses on the development comparisons and the fast-tempo IDMT results. The three original recognition runs contain aggregate scores (`summary.csv`), per-recording scores and timings (`per_recording.csv`), timestamped predictions, settings, software versions, and the code snapshot used for recognition and evaluation. `test_frozen/regions/` separates accuracy near annotated changes from the remaining scoreable time. `activation.json` records how often the adaptive rule assigns high short-window weight.

Archived plans and source snapshots describe the experiments as run. The linked experiment READMEs give current reproduction commands.

The selection run caches features to compare 52 method/settings combinations. Its timing is separate from the uncached audio-to-label measurements in `dev_frozen` and `test_frozen`. The selected fixed short-window weight is zero and duplicates long-window predictions, although this implementation still computes both front ends.

To reproduce selection and a frozen run from the project root, use new output directories:

```bash
.venv/bin/python -m chordrec.tune --project-root . --output results/selection_repeat
.venv/bin/python -m chordrec run --config configs/frozen.json --split test --output results/test_repeat
.venv/bin/python -m chordrec.regions --run results/test_repeat --output results/test_repeat/regions
.venv/bin/python -m chordrec.report_figures --run results/test_repeat --output results/test_repeat/figures --baseline long
```

Repeating the saved configuration checks reproducibility. Selecting a new method from these test scores would require fresh held-out material for a new generalization claim.
