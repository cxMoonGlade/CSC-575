# Learning shared scales for neural and projection evidence

Specification fixed before fitting; execution status is recorded with the study outputs. 8 December 2026. The [original plan](../strumming_comparison_2026-12-04/plan.md) calls for development-set settings, usable score-based selection and single-source versus combined comparisons. The [pair diagnostic](identity_pair_result_note.md) found complementary identity information without a reliable choice rule. This experiment asks whether one fixed, low-capacity calibration family can use both sources better than either calibrated source alone. Training may use reference labels; prediction receives only the original neural scores $E$, projection scores $P$ and fitted coefficients. The learned quantities are global scales shared by every event.

## Material and folds

Use all 418 real files: 162 Klangio channels from 81 performances and 256 IDMT files from 64 pieces. Keep both Klangio channels together and all IDMT instrument/tempo versions of a piece together. Canonical group IDs are `dataset + ':' + source_group`, for example `klangio:recording_2007` and `idmt:classical_1`.

Within each dataset, sort groups by `(sha256(UTF8('20261208|' + canonical_group)), canonical_group)` and assign successive groups to folds 0–4 round-robin. Labels do not determine folds. Retain all 26 zero-support files and the disputed `4013` annotations without correction or exclusion.

The 704 exposed constructions never enter training. Apply the three models fitted on all real groups to these constructions as mechanism checks. Preserve their dependence through 22 fingerings and 88 source recordings; constructed variants are not independent replicates.

Read original event times and $E/P$ through the [temporal manifest](../../../results/whole_change/anchor_temporal/manifest.json), and supported reference intervals from its [audited annotations](../../../results/whole_change/anchor_temporal/annotations/). Keep original scales, event cells and class order. For cell $j$, let $t_{jc}$ be seconds covered by supported reference class $c$, and $d_j=\sum_c t_{jc}$. Mixed cells contribute all class durations without filtering. Unsupported time has zero target weight. The pre-event prefix has no feature cell and contributes no calibration loss; record its reference support separately and retain it in full-output scoring.

## Fixed family and objective

For the existing 24 chord classes,

$$z_{jc}=\beta_E E_{jc}+\beta_P P_{jc},\qquad
p_{jc}=\operatorname{softmax}_c(z_j),\qquad \beta_E,\beta_P\ge0.$$

Fit three fixed ablations: E-only, P-only and E+P, sharing folds, soft targets, objective and solver. Inactive coefficients are zero. The same coefficients apply to every chord class, recording and dataset, without intercepts or additional class or group parameters. Group IDs and reference coverage never become prediction features.

For group $g$, define $D_g=\sum_{j\in g,c}t_{jc}$ across every member's event cells. Minimize

$$L(\beta)=\sum_{g\in\mathrm{training}:D_g>0}
\frac{-\sum_{j\in g,c}t_{jc}\log p_{jc}}{D_g}
+\frac12\left(\sum_{k\in\mathrm{active}}\beta_k\right)^2.$$

This sums group-normalized losses; it does not average them. The fixed penalty acts on total nonnegative scale, with no regularization search. For duplicated inputs $P=E$, it gives the same objective and prediction family as one source with coefficient $\beta_E+\beta_P$. Its gradient is the total scale for each active coefficient. Coefficients need not be unique; fixed initialization and optimization determine the returned decomposition. A zero-$D_g$ group contributes zero data loss and gradient but retains its fold assignment and predictions. In reported group-average cross-entropy, omit undefined zero-$D_g$ group losses from the averaging denominator and list their count separately.

Use L-BFGS-B with analytic gradients, active coefficients initialized to 1, lower bounds 0, `ftol=1e-12`, `gtol=1e-8` and `maxiter=1000`. Compute cross-entropy with log-sum-exp. Accept a fit only if the optimizer reports success, coefficients/objective/gradient are finite, coefficients are nonnegative, and $\rho=\lVert\beta-\max(0,\beta-\nabla L)\rVert_\infty\le10^{-6}$. Record termination, coefficients, gradient and this projected KKT residual on the active coefficients. Preserve failures without relaxing acceptance, retrying or choosing another fit. No held-out metric controls optimization or stopping.

## Execution and prediction

There are 18 fits: five fold-specific models for each of three ablations, plus three all-real fits for constructions. Freeze protocol, code, tests, source bindings, group/fold assignments and soft targets during preparation. Preparation may read every exposed annotation to construct these fixed targets.

For each out-of-fold prediction, its model uses only labels from the other four folds; every version of its group is excluded. A group can train models for other folds, so this is a per-model separation rather than a global ban on reading held-out labels. The prediction function accepts only $E$, $P$ and coefficients. Save every out-of-fold and construction score, path, coefficient and provenance hash before computing or inspecting held-out metrics. No model choice or revision follows intermediate fold results.

Predict at the original onsets by argmax of linear logits, prepend the original initial `N` interval and merge consecutive equal labels. Add no smoothing or switching threshold. Record exact maximizing ties and choose the first index in the unchanged class order. Retain uniform predictions when active coefficients are all zero. A positive E-only coefficient must reproduce the original neural labels. Preserve zero-event and zero-support records.

## Evaluation, scope and cost

The primary comparison is unregularized group-average out-of-fold cross-entropy, separately for Klangio and IDMT. E+P strictly improves a dataset only when its difference from each calibrated single-source model is below $-10^{-9}$; differences within $\pm10^{-9}$ are numerical ties. Also report cross-entropy pooled over total supported event seconds. Event-supported correctness is $\sum_j t_{j,\arg\max_c z_{jc}}/\sum_j d_j$, a duration fraction rather than an event count. Report both the mean over valid group fractions and the pooled duration fraction; zero denominators remain null. Score complete timed outputs separately, including the prefix. Retain correct duration, stable-interior switches, and every original labelled and timing-only reference identity, including losses, gains and reassignment. New matches cannot cancel old losses. Keep per-record and source-group results, missing denominators and construction checks. A cross-entropy gain alone does not satisfy the research goal.

All material is exposed. Group separation protects coefficient fitting within this chosen family; it does not undo earlier method choices or the released network's training/validation exposure. These are development diagnostics. Generalization claims require a newly frozen confirmation. A negative result constrains this fixed family, rather than learning-based combination in general.

Record preparation, fitting, prediction, evaluation, checking and output costs, with phase timers and external GNU time. These cached stages reuse acoustic evidence and exclude audio processing and neural extraction. Preserve optimizer failures and independently audit fold isolation, loss denominators, gradients, predictions and full-output identity traces before interpreting results.
