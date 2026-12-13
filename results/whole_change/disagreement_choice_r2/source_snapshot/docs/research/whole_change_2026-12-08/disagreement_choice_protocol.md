# Learning which candidate to choose at score disagreements

Specification fixed before fitting; execution status is recorded with the study outputs. The [shared-scale study](grouped_identity_result_note.md) improved cross-entropy without preserving original changes. Its Klangio held-out gains mainly came from cells with unchanged labels; that decomposition does not establish which cells dominated training gradients. This study tests whether learning the relative correctness of disagreeing candidates supports useful corrections.

## Material and fixed candidates

Reuse the [shared-scale manifest](../../../results/whole_change/grouped_identity/manifest.json), original scores, full-cell reference-duration targets and five source-group folds. The 418 real files comprise 162 Klangio channels from 81 performances and 256 IDMT recordings from 64 pieces. Paired channels and all versions of an IDMT piece stay together. The 704 dependent constructions never train; evaluate them using all-real fits. Retain all 26 zero-support files, mixed and short cells, and disputed `4013` labels. All material is already exposed.

For the original 24-class order, let $a=\arg\max E$ and $b=\arg\max P$, taking the first index on exact ties. If $a=b$, retain that label. Otherwise define

$$d_E=E_a-E_b,\qquad d_P=P_b-P_a,\qquad
s=b_0-w_Ed_E+w_Pd_P,$$

with $w_E,w_P\ge0$ and unrestricted $b_0$. Select $b$ when $s>0$ and $a$ otherwise. Keep original score scales. Each fit shares parameters across chords, recordings and datasets. The signs impose monotonic trust in each margin. Prediction receives only scores and fitted parameters, never references or group identities.

## Supervision and fitting

Fit four prescribed learners: intercept only, E margin, P margin and both margins; inactive weights are zero. Both margins is the sole primary candidate. A single-margin learner still compares candidates supplied by both sources and is not a single-source recognizer.

For a disagreement cell $j$, set $t_{ja}$ and $t_{jb}$ to its reference seconds covered by each candidate. With $q_j=\sigma(s_j)$, minimize

$$\sum_{g:D_g>0}\frac{\sum_{j\in g:a_j\ne b_j}
[-t_{ja}\log(1-q_j)-t_{jb}\log q_j]}{D_g}
+\frac12\left(\sum_{k\in\mathrm{active}}w_k\right)^2.$$

$D_g$ is the group's supported duration across **all** event cells, including agreements and other reference classes, excluding the prefix. Sum these group-normalized losses; do not average them. The intercept is unpenalized. Both-wrong cells contribute no candidate loss but remain in complete evaluation; this selector cannot recover their reference classes. Thus $q$ conditions on the reference belonging to the pair. The $q=0.5$ boundary gives equal cost to incorrect duration for either candidate; compare $s$, preferring E on ties. Mixed cells retain both target components.

Before each fit, require finite features and $A=\sum t_{ja}/D_g>0$, $B=\sum t_{jb}/D_g>0$ over training disagreements in groups with $D_g>0$. With the fixed penalty, these conditions ensure a finite minimizer, not necessarily unique parameters. When $A=B=0$, candidate supervision is absent; with only one zero, loss approaches an unattained infimum as the intercept diverges. Both cases fail without retrying. Set $w=0$ and $b_0=\log(B/A)$. Zero-$D_g$ groups contribute zero loss and gradient while retaining assignments and outputs.

Use stable binary log-loss and analytic gradients with L-BFGS-B: `ftol=1e-12`, `gtol=1e-8`, `maxiter=1000`. Require optimizer success, finite parameters/objective/gradient, feasible weights, and $\max(|\partial_{b_0}L|,\lVert w-\max(0,w-\nabla_wL)\rVert_\infty)\le10^{-6}$. Preserve failed fits without retrying, relaxing acceptance or substituting a learner.

There are 24 fits: four learners across five folds plus four all-real fits. Each out-of-fold model excludes its prediction's complete source group. Preparation can read exposed references to build targets; save all predictions and fit records before held-out evaluation. Do not select models from intermediate results.

## Controls, evaluation and limits

Keep always-E, always-P and the saved n13 full combined output. Add a fixed two-candidate readout using matching n13 fold or all-real coefficients without refitting. Compute original logits $z=\beta_EE+\beta_PP$, then maximize over $a,b$, taking $\min(a,b)$ on exact ties. Check recomputed full argmax against the saved output. Record both learners' E-preferred ties and the control's class-index ties. Algebraically, n13 already compares $\beta_Pd_P-\beta_Ed_E$ between these candidates. The new family changes supervision and candidate space and adds an intercept. There are eight complete outputs: four learners and four controls.

Generate complete outputs at original onsets, retain the initial `N` prefix and merge equal adjacent labels. Add no smoothing or threshold search. Judge Klangio and IDMT separately against the original neural output: reduce stable-region switches while preserving accuracy and every original labelled and timing-only change identity. Report gains, losses and reassignment individually; net match increases cannot cancel losses. Retain all controls and ablations without replacing the primary candidate.

Secondary losses distinguish unpenalized group risk, NLL/$D_g$, from conditional binary CE, NLL/$\sum(t_{ja}+t_{jb})$. Report them for four learners and the restricted control, whose $q=\sigma(z_b-z_a)$; other controls have null binary CE. Average each loss over its defined groups: $D_g=0$ makes both undefined; positive $D_g$ with no candidate support gives zero risk and undefined conditional CE. Retain complete-output/group metrics, candidate coverage, both-wrong cases and constructions. Freeze protocol, code, tests and source bindings before execution. Audit folds, targets, objectives, gradients, decisions and identity traces. Record cached preparation, fitting/prediction, evaluation and audit costs; acoustic and neural extraction are excluded. These development results need separately frozen confirmation. Failure constrains this family, not learning or temporal methods generally.
