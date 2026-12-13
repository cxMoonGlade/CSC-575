# Action-evidence R2: equivalent Newton fitting

Prospective numerical amendment, fixed before R2 fitting. The [scientific protocol](action_evidence_protocol.md) is unchanged.

[R1](../../../results/whole_change/action_evidence/fit_failure.json) stopped after 282 accepted fits at projection/fold 76, Klangio recording 1014. SciPy reported relative-function convergence after 14 iterations/27 evaluations, but the original CPU gradient infinity norm was 1.1046295207e−6, above 1e−6. Preparation and failed fitting took 2.14 and 4.33 seconds. No complete prediction marker or held-out loss exists. The [independent failure audit](../../../results/whole_change/action_evidence_failure_audit/run.json) confirmed rejection in 0.96 seconds.

Let h include the unchanged whitening and bias, and y the original group-normalized target weights. Eliminating the probability-invariant common logit component at its penalty minimum gives exactly

\[
\Theta=(-w/2,w/2),\quad L(w)=\sum_i[y_{i0}\operatorname{softplus}(h_iw)+y_{i1}\operatorname{softplus}(-h_iw)]+\tfrac14\|w\|^2.
\]

With s=hw and m_i=y_i0+y_i1, compute stable g=∇L and

\[
H=h^\top\operatorname{diag}(m_i\sigma(s_i)\sigma(-s_i))h+\tfrac12I,\qquad d=-H^{-1}g.
\]

Use every training row to set R, update w by αd, and write q=dᵀHd. The directional curvature bound gives, in exact arithmetic,

\[
R=\max_i|h_id|,\quad\alpha=\frac{\operatorname{log1p}(R)}R,\qquad\Delta L\le q\frac{R-(1+R)\operatorname{log1p}(R)}{R^2}.
\]

At R=0, α=1 and the bound is −q/2. This step does not compare nearly equal objective values. Check the initial state and every iterate against the original CPU full-matrix gradient infinity norm ≤1e−6 and finiteness. Report actual Newton solver_success/status, without a SciPy success flag; retain zero initialization and at most 1,000 updates, without search or fallback. Floating-point monotonicity and completion are not guaranteed.

Use separate `action_evidence_newton.py`, `action_evidence_r2.py` and R2 outputs. Restart all 444 fits; preserve [R1's freeze](../../../results/whole_change/action_evidence/freeze.json). Reuse observations/targets byte-exact with lineage; old model/score archives are hashed only. Features, targets, whitening rule, penalty, groups and evidence criteria remain unchanged.
