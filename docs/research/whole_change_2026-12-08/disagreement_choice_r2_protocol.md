# A separate numerical procedure for the fixed choice model

Specification fixed before R2 fitting; execution status is recorded with its outputs. The [original protocol](disagreement_choice_protocol.md) retains every scientific definition: candidates, margins, loss, penalty, groups, initializations, ties, eight outputs and complete-output criteria.

R1 stopped at fold 2, P-margin. L-BFGS-B reported success through relative objective decrease, but its projected KKT residual, $1.061170440\times10^{-6}$, exceeded the fixed $10^{-6}$ acceptance limit. The [independent audit](../../../results/whole_change/disagreement_choice_failure_audit/run.json) confirmed rejection. Preparation, interrupted fitting/prediction and audit took 1.58, 2.00 and 1.40 seconds. Eleven fit reports, ten accepted fits and 848 partial prediction pairs remain preserved; there is no prediction-completion marker or evaluation. Missing intermediate cost details remain unknown. No held-out performance metrics were computed or inspected. This numerical failure does not establish the selector's effectiveness or ineffectiveness.

R1 remains terminated without retry. R2 uses a new freeze and `results/whole_change/disagreement_choice_r2`. Run all 24 fits from their original initializations without warm starts; generate all outputs within R2. Parameter minimizers need not be unique, so changing the solver can change held-out predictions. Preserve the statistical family and objective, without joining or promising agreement with R1 partial paths.

For training disagreement row $i$ in group $g$, write $e_i=t_{iE}/D_g$, $p_i=t_{iP}/D_g$, $U_i=e_i+p_i$, $A=\sum e_i$, $B=\sum p_i$, and signed features $x_i=(-d_{iE},d_{iP})$. Set $e_i=p_i=0$ for $D_g=0$. Retain the original finite-feature and positive-$A,B$ checks. Initialize $w=0$, $b_0=\log B-\log A$.

First evaluate the complete original objective and gradient. If the original projected residual $\rho\le10^{-8}$, report solver success with zero cycles. Otherwise run at most 1,000 fixed cycles, updating $b_0$ first, then active E and P weights in order, holding other coordinates fixed.

For $u_i=\sum_k w_kx_{ik}$, bracket the intercept derivative root by

$$[\log B-\log A-\max_{U_i>0}u_i-1,\quad
\log B-\log A-\min_{U_i>0}u_i+1].$$

For weight $w_k$, set it to zero if its objective derivative there is nonnegative; otherwise solve on $[0,\sum_iU_i|x_{ik}|+1]$. Use Brent roots with `xtol=1e-12`, `rtol=8*float64_epsilon`, `maxiter=256`.

After every complete cycle, recompute the full objective, gradient and residual; require $\rho\le10^{-8}$ for solver success. Keep the original success/finite/feasible/$10^{-6}$ acceptance gate unchanged. Strict coordinate convexity and valid exact-arithmetic brackets do not guarantee convergence within finite precision or 1,000 cycles. Preserve any failure without fallback.

Record initial and per-cycle objective/residual, root calls, iterations and evaluations, plus cached preparation, fitting/prediction, evaluation and audit costs. Reuse acoustic and neural evidence. Freeze and audit this separately specified fitting procedure before interpreting any outcomes.
