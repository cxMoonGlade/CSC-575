# Conditional evidence for whole-action targets

Prospective protocol fixed before feature construction and fitting. Execution status is recorded with the outputs.

Test whether original E/P observations discriminate the [complete-action targets](whole_action_targets_result_note.md). Retain all 1,955 natural ABA opportunities, 418 exposed recordings and 145 source groups, including neutral actions and empty records/groups. The strong targets occupy eight Klangio and 38 IDMT groups; coverage does not establish predictability.

## Fixed observations

Fix geometry as (ln(duration seconds), ln(event count)) in left/middle/right order. Require positive native durations/counts; fail an invalid ABA without adding epsilon. Let S be the duration-weighted mean of original native-event E or P scores within that run. For the original flank A and middle B, define

\[
d_r^S=S_r(B)-S_r(A),\qquad c_r^S=\max_{k\notin\{A,B\}}S_r(k)-\max(S_r(A),S_r(B)).
\]

Order each source as (d,c) for left/middle/right; save all 18 features in geometry/E/P order. Means use event duration, never reference support. Verify P means against existing cached means with rtol=0, atol=1e−12. Original E run winners survive positive-weight averaging, so its outside-class quantity is a competition gap, not a third candidate. Fix four branches: geometry g, E+g, P+g and E+P+g. All use E-defined actions; P+g is not an independent projection system.

Bind sources, tests and inputs before execution. Complete reference-free feature observations before attaching n20 targets. Add no signal extraction, layer, window or reference-derived feature.

## Learning and prediction

Use softmax columns (failure,strong), with one-hot decisive targets and neutral targets (0,0). The probability estimates strong conditional on a decisive action. Produce scores for every action without a truth-based prediction filter, cutoff or edited path.

Keep 145 leave-one-source-group-out assignments. Only 111 groups contain test actions, yielding 444 fits; 34 empty folds have no model and retain empty/null outputs. Each model excludes its whole held-out group from transformations and supervision. Its declared training set contains the other 144 groups, including the other dataset; only represented groups contribute observations. No all-real fit is performed.

Whiten training inputs with equal weight per represented group and per action within that group, including neutral actions. Use the original covariance rule and tol=eps*d*max(1,lambda_max); fail if lambda_min<−tol, retain eigenvalues >tol, and map discarded directions to zero. Record rank/tolerance. Append a bias and fit

\[
L=-\sum_{g:m_g>0}\frac{1}{m_g}\sum_{i\in D_g}\log p_i(y_i)+\tfrac12\|\Theta\|_F^2,
\]

where D_g contains the group's m_g decisive actions. Groups are summed, cases equally weighted, without class balancing. All-neutral groups affect whitening only. Penalize both softmax columns and biases; this is the original functional penalty, not parameter-count matching or scalar-logit ridge. Duplication invariance is limited by retained training directions, rank cutoff and held-out null components.

Reuse the unchanged [R3 head](cell_identity_head_r3.py) with its NumPy backend: zero initialization, unbounded L-BFGS-B, ftol=0, gtol=1e−6, maxiter=1000. Require optimizer success, finite values and gradient infinity norm ≤1e−6. Preserve any failure and stop without changing settings. Save all four branches' scores before held-out loss evaluation.

## Fixed evidence criteria

E+P+g must lower decisive-group mean CE by >1e−9 against each of g, E+g and P+g, separately on both datasets. Retain undefined means as null. Additionally, compute each strong-supporting group's mean strong-case CE advantage, control minus joint. After omitting any one such group, the remaining equal-group mean must exceed 1e−9 for every control and dataset. This involves no refit or group selection; it only excludes gains sustained by one positive group.

Report all group/class losses, fractions of strong groups with positive advantage and neutral predictions separately. Neither criterion establishes statistical adequacy, safe concurrent actions or fresh-data generalization. No method is promoted. Measure cached preparation, fitting, prediction, evaluation, storage and audit costs separately from inherited extraction and scoring.
