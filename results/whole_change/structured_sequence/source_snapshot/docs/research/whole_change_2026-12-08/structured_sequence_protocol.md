# Conditional sequence evidence from reference-time probes

Prospective protocol; execution status is recorded with the study outputs.

The [local pair targets](reference_path_feasibility_result_note.md) cannot all specify one exact path. Use audited reference-coverage seconds on the original native cells instead, retaining all 418 exposed recordings, 145 source groups and zero/partial-support cells. For positive support, set q_ic=t_ic/Σ_c t_ic. Independently sampling one known reference time per disjoint cell produces product-q labels in chronological order; this is a sampling construction, not independence of true chords, and can skip short chords. Maximal adjacent positive-support cells form training blocks. Fully unknown cells reset blocks; unknown portions of partial cells are conditioned away, not marginalized. Adjacent positive cells may contain reference gaps.

Use original neural scores E and inherited full-support projection distance midranks rP. E is not a likelihood. Let D_g count positive-support cells across each group's recordings/blocks. In each fit, define mu by summing finite ranks on training-block internal edges with weight 1/D_g per edge, then dividing by their total weight. Set x_i=rP_i−mu; missing ranks give x_i=0. If no finite training edges exist, set mu=0.5 and record the degenerate fold; all training x are zero and the penalty gives gamma=0. Save mu and missingness; prediction uses the frozen training mean. Centering prevents a constant projection cue from sharing beta's penalty. For each block define

$$A_\theta(y)=\alpha\sum_i E_i(y_i)+\sum_{i>1}[\beta+\gamma x_i]\mathbf1[y_i\ne y_{i-1}],\qquad \alpha,\gamma\ge0,\quad\beta\in\mathbb R.$$

All 24² transitions remain legal. The joint model estimates three coefficients; the base fixes gamma=0 with identical E, chain and shared-coefficient penalty. Minimize the convex objective

$$\sum_{g:D_g>0}\frac{\sum_{b\in g}\left[\log Z_b(\theta)-\mathbb E_{\prod_iq_i}A_\theta(Y_b)\right]}{D_g}+\tfrac12\lVert\theta\rVert_2^2,$$

Compute partition functions and expectations exactly. Training sums group-normalized losses; zero-D_g groups contribute zero and have null evaluation loss.

Reuse the [n13 five-fold source-group assignments](grouped_identity_protocol.md): ten fits, using only other-fold reference targets for each model. Initialize (alpha,beta,gamma)=(1,0,0), fixing inactive gamma. Use L-BFGS-B, maxiter=1000, ftol=1e−12 and gtol=1e−8. Require optimizer success, finite quantities and projected-gradient infinity norm≤1e−6. Preserve failures without sweeps or restarts.

Save every coefficient and target-free full-record path before evaluating held-out loss. Prediction does not reset at reference-dependent block boundaries. Primary evaluation averages unregularized expected block NLL per positive cell equally across valid groups. Require joint−base<−1e−9 in both datasets and after every single valid-group omission, with at least two valid groups. Undefined groups remain null.

This conditional probe-sequence loss is not a continuous-time path likelihood or a duration/change guarantee. Evaluate complete output metrics only if the primary criterion passes. Then each dataset must reduce stable switches, preserve correct duration and lose no original matched labelled/timing identity before fresh confirmation. No new audio or fresh generalization is claimed. Report cached preparation/fitting/prediction/evaluation costs separately from inherited extraction; preserve every failed attempt.
