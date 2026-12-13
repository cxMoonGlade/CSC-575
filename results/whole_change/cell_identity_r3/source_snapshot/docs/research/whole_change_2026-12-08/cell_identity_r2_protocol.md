# Cell-identity R2: numerical stopping-rule amendment

Prospective amendment, ready for source tests and preparation freeze; no R2 real fitting has begun. The [original protocol](cell_identity_protocol.md) and R1 sources remain unchanged. This amendment concerns numerical execution, not method performance.

The first R1 fit stopped on relative objective reduction at loss 138.896071 after 40 iterations and 44 evaluations. Its NumPy gradient infinity norm was 4.086367e−6, exceeding the fixed 1e−6 acceptance gate despite optimizer success. CPU/GPU gradients differed by at most 1.105e−15. No candidate predictions or held-out metrics were produced. The failed fit/predict stage took 10.40 seconds; its [failure record](../../../results/whole_change/cell_identity/fit_failure.json) and partial artifacts remain intact. The original 72 tests did not cover stopping behaviour of a complete full-size optimization.

An [independent audit](../../../results/whole_change/cell_identity_failure_audit/run.json) reproduced the failure (6.78 seconds). One [prebound full-size synthetic fit](../../../results/whole_change/cell_identity_r2_synthetic_fit/run.json) passed (3.98 seconds; gradient∞2.661514e−8, 16 iterations/17 evaluations), still stopping on equal objective values, not `gtol`.

R2 changes only L-BFGS-B `ftol` from 1e−12 to 0. The objective, whitening, penalty, zero initialization, `gtol=1e−8`, `maxiter=1000`, fixed backend and NumPy gradient gate of 1e−6 remain unchanged. Retain all six heads and 145 leave-one-group-out splits: restart all 870 fits from zero, without warm starts or combining R1/R2 outputs. The sole candidate, readout, prediction and evaluation rules are unchanged.

Create an independent R2 protocol/source/test/input freeze and output directory. Reuse validated observations and targets read-only; do not modify their bindings or recompute features. Save all predictions before held-out evaluation and measure R2 preparation, fitting, prediction, evaluation and audit separately from R1 costs.

Setting `ftol=0` does not guarantee convergence: identical objective values, line-search failure or iteration limits may still stop fitting. Preserve any failure and stop R2 for a separate numerical diagnosis, without per-fit parameter changes or retries. Neither this amendment nor R1's numerical failure establishes a positive or negative recognition result.
