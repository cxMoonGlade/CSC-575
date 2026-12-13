# Cell-identity R3: align internal stopping with the declared gradient gate

Prospective amendment, ready for source tests and preparation freeze; no R3 real fitting has begun. The [original study](cell_identity_protocol.md) and [R2 amendment](cell_identity_r2_protocol.md) retain their scientific definitions.

R2's ninth fit returned `ABNORMAL` although its NumPy gradient infinity norm was 5.890882e−8, below the declared 1e−6 limit. It was rejected because optimizer success is also required. Its eight accepted fits and partial outputs are retained, not retrospectively accepted as a completed study; no held-out metrics were evaluated.

R3 changes only L-BFGS-B `gtol` from 1e−8 to the existing acceptance level, 1e−6. This relaxes internal stopping precision by 100-fold; it is not unchanged solver precision or a newly selected accuracy tolerance. Keep `ftol=0`, zero initialization, `maxiter=1000`, the objective, regularization, whitening and fixed backend. Require optimizer success, finite values and the unchanged NumPy gradient gate ≤1e−6. A backend/CPU discrepancy near the threshold can still fail acceptance. Add no epsilon, callback, fallback or backend retry.

The [R2 failure audit](../../../results/whole_change/cell_identity_r2_failure_audit/run.json) passed (7.33 seconds). One [fixed full-size validation](../../../results/whole_change/cell_identity_r3_synthetic_fit/run.json) reused all five R2 generated-array hashes and passed (3.89 seconds; 13 iterations/14 evaluations, CPU gradient∞4.492997e−7), stopping at the projected-gradient criterion. This does not guarantee real fitting.

Create independent R3 source/protocol/test/input bindings and an output directory. Restart all 870 fits across six heads and 145 group omissions from zero; do not warm-start or combine partial outputs. Reuse observations and targets read-only. Save all candidate predictions before evaluation. Retain every earlier failed-attempt cost and measure new stages separately. A further failure requires separate numerical diagnosis, not per-fit tuning. No recognition or change-preservation conclusion follows from this amendment.
