# Cell-identity study: numerical status before R3 execution

Historical status on 8 December 2026, before R3 execution. The later [completed result](cell_identity_result_note.md) supersedes this execution status.

At this point, the fixed cell-identity study remained unevaluated. [Observation and target checks](../../../results/whole_change/cell_identity_observation_audit/run.json) passed for all 418 recordings and 38,567 events, including exact reproduction of the original locator outputs. The six fixed readout heads and 145 source-group omissions require 870 accepted fits before held-out evaluation. Neither fitting attempt completed that requirement.

[R1](../../../results/whole_change/cell_identity/fit_failure.json) rejected its first fit because the NumPy gradient infinity norm, 4.086367e−6, exceeded the fixed 1e−6 gate despite optimizer success. A separately specified [R2 amendment](cell_identity_r2_protocol.md) changed only `ftol` from 1e−12 to 0 and restarted all fits. Its single prebound full-size synthetic check passed; this did not guarantee completion on the real inputs.

[R2](../../../results/whole_change/cell_identity_r2/fit_failure.json) stopped at its ninth fit: point F+chroma, holding out IDMT classical 2. After 49 iterations and 98 evaluations, the NumPy gradient norm was 5.890882e−8, below the acceptance limit, but the optimizer returned status 2, `ABNORMAL`, with success false. Both requirements were fixed in advance, so the low residual did not override the unsuccessful termination.

Eight fits were accepted and 32 partial per-record candidate predictions were retained. Their contents were not inspected for this note; no held-out metrics were computed. These partial outputs cannot establish the combined-cell candidate's recognition accuracy, false-switch reduction or preservation of original changes.

R1 fit/predict took 10.40 seconds. R2 preparation, failed fit/predict and [verification](../../../results/whole_change/cell_identity_r2_failure_audit/run.json) took 2.07, 17.54 and 7.33 seconds. The audit reproduced the gradient and rejection, without identifying the cause of `ABNORMAL`. Prior extraction and other audit costs remain separate. R3 is ready for freeze after one fixed synthetic validation; no real R3 fit has begun. This is execution status, not evidence for or against identity complementarity.
