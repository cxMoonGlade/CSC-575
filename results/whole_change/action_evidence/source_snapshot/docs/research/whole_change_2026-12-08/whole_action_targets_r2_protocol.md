# Whole-action inventory: metric-schema correction

Prospective execution amendment; the [scientific protocol](whole_action_targets_protocol.md) is unchanged. R1 [preparation](../../../results/whole_change/whole_action_targets/freeze.json) took 1.75 seconds; [completion failed](../../../results/whole_change/whole_action_targets/complete_failure.json) after 0.81 seconds, before any action output, because the stored baseline contains 19 additional metadata fields.

R2 requires every computed central-metric key in the stored baseline and compares every such value, allowing extra metadata. Exact identity/matching requirements and continuous-value rtol=0, atol=1e−9 remain unchanged. This fixes schema compatibility, not scientific criteria.

Use a separately frozen source and `whole_action_targets_r2` output directory. Bind the original inputs and R1 failure records; preserve R1 without combining outputs. The action population, reuse plan, targets and independent audit remain unchanged.
