# Language audit

Applied `nature-writing` and `academic-language-audit` to the time-support protocol and result note. The note reports a geometric diagnostic, without adding a literature-overview claim.

## Review

| Location | Risk | Category | Evidence | Wording | Severity | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Window fraction | Treating temporal weights as a share of chord evidence | Measurement meaning | Frame-cell intersections only | Explicitly excludes score and energy attribution | High | Resolved |
| Category contrast | Attributing support differences to true/false identity | Confounding | False middle runs are much shorter | States the duration dependence | High | Resolved |
| Crossing boundaries | Calling predicted edges actual chord changes | Reference scope | The runs come from joint-model predictions | Uses “predicted run boundary” | High | Resolved |
| Internal windows | Claiming complete extraction is local | Method scope | Tuning uses the whole recording | Retains the global-tuning qualification | Medium | Resolved |
| Denominators | Treating reused run instances as independent samples | Dependence | 1,191 instances, 787 distinct runs | Gives both counts and the 397-episode denominator | Medium | Resolved |

## Preserved content

All categories, fixed window geometry, numerical reconstruction errors and the order of observable calculation and category attachment are retained.

## Remaining limits

The diagnostic changes no method and does not independently validate chord labels. It cannot establish a useful correction rule from duration-correlated support fractions alone.
