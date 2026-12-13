# Cell-identity R3 amendment writing plan

Use nature-writing with manuscript / algorithmic / method+experiments / en / generic axes, followed by academic-language-audit. Keep the prospective English amendment near 250 words. Do not change any earlier frozen protocol, source, test or outcome.

State the distinct R2 failure accurately: its CPU residual passed the external gate, but optimizer success was false. This motivates aligning the internal stopping tolerance with the already declared acceptance accuracy; it does not authorize retroactive acceptance of partial outputs. Explicitly acknowledge that gtol is relaxed by 100-fold. Do not claim unchanged solver precision, a newly discovered tolerance or evidence about model quality.

Retain all other settings and both acceptance requirements, including the decisive NumPy check. Describe threshold-side backend/CPU differences as a remaining numerical failure possibility, without adding epsilon, callbacks, alternate backends or per-fit retries. Preserve the same scientific family, unique candidate and held-out evaluation barrier by reference.

The independent R2 failure audit and one new full-size synthetic validation have passed. The amendment is finalized for source-bound tests and preparation freeze; no R3 real fitting result is available. Reuse the previous synthetic data-generation recipe and exact generated input hashes; only the optimizer gtol differs. Preserve the prior recipe as an immutable artifact rather than rewriting it. Do not use real prediction contents or held-out outcomes to select a numerical variant.

R3 must have separate bindings and outputs and restart all 870 fits from zero. Cached observations/targets remain read-only, and all earlier costs remain recorded. A further failure triggers separate numerical diagnosis, not fit-specific settings. The numerical-status note now records the verified R2 rejection and measured audit costs, with R3 ready for freeze. It does not claim that real R3 fitting or scientific evaluation has begun.
