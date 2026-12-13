# Language audit: controlled-study protocol

Applied `nature-writing` and `academic-language-audit` to `controlled_protocol.md` and the generator's descriptions. Experimental-design checks cover paired factors, source dependence and the meaning of the repetition contrast; creative-thinking checks preserve the change from individual edges to complete predicted excursions.

## Review and revisions

| Location | Risk | Category | Evidence or design constraint | Wording used | Severity | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Material | Treating annotation agreement as perfect acoustic truth | Evidence scope | Filenames and XML agree; samples were not independently checked here | “Annotation-defined all-note interval” | High | Resolved |
| Factors | Calling the intervention a pure quality-note change | Causal scope | A and B are different recorded waveforms | States amplitude, timbre and performance differences | High | Resolved |
| Repetition | Implying an internal repeat exists in the short middle | Design consistency | A 0.5-s block has one attack | Defines repetition across all three blocks | Medium | Resolved |
| Counts | Treating 704 clips as independent observations | Sample dependence | 88 directions share 44 source pairs | Gives pair grouping and excludes clip-level significance claims | High | Resolved |
| Padding and scoring | Hiding initialization errors through a new scoring mask | Evaluation scope | Fixed padding avoids a frame-zero onset; chord span remains fully scored | States that initial predicted N and fades count | High | Resolved |
| Diagnostic conclusion | Presenting a counterexample search as a new method result | Research claim | Only three existing methods are compared | Whole-run evidence remains a diagnostic | High | Resolved |
| Uninformative cases | Encouraging stimulus adjustment after outputs | Research procedure | No targeted errors may occur | Retains absent errors and detector misses without retuning | High | Resolved |
| Trailing padding | Calling a padding-overlapping run pure sustained-chord evidence | Attribution | The inherited final run extends to the file end | Retains observables and adds evaluation-only overlap strata | High | Resolved |
| No onset output | Dropping a difficult constructed sample | Evaluation completeness | A detector may return zero events | Keeps all-N predictions and zero episode rows | High | Resolved |
| Runtime | Calling decoder-only cost an end-to-end comparison | Cost accounting | Neural and projection extraction are shared | Names shared costs and decoder execution order explicitly | Medium | Resolved |

## Preserved meaning

All factors, fixed values, score support, source hashes and the distinction between intended construction labels and measured predictions remain explicit. The note describes the final design rather than recounting abandoned choices.

## Remaining limits

No audio has been rendered or scored. Actual byte distinctness, onset detection and the usefulness of these artificial sequences for the proposed diagnostic remain unmeasured.
