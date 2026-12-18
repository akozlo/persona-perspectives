# Appendix reproduction boundary

The default release command regenerates the seven current standalone appendix
PDFs and their six-page compilation. These are CPU replays of archived scientific
results, not new model runs. The exact current plot code is preserved except for
the explicit data-input and server-audit adaptations recorded in
`appendix_release_adaptations.json`. Original project files are untouched.

| Figure | Bundled starting input | Recomputed and checked |
| --- | --- | --- |
| Eight-model word geometry | All 303,776 coordinate pairs | 32 Pearson correlations, 9,493 points per panel |
| Eight-model axis bars | 480 ranked cosine values | Full plotted values and bounds; rankings are frozen inputs |
| Eight-model steering | 8,448 directed-pair differences and level correlations | Eight difference correlations; level correlations are frozen inputs |
| Shared-depth probes | All candidate counts, 107,520 selected ordinary logits, 31,680 selected controversial logits, frozen test results | Exact rational shared-depth selection, 96 accuracies, 192 bootstrap endpoints, 960 quantiles, 140-test Holm adjustment, 64 marker decisions and PDF star counts |
| Llama word geometry across depth | 531,608 coordinate scalars | 28 correlations, point retention and shared scale; main-figure row equality when its data are present |
| Baseline behavior | 7,260 adjudicated response outcome rows | All 24 equal-item-weight fractions and count fields |
| Persona behavior | 14,520 adjudicated response outcome rows | All 48 equal-item-weight fractions, counts and majority-item counts |
| Compilation | Four newly regenerated current PDFs | All six pages match their source-page rasters exactly |

Upstream generation is a separate scope: original hidden-state extraction and axis
construction, full saved-depth probe fitting/scoring, steering interventions,
behavioral response generation, and legacy Gemma response coding are not performed
by these replay scripts. The paired tests' original raw p-values and confidence
intervals are fixed inputs; this replay checks the Holm correction, depth identity,
plotted medians and asterisk decisions. It does not rerun the null resampling.

The audited behavioral outcome files retain every response's item, persona, trial,
task, format, item side, category and inclusion flag. They omit generated text and
judge traces. Thus the release verifies aggregation of the existing adjudications;
it does not independently re-adjudicate semantics. Original parser corrections,
format differences, seven historical truth-item revisions and the legacy moral
help/refusal rubric remain explained in the captions and sensitivity tables.

The original 1,000-word, generated-addition-inclusive steering sample remains the
cross-model appendix's input. All geometry panels use the adopted 9,493 eligible
original common words. Deprecated probe-specific-depth and statement-end figures
are not included in the current compilation. The historical persona tables PDF is
absent from the current final directory and is not presented as a current figure.
