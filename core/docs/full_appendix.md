# Fresh appendix figures

After the full geometry, steering and probe workflows and the main-figure adapter,
run `python scientific/render_appendix.py --work /path/to/run`. Output goes to
`WORK/appendix_figures/final_figures/final_appendix`; `--destination` changes this.
This command consumes exclusively newly generated scientific measurements. It
does not copy historical correlations, scores, p-values or confidence intervals.

Required full-run outputs are geometry and four persona score arrays per model,
the original shared 1,000-word steering cohort for all eight models, all shared-depth
probe CSVs, fresh historical-protocol fixed-depth probe items/distributions, and
the main figure's fresh per-item probes including SAE. The analysis uses all 1,056 directed pairs for all eight models. The adapter writes
the pair count and word sample into `fresh_steering_design.json`.

All 140 pairwise tests are recomputed from fresh item scores: 64 current appendix,
64 historical-protocol appendix, and 12 main-figure comparisons. The historical
protocol is needed solely to preserve the full correction family; its scores are
fresh. Exact 4,096 topic swaps for truth, 99,999 seeded topic swaps and plus-one
p-values for morality, 99,999 topic bootstrap draws, primary means and secondary
medians, and separate Holm families follow the current analysis code. Independent
numeric verification runs before figure rendering. This resampling is CPU work
and can take several minutes. `--parts` allows completed stages to be resumed.

The adapter generates the four current compact figures, six-page compilation,
and Llama word-depth figure. The separate baseline/persona behavior workflow uses
`scripts/full_behavior.py` and its own generated-response and Gemma-coding inputs.
Captions continue to state the original scientific interpretation limits and
exploratory test-selected probe depth convention.
