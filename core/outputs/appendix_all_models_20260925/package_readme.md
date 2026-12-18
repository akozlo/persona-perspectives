# Appendix figures

Run `python run.py figures --only appendix` from the release root. This regenerates every current
standalone PDF and the six-page compilation from the bundled saved results.

The compilation contains word geometry, steering spillovers, top-four axis
relationships and probes at one shared depth per model. The additional word-depth,
baseline behavior and persona behavior figures are separate standalone PDFs.
Explanatory captions and pairwise-test methods are adjacent text files. Probe
depths are selected on ordinary test accuracy and remain exploratory; 140-test
Holm correction is preserved. Steering uses the original 1,000-word shared sample,
which includes generated additions. Geometry uses 9,493 original common words.

This replay does not rerun model inference, probe fitting, steering generation,
behavioral generation or judge calls. Behavioral percentages are recomputed from
the audited outcome rows; categorical judgments and saved probe scores are inputs.
See the release reproduction documentation for upstream scientific coverage.
