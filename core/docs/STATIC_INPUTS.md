# External inputs for the full word2vec rerun

The small archive includes exact anchor definitions, all model settings and portable
training/export code. Two large preprocessed training texts are external inputs:
`liberal_combined.txt` and `conservative_combined.txt`. Put them in a directory and
pass that directory with `--corpus-dir`. Their uncompressed SHA-256 hashes, token
counts and vocabulary sizes are in `scientific/inputs/static/corpora.json`.
Each contains 69,087,676 tokens (about 375 MB); neither is needed for figure replay.
No public download location for these exact prepared files is configured in this
archive. The separately prepared `anonymous_reproduction_corpora_20260926.zip`
contains these exact files under `external_corpora/`; host or share that archive
separately if distributing a complete raw-data rerun. Extract it and pass the
`external_corpora` directory with `--corpus-dir`.

These are the adopted cleaned Common Crawl, podcast and campaign-email mixtures,
not an arbitrary substitute corpus. The full training command refuses differing
hashes. Original source-data redistribution terms still apply.

Use a separate Python 3.9 environment with `requirements-static.txt`:

```bash
PYTHONHASHSEED=0 python scientific/static_compute.py train --corpus-dir /path/to/texts --work /path/to/recompute
python scientific/static_compute.py export --work /path/to/recompute
```

The export also requires all eight fresh `depth_geometry` files from `compute.py`.
This preserves the adopted depth figure's earlier anchor-only extraction for
the six non-Llama models; full-vocabulary-bank geometry remains the input for
the other figures. The two extraction cohorts have different batch composition
and are not silently interchanged.
Training uses CBOW, 300 dimensions, dynamic window 4, ten negative samples,
minimum count 5, subsampling 1e-4 and seeds 20260918–20260920. Each side builds
its own vocabulary and sampling tables. The selected checkpoint is epoch 5
of the ten-epoch .025-to-.0001 learning-rate schedule. It is not a separate
five-epoch fit. Input and output vectors are summed before constructing the
33 axes from 1,153 fixed pairs. Cosines are computed within each seed/side,
then liberal-minus-conservative matrices are averaged over seeds. Fresh
multithreaded fits need not numerically equal the historical run.

`--task 0` through `--task 5` allow the six fits to be distributed independently.
The default uses eight CPU workers per fit. Completed runs resume only when
input hashes and settings match. If a fit was interrupted, its partial files
are preserved under `static/attempts/` and that fit restarts from initialization;
completed fits are reused. The renderer writes fresh outputs into the
work directory and leaves published reference figures intact.
