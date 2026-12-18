# Core experiments and figure reconstruction

This archive provides two workflows: an inexpensive CPU rebuild of the adopted
figures from bundled scientific results, and a separate full scientific
recomputation using model weights and external training data.

## Rebuild the figures

Use Python 3.9. A fresh virtual environment is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py verify
python run.py figures
```

On Windows, activate with `.venv\Scripts\activate` instead. Run the commands
from the extracted archive directory. `run.py` also locates its files correctly
when launched from another directory. The figure workflow uses no model weights,
GPU, network access, API credentials or batch scheduler.

Outputs appear in `final_figures/` and `final_figures/final_appendix/`; PNG
previews are in `working_figures/supplementary_files/`. The command checks
every immutable input, rebuilds the data-generated PDFs and compares every
page with its supplied reference. `validation/figure_build.json` records the
result. `python run.py inventory` lists the figure groups, and
`python run.py figures --only main_word_geometry` rebuilds one group.

The conceptual schematic is an authored asset: the editable SVG and adopted
PDF are supplied, and the build copies the PDF. Its artwork is not inferred
from experimental data. `reference_figures/` contains the exact adopted
presentation, with document metadata cleaned for this release.

The default comparison requires identical PDF text, embedded fonts and sizes,
with small bounded visual differences for platform-specific font engines
(maximum text displacement 1.25 pt, mean pixel error 2.0 on a 0–255 scale).
`--strict-raster` additionally requires identical pixels and the original
FreeType build. `--no-compare` skips the visual comparison;
source-integrity verification still runs. A successful figure rebuild alone
does not validate a new inference or training run.

## Recompute the experiments

```bash
python compute.py --help
```

The scientific workflow separates model extraction, axis construction,
steering, probe fitting and evaluation, behavioral generation and coding,
static-embedding training, and figure export. Fresh results belong in a new
work directory; they do not replace the bundled published results.
See `scientific/README.md` and `docs/STATIC_INPUTS.md` for commands, exact inputs,
model access, environment requirements and execution/validation limits.

The eight model checkpoints include large and gated models. Obtain access
from their providers and keep credentials in environment variables or the
provider's normal login mechanism. GPU memory and model dependencies vary by
checkpoint. The word2vec branch additionally requires two exact prepared text
corpora, each about 375 MB, whose hashes are supplied. The archive has no public
download location for those corpora; they must be provided separately. See the repository README for the separate corpus archive.
Behavioral coding uses the specified external model service. Fresh sampling,
hardware and multithreaded training can change numerical results.

## Scientific scope

The main geometry uses 9,493 eligible common words. Main and appendix
steering both use all 1,056 directed off-target pairs. The targets are 1,000
common words for the main figure and the original 1,000-word sample for the
appendix. Shared-depth selection applies to the Appendix F cross-model plots.
See the repository README for the additional analyses.

`reproduction_boundaries.json` states exactly which included scientific
intermediates each fast build begins with. This prevents a cached-result replay
from being mistaken for fresh scientific computation.

## Package integrity and attribution

`release_manifest.json` binds source code, inputs, fonts and reference figures.
Third-party attribution and licensing are retained, including the Jost* font
OFL license under `iclr/paper/persona_paper/assets/fonts/`. Model weights and
external datasets retain their own licenses. No new blanket redistribution
license is asserted for those materials.
