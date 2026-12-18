# Scientific computation

The root figure command rebuilds the adopted PDFs from compact, audited measured
data. `compute.py` performs new model inference and fitting from the distributed
frozen text, word catalogue, anchors, labels, splits, and experiment designs.
These are separate execution modes. A fresh computation never substitutes saved
figure measurements when a stage is missing or fails.

## Complete execution

First create the CPU environment described in the root README. Model inference
uses two separate environments because the recorded Llama workflows used
Transformers 4.57.6 and the newer model workflows used Transformers 5.5.4. Install
an appropriate PyTorch/CUDA build on the machine doing inference. The environment
files are `requirements-gpu-llama.txt` and `requirements-gpu-newer.txt`.
The recorded CPU/Llama Python version was 3.9.21; the newer-model inference
environment used Python 3.11.9 and NumPy 2.2.6. Do not install the root CPU
requirements into that separate newer-model environment. Full compute requires
Linux/POSIX because the collectors use kernel-managed file locks; this restriction
does not apply to the fast CPU figure build.
Static CBOW training uses the separate environment documented alongside
`static_compute.py`; its NumPy/Gensim requirements differ from the figure build.
All paths and interpreters are command arguments. No Slurm account is required.

```bash
# Inspect every command without downloading weights or starting inference.
python compute.py --work /scratch/new-study --corpus-dir /data/study-corpora \
  --llama-python /envs/llama/bin/python \
  --newer-python /envs/newer/bin/python \
  --static-python /envs/static/bin/python

# Run the same plan. --cpu-python defaults to the invoking interpreter.
python compute.py --work /scratch/new-study --corpus-dir /data/study-corpora \
  --llama-python /envs/llama/bin/python \
  --newer-python /envs/newer/bin/python \
  --static-python /envs/static/bin/python --execute
```

Use `--resume --execute` with exactly the same arguments after an interruption.
The driver records successful stages and refuses a changed plan. Individual
collectors also validate their frozen designs, source identities, and completed
chunks. Expensive stages may be distributed manually using the shard commands
below; never assign two writers to one shard. Running all eight models is
substantial computation and storage, including the 70B checkpoint and all-layer
statement states. The full computation was not rerun when building this release;
the release tests exercise CPU contracts and figure replay. New GPU runs execute
technical tokenization and activation checks before production.
Probe and steering initialization is committed atomically; interrupted setup
leaves an inspectable temporary directory and can be attempted again. An
unchanged completed initialization is verified and reused. Partial behavioral
generation is archived and its whole mode rerun to preserve the original random
and batching sequence; completed, hash-bound modes are reused. Changed scientific
inputs or incompatible checkpoints are refused, rather than silently resumed.
Before any model download or inference, the driver checks both external corpus
hashes, the API credential's presence, the Python executables, and required imports.

The default full plan allocates one visible GPU for each smaller model and two
for Llama 70B, with a 75 GiB per-device memory limit. Use individual commands with
`--gpus` and `--memory-gib` at `probes-init` to adapt the extraction layout. Set
`CUDA_VISIBLE_DEVICES` to the intended devices. Model weights are downloaded at
immutable commits in `model_registry.json`; model hosts may require the user's
own authentication and acceptance of the model terms. Credentials are never
included in the release.

Completed fresh figures are consolidated in `WORK/final_figures/` and its
`final_appendix/` subdirectory. `fresh_figure_completion.json` binds each PDF to
its freshly computed source. The conceptual schematic is the sole copied
reference PDF because it is authored artwork, not an experimental measurement.

The external static corpora are intentionally excluded from the compact ZIP.
Their exact file names and hashes, provenance, and acquisition requirements are
documented in the static-input inventory. `--corpus-dir` points to those files.
The full workflow also downloads the pinned SAE. Behavioral coding uses the
recorded Gemma model through OpenRouter and requires the user's own
`OPENROUTER_API_KEY`; provider calls incur charges. The key is checked before
the full execution begins and is never stored in a manifest.
The behavioral workflow documentation describes its generation, coding, and
historical parser rules. These inputs must be available before the corresponding
stages can complete; there is no fallback to historical numeric results.

The main SAE is `andyrdt/saes-llama-3.1-8b-instruct`, revision
`68226a9ff81811b89d93ad5c54064aae7927cc19`, file
`resid_post_layer_19/trainer_2/ae.pt`. Its SHA-256 is
`de3f94ce3c11c7fbae1b5920a7d2c9c60d215cd09a58d0ab577e4ebf300273d9`.
`python scientific/download_sae.py --output PATH` downloads and verifies this
checkpoint; the full driver does so automatically. The upstream model and SAE
distribution terms continue to apply.

## Scientific stages and exact inputs

| Stage | Fresh computation | Output |
|---|---|---|
| Feature banks | Five recorded word carriers, four persona conditions, pinned checkpoint, seven fixed depths | `banks/MODEL/*.h5` and hash-bound metadata |
| Geometry | Original 33 axes and raw-pair averaging; original 10,000 common words with the prior exclusions, exactly 9,493 plotted words | `geometry/MODEL.npz` and per-persona score arrays |
| Depth comparison axes | The separate original anchor-only extraction for the six newer models; Llama uses its full-bank axes | `depth_banks/MODEL` and `depth_geometry/MODEL.npz` |
| Main steering | Frozen 1,000-common-word sample, two personas, three depths, all 33 interventions, complete-string pole log odds | `steering/common/llama31_8b/effects.npz` |
| Appendix steering | Frozen shared 1,000-word original-bank sample, including generated additions; eight models, two personas, three depths | `steering/original/MODEL/effects.npz` |
| Raw and word probes | Exact 23,652 prompt/persona records, neutral grouped train/validation fits, all recorded controls and both token positions | `probes/MODEL/fits`, `scores`, summaries |
| Shared model depth | Per-depth neutral fits and ordinary-test scores; one depth per model maximizing the equal mean of the 12 task/method/persona accuracies | `probe_shared_depth_per_model_20260925` |
| SAE probe | Pinned andyrdt block-19 SAE; neutral supervised eight-feature panel and validation-selected regularization | `sae/` and main probe item CSVs |
| Significance | Fresh main, shared-depth, and historical-display item scores; paired topic tests and the original 140-test Holm family | Appendix fresh computation outputs |
| Static comparison | New liberal/conservative CBOW models from exact preprocessed corpora, then alignment to fresh LLM axis matrices | Main depth-figure inputs |
| Behavioral appendix | New generated answers and coding followed by the recorded three-category aggregation | Fresh behavioral tables and figures |

Generated synonym/antonym additions remain available as **axis anchors** and
as specified word-probe features. They are excluded from the 9,493 geometry
projection objects and main common-word steering sample. The appendix steering
sample deliberately retains its original population. Changing these different
populations into a single common-word restriction would change the adopted study.

The combined depth comparison also preserves a historical source distinction:
the six newer models used anchor-only extraction, whereas the geometry appendix
uses their full-vocabulary banks. Both use the same 33 axes, carriers, precision,
and batch size; changed batch composition caused measurable differences in saved
axes. The full driver reproduces the two required branches separately. It never
silently substitutes the full-bank geometry for that adopted depth comparison.

Shared-depth selection is exploratory and selected on ordinary **test** accuracy;
controversial scores never choose the depth. Accuracy contributions from truth
and morality have equal weight despite different test sizes. No fixed-layer SAE
is inserted into an across-model depth sweep. The frozen paired/topic designs,
semantic qualifications, and behavioral format differences accompany the figure
captions and methods. New numerical results are rendered using the adopted
layouts without assertions that they must equal the distributed cached values.

## Individual commands

All commands below use `scientific/run.py`; substitute the relevant GPU or CPU
interpreter. `--models` defaults to all eight checkpoints except the common-word
steering design, which only permits Llama 8B.

```bash
python scientific/run.py download --work /scratch/new-study --models llama31_8b
python scientific/run.py banks --work /scratch/new-study --models llama31_8b
python scientific/run.py geometry --work /scratch/new-study --models llama31_8b

python scientific/run.py probes-init --work /scratch/new-study --models llama31_8b
python scientific/run.py probes-collect --work /scratch/new-study --models llama31_8b --phase tokenizer
python scientific/run.py probes-collect --work /scratch/new-study --models llama31_8b --phase smoke
# Omit --shard to run all eight shards sequentially, or use one writer per shard.
python scientific/run.py probes-collect --work /scratch/new-study --models llama31_8b --phase collect --shard 0
python scientific/run.py probes-collect --work /scratch/new-study --models llama31_8b --phase aggregate
python scientific/run.py probes-fit --work /scratch/new-study --models llama31_8b --phase basis
python scientific/run.py probes-fit --work /scratch/new-study --models llama31_8b --phase fit
python scientific/run.py probes-fit --work /scratch/new-study --models llama31_8b --phase score
python scientific/run.py probes-fit --work /scratch/new-study --models llama31_8b --phase report
python scientific/run.py probes-sweep --work /scratch/new-study --models llama31_8b

# Shared selection and the complete historical comparison family require all eight models.
python scientific/run.py probes-select --work /scratch/new-study
python scientific/run.py probes-historical --work /scratch/new-study
python scientific/run.py sae --work /scratch/new-study --sae-checkpoint /data/andyrdt.pt
python scientific/run.py probes-export --work /scratch/new-study

python scientific/run.py steering-init --work /scratch/new-study --cohort common --models llama31_8b
python scientific/run.py steering-collect --work /scratch/new-study --cohort common --models llama31_8b --phase smoke
# Three layer indices and eight shards per layer. Omit selectors to run all.
python scientific/run.py steering-collect --work /scratch/new-study --cohort common --models llama31_8b --phase collect --layer-index 2 --shard 0
python scientific/run.py steering-analyze --work /scratch/new-study --cohort common --models llama31_8b
```

`scientific/run.py plan --work PATH` prints a machine-readable stage inventory.
The top-level `compute.py --json` prints the full executable command plan,
including behavioral/static stages and rendering. Raw data contracts and
scientific input hashes are retained in the source tree; runtime manifests are
created inside the chosen work directory and never overwrite the package.

## Reproducibility limits

The legacy Llama word banks did not record an immutable model revision or compute
dtype. The new extractor uses the documented pinned Llama configuration; it does
not claim a bit-identical reconstruction of unrecorded historical software.
Other checkpoint templates and environments are explicitly recorded. CPU/GPU
kernels, library versions, stochastic generation, and model runtime details can
change fresh numeric outputs. The fast mode is the exact route to the adopted
measured figures; full mode is a from-inputs reproduction of the specified
scientific procedures with newly computed measurements. Neither mode silently
turns partial collections into zeros or replaces missing measurements with the
other mode's values.
