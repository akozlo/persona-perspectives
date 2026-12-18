# Replication guide

Start with the [README](README.md). Run the commands below from the repository root unless a code block changes directories. Use a fresh checkout, leave the input directories unchanged, and keep Python assertions enabled. The offline entry point writes only to `build/`. For a new attempt, choose a fresh output directory for inference and fitting.

## 1. Reconstruct the paper from measured data

```bash
python reproduce.py all
```

This runs in the CPU environment in [requirements.txt](requirements.txt). It checks the release inputs, tests the core scientific routines, reconstructs the primary probe comparisons, rebuilds the data figures, refits word and SAE classifiers, and reruns the axis-exclusion permutations. The core figure scripts run under `build/core/` to keep intermediate files separate. This command performs no fresh language-model inference. A PDF mismatch can reflect a different font engine. The core comparison allows small raster differences while requiring matching text. See [core validation](core/VALIDATION.md) for the original environment tests.

**Expected results**

* Figure 2 uses 9,493 words and gives Pearson correlations of .020, .206, .747 and −.789 in panel order.
* Figure 5 uses all 1,056 directed off-target pairs and gives a liberal-minus-conservative change correlation of .6901. Figure A4 uses the original shared sample and gives .6878 for Llama 3.1 8B.
* Figure 7 gives 167, 175, 132 and 67 truth flips out of 358, and 212, 207, 117 and 44 morality flips out of 298. The printed values on and above each bar are the expected and reverse counts. Sum them for totals.
* In Table A3, the pooled mixed condition has the fewest total flips in 15 of 16 model–task combinations. The exception is Ministral 3 14B truth.
* Table A1 has 13 of 15 predicted directions correct on the left and 15 of 15 majority votes correct on the right. Figure A7 checks 80 correlations across five exclusion conditions.

## 2. Train across personas

This release covers the paper's primary four-condition comparisons for all eight models. The additional four-condition depth sweep was incomplete for Gemma. The earlier depth analysis in Figure A10 is a separate experiment.

[analysis/probes.py](analysis/probes.py) implements the four-condition design. Figures 6 and A8–A10 describe separate fixed-probe experiments. Their layer-selection rules do not determine the four-condition comparison.

| Method | Training items | Persona copies per item |
| --- | --- | --- |
| ordinary_neutral | Ordinary only | Neutral |
| mixed_neutral | Ordinary and controversial | Neutral |
| ordinary_pooled | Ordinary only | Neutral, liberal, conservative |
| mixed_pooled | Ordinary and controversial | Neutral, liberal, conservative |

Ordinary examples keep their dataset labels. On controversial training examples, each persona copy receives the **same model's neutral judgment**. Copies receive weight 1/3 when pooled, giving each question total weight one. Expected partisan labels enter reporting only. Mixed conditions fit two models with complementary held-out topics. Each item is classified by the model that never trained on its topic.

Linear and word probes use the ordinary train and validation rows. SAE feature screening uses only train rows, then validation loss selects regularization without refitting. Every family reuses its saved ordinary-neutral baseline. The remaining three conditions require five fits per model, task and family. The raw truth solver uses L-BFGS, with the historical centered recovery for Gemma convergence failures. The raw morality solver uses liblinear. Word fits constrain coefficients to be nonnegative. The SAE panel selects up to eight features from the 131,072-column dictionary. See [estimators](analysis/estimators.py).

```bash
python analysis/probes.py --refit word --model llama31_8b --task truth
python analysis/probes.py --refit sae
```

To run all models, omit `--model`. To run both tasks, omit `--task`. The check compares the two political predictions on every item, including items later excluded from reported denominators. It exits with a mismatch count if the fit differs. The first check always writes the **archived** results to `build/flips.csv`. Fresh fits are compared in memory and never overwrite those results.

### Optional raw activations

The eight optional primary activation archives total about 4.1 GiB and are distributed separately if available. No public download endpoint is assumed. Each archive contains six NumPy arrays per task, one for each cohort and persona. Each matrix has one row per item and one column per hidden coordinate. Check archive digests against [activation_checksums.txt](data/activation_checksums.txt) before extracting. For example, with all eight ZIP files in a directory named `archives`:

```bash
(cd archives && sha256sum -c ../data/activation_checksums.txt)
python -m zipfile -e archives/llama31_8b.zip states
python analysis/probes.py --refit score-raw --model llama31_8b --states states
python analysis/probes.py --refit raw --model llama31_8b --states states
```

The first probe command scores the six published affine rules per task. The second retrains the five nonbaseline fits. Raw fitting needs substantially more RAM and compute than scoring. Numerical differences can change predictions close to the decision boundary. The model-specific feature bank's sixth saved depth is used for raw and word probes, at the last prompt token. The SAE uses block 19, hidden index 20.

### Regenerate primary features

[collect_probes.py](analysis/collect_probes.py) is a portable collector for the November primary design. It requires the checkpoint revisions in [models.json](data/models.json) in the local Hugging Face cache. See the core environment notes below. Use a separate directory for new states. The raw collector reads the statement ending in the chat template's generation header. The answers mode sends the explicit judgment question with greedy decoding and up to 32 new tokens.

```bash
python analysis/collect_probes.py --model llama31_8b --mode raw --output fresh
python analysis/collect_probes.py --model llama31_8b --mode answers --output fresh
python analysis/project_features.py --model llama31_8b --states fresh
python analysis/probes.py --refit raw --model llama31_8b --states fresh
python analysis/probes.py --refit word --model llama31_8b --states fresh --projected
```

Use the inference environment for collection and the CPU environment for probe fitting. The portable collector uses singleton inference. The historical runs reused existing ordinary states and included batched Llama collections. Regenerated states can therefore differ. Answers mode saves new responses for comparison. The fitting commands deliberately keep the published neutral labels, ordinary-neutral coefficients and word bases fixed so the two sources of variation can be checked separately.

To re-encode Llama states with the pinned SAE, use the Llama inference environment for the first three commands. The first command downloads the dictionary.

```bash
python core/scientific/download_sae.py --output fresh/ae.pt
python analysis/collect_probes.py --model llama31_8b --mode sae --output fresh
python analysis/project_features.py --model llama31_8b --states fresh --sae fresh/ae.pt
python analysis/probes.py --refit sae --states fresh --projected
```

## 3. Appendix analyses

* **Big Five.** Run `python analysis/big5.py` to reconstruct the 33 axes from the focal anchor banks, check all 2,640 high-minus-low contrasts, and score saved votes. The predictions and P1-only selection are documented in [the data guide](data/README.md). For fresh banks use `python analysis/collect_big5.py --run fresh/personality` with the cached Llama checkpoint. Then run `python analysis/big5.py --run fresh/personality` to compute new contrasts and prepare the judge prompts. Only if you intend to call the external service, set OPENROUTER_API_KEY in the environment and run `python analysis/judge.py run --run fresh/personality`, followed by `python analysis/judge.py score --run fresh/personality`. This uses a paid API. Model availability and answers can change.
* **Axis exclusions.** Run `python analysis/exclusion.py --full` to reconstruct the focal correlations, permute rows and columns together 99,999 times per condition, and verify one-sided upper-tail counts with Holm correction across 80 tests. The LLM comparison holds the seven comparators fixed and permutes the focal matrix. The static comparison permutes the word2vec matrix.
* **Depth gaps.** Run `python analysis/figureA10.py` to aggregate probability differences from the stored paired items and compare the 448 side-specific means before plotting. The shading spans the two sides. It is not a confidence interval.

## 4. Upstream experiments

The [core scientific guide](core/scientific/README.md) covers model extraction, paired anchors, steering, fixed-probe fitting, behavioral generation and coding, static training and export. It uses separate Llama, newer-model, static and CPU environments because their dependencies differ. The core driver handles the base experiments. Run the additional analyses above separately.

The following command prints the plan without starting inference, downloads or API calls. Replace the example directories with paths outside the checkout.

```bash
cd core
python compute.py --work /path/to/new-study --corpus-dir /path/to/external_corpora \
  --llama-python /path/to/llama/bin/python \
  --newer-python /path/to/newer/bin/python \
  --static-python /path/to/static/bin/python
```

Add `--execute` only when the required environments, gated model permissions, credentials, storage and corpora are available. Fresh sampling and optimization may vary by runtime. The complete historic GPU and API experiments were not rerun during packaging.

The two prepared training corpora each contain 69,087,676 tokens. [Static inputs](core/docs/STATIC_INPUTS.md) lists file names, checksums and training commands. The prepared news, podcast and campaign-email texts are outside Git. Their redistribution requires separate consideration of the underlying source terms. The measured word2vec comparisons, exact anchor pairs and training code are included.
