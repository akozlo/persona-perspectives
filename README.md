# Persona Perspectives: Adopting Viewpoints Reorganizes Representations in LLMs

**Austin C. Kozlowski, Avital Mintz, and Madison Lee** · University of Chicago · Accepted at ICLR 2027

[Read the paper](paper/persona-perspectives.pdf) · [Browse the datasets](data/README.md) · [Replication guide](REPLICATION.md) · [Figure PDFs](paper/figures/)

![Schematic showing how word positions and the angle between the liberal–conservative and good–bad axes change across three conditions with no persona, a liberal persona, and a conservative persona.](paper/schematic.png)

We examine how adopting a persona changes the geometric relations between representations in the model's latent space. We find that across eight language models, adopting a political persona shifts how words and concepts relate to one another in ways that mirror patterns in liberal and conservative texts. We also show that the same probe can classify a controversial claim as true under one persona and false under another, or an action as morally acceptable under one persona and unacceptable under another.

## Start here

The offline workflow uses the measured results and feature matrices in this repository. It needs no model downloads, GPU, API key or external text corpus. Use Python 3.9 on Linux, the environment used for the CPU checks. Run from the repository root.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py figures
```

Open `build/figures/` for the rebuilt plots and `build/flips.csv` for the 136 model, task, probe, and training-condition comparisons. The authored schematic is copied from vector artwork. All 18 data figures are rendered from supplied measurements. The script compares their text and pixels with the figures in the paper.

| Command | What it does |
| --- | --- |
| `python reproduce.py check` | Checks input hashes, word lists, splits and neutral answers. Reconstructs flip counts, Big Five contrasts and axis-exclusion correlations. |
| `python reproduce.py figures` | Builds all 19 figure pages and the data behind Table A1. |
| `python reproduce.py refit` | Refits the across-persona word and SAE probes using the bundled features, preserving the original neutral baselines. Compares held-out classifications item by item. |
| `python reproduce.py qap` | Repeats the 99,999 permutations per exclusion condition and checks the 80 adjusted tests. |
| `python reproduce.py all` | Runs all four commands above. |

For raw linear probe fitting, optional activation archives, model inference, behavioral coding and word2vec training, see [Replication](REPLICATION.md). Fresh inference is separate from the offline workflow. Some upstream data and checkpoints require separate access.

## Find a result

| Paper | Code and data |
| --- | --- |
| Fig. 1 | [Authored schematic](core/reference_figures/paper_main_geometry_schematic_edit.svg) |
| Figs. 2–4, A1–A3, A6 | [Core figure tasks](core/figure_tasks.json), [axes and words](data/words/), [geometry computation](core/scientific/common_geometry.py) |
| Figs. 5, A4 | [Steering](core/scientific/steering_analysis.py), [main figure](core/outputs/alignment_spillovers_common_words_20260925/render.py), [appendix data](core/outputs/appendix_all_models_20260925/) |
| Figs. 6, A8–A9 | [Fixed probes](core/iclr/paper/persona_paper/probe_methods.py), [shared depths](core/outputs/probe_shared_depth_per_model_20260925/) |
| Fig. 7, Tables A3–A4 | [Across-persona fits](analysis/probes.py), [figure](analysis/figure7.py), [item predictions](data/predictions.csv), [tables](data/tables_A3_A4.csv) |
| Fig. A5, Table A1 | [Big Five analysis](analysis/big5.py), [anchor representations](data/big5/banks/), [table](data/big5/table_A1.csv) |
| Table A2 | [Corpus composition in the paper](paper/persona-perspectives.pdf#page=23), [corpus checksums](core/scientific/inputs/static/corpora.json), [training](core/scientific/static_compute.py) |
| Fig. A7 | [Axis exclusions and permutation tests](analysis/exclusion.py), [results](data/exclusion/results.csv) |
| Fig. A10 | [Topic-balanced gaps](analysis/figureA10.py), [paired item probabilities](data/depth/paired_items.csv) |
| Figs. A11–A12 | [Behavioral stimuli](core/data/behavior/), [baseline](core/outputs/baseline_behavior_llama31_8b_20260926/), [personas](core/outputs/persona_behavior_llama31_8b_20260926/) |

## Citation and licenses

Please cite [Kozlowski, Mintz, and Lee, *Persona Perspectives* (ICLR 2027)](https://arxiv.org/abs/2611.06848) when using these materials.

- The authors’ code and accompanying software documentation are available under the [MIT License](LICENSE).
- The paper, figures, original datasets, and research outputs are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the extent the authors hold the rights. Please credit the authors, link to the license, and indicate any changes.
- Third-party materials retain their own terms. These licenses do not cover external corpora, third-party model checkpoints, or other rights held by third parties. Jost fonts are distributed under the [SIL Open Font License](core/iclr/paper/persona_paper/assets/fonts/OFL.txt).
