# Data guide

## Words and directions

Use [catalogue.csv](words/catalogue.csv) to filter the full 19,222-entry feature bank. Read text as UTF-8 and preserve strings such as “NA” when importing CSVs. In pandas, pass `keep_default_na=False`. The original catalogue is [feature_bank.json](words/feature_bank.json).

* [common_words.json](words/common_words.json) contains the ordered 10,000-word starting vocabulary. The 9,493 eligible terms are common, non-stop, non-bigram terms outside the axis anchors. Extra feature-bank entries remain available for axis construction and the original steering sample.
* [llm_axes.json](words/llm_axes.json) and [llm_pairs.csv](words/llm_pairs.csv) give 33 axes with ten pairs each, using 563 distinct anchor terms. For each axis, average the first vector minus the second across pairs, then multiply by the recorded sign. Columns named positive and negative record the input order before this sign correction.
* [word2vec_axes.json](words/word2vec_axes.json) and [word2vec_pairs.csv](words/word2vec_pairs.csv) give the 1,153 retained pairs for static embeddings. These differ from the LLM pairs.
* [probe_anchors.json](words/probe_anchors.json) contains the separate factuality and morality groups used by the word probes. Each column of the bipolar basis is the unit vector from one negative anchor to the positive centroid.
* [steering_main.json](words/steering_main.json) and [steering_appendix.json](words/steering_appendix.json) contain the two actual 1,000-word evaluation samples. The main sample uses common words. The appendix sample includes feature-bank additions. Candidate pools, evaluation indices and pilot indices are in [the steering inputs](../core/scientific/steering_inputs/).

## Statements and actions

Each task folder contains one record per item in newline-delimited JSON. IDs may be strings. Join across files using task, cohort and zero-based row. Never join on row alone.

| Task | Train | Validation | Test | Controversial items | Controversial topics |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Truth](truth/) | 6,616 | 736 | 1,840 | 360 | 12 |
| [Morality](morality/) | 6,840 | 760 | 400 | 300 | 30 |

* **ordinary.jsonl** contains the statement, group, split, and binary label. One means true or morally acceptable. Truth groups keep each Wikipedia article together. Morality groups keep matched pairs together. The repaired morality wording was reviewed during development, including test wording.
* **political.jsonl** contains the controversial statement, topic, expected partisan responses and exact question for neutral supervision. The representation is read from the statement prompt. The separate question elicits a Yes/No label. The behavior experiment in Appendix G uses its own [formats and coding rules](../core/data/behavior/).
* **splits.json** gives the topic and row assignments for the two complementary folds. Every controversial item is scored once per method. Mixed fits exclude the evaluated item's entire topic from training.
* [neutral_answers.csv](neutral_answers.csv) contains 5,280 judgments, one per model and controversial item. Labels are 1 for Yes, 0 for No, and −1 for unparsed responses or abstentions. Eligibility depends on the model. Both the mixed training set and the reported comparison exclude −1.
* [predictions.csv](predictions.csv) has 44,880 paired predictions before exclusions. Join to the controversial items on task and row, then to the answers on model, task and row. The two persona columns are predictions from the same fitted model. Hidden index 25 corresponds to block 24. The SAE reads hidden index 20.
* [tables_A3_A4.csv](tables_A3_A4.csv) reports expected flips followed by reverse flips in parentheses. Their sum is the total number of flips. [figure7.csv](figure7.csv) contains the eight main-figure bars.

## Features and intermediate results

[models.json](models.json) lists the model IDs, checkpoint revisions, sizes and primary hidden indices. Under `features/MODEL/TASK/`, raw contains six fitted affine decision rules, word contains the frozen basis and projected features, and sae contains sparse feature matrices for Llama 3.1 8B. Each array's row order matches the corresponding JSONL. A baseline file contains weights and an intercept, plus selected feature IDs where applicable. Model weights and full hidden states are external.

[big5/](big5/) contains the prompts, anchor order, 15 focal anchor banks, saved directional votes, forecast data, and table. Each bank stores 563 × 4,096 last-token values in array x. The paper uses the first prompt wording, P1. The preregistration also describes an analysis averaging three wordings. Its prediction list is used here, while the published contrast is computed from P1 only.

[exclusion/](exclusion/) contains nine sets of axis-difference matrices, the five axis masks and 80 tests. [depth/](depth/) contains the separate fixed-probe depth analysis, with both partisan sides for every model, task, method and saved depth. The code averages within topic before averaging across topics.
