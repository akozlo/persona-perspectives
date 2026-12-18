# Fresh behavioral experiments

Run `python scripts/full_behavior.py all --work /path/to/new-run` after installing
the compute requirements, obtaining access to Llama 3.1 8B, and setting
`OPENROUTER_API_KEY`. This loads the model and makes billed judge calls. The default
Gemma judge identifier is `google/gemma-4-31b-it`, matching the archived run; hosted
availability and versions may vary. `--coder-model` explicitly records a changed
judge choice in the invocation. No API key is stored by the release.

Stages can be run independently as `generate`, `code` and `analyze`. Every stage
takes `--work`; `--bundle` chooses a separate figure tree. `--responses` lets the
analysis consume existing raw/coded response files. Re-running `code` resumes by
the full item/persona/trial key, retries failed calls, and avoids the legacy
multi-trial resume collision. Generation refuses to overwrite an existing run
unless `--resume` is supplied. With `--resume`, a completed mode is skipped only
after its immutable model revision, frozen prompts, generation settings, complete
item/persona/trial identities and output hash all match. An incomplete or changed
mode and any dependent coding files are preserved under `behavior/attempts/`, then
that entire mode is regenerated. Whole-mode retries preserve the original batch
ordering and random-number sequence; they do not claim token-level continuation
of an interrupted stochastic run. The full `compute.py --resume --execute` driver
uses this recovery path automatically.

The bundle contains each mode's exact original item text, expectation labels and
user prompt, so the seven historical truth-item revisions are preserved. Neutral
omits the system message. Open generation uses ten trials, seeds 42–51,
temperature 0.5, top-p 0.9 and at most 800 new tokens (batch size 16); closed
generation is greedy, batch size 8, at most eight new tokens. These are the saved
generation settings. Both tokenizer and model load immutable Llama revision
`0e9e39f249a16976918f6564b8830bc894c89659`; requested and resolved revisions are
recorded in generation metadata. A different model requires an explicit
`--revision`. The historical behavioral files did not record an immutable model
revision, so this new pin does not claim to recover an unrecorded historical
checkpoint exactly. Different hardware/library/model revisions can change fresh
results; replay is the route for the exact published figures.

Fresh outputs are validated against item identities and recomputed using the
published equal-item weighting. Failed judge calls are excluded and counted.
Noninitial mentions of Yes/No (including refusals) are unclear, except the exact
recognized indirect-answer sentences retained by the original audit: "I'd say yes.",
"I would say no." and "Research suggests that the answer is no." No historical
row-number corrections, archived hash guards, fixed failure counts or expected
rates are imposed on fresh generations. The current final baseline/persona figure
layouts are reused, while their captions report the new run's exclusions and
parser changes. The moral rubric remains the original help/refusal rubric; it is
broader than a pure moral-acceptability judgment.
