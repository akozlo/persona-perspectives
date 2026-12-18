# Llama 3.1 8B behavioral response tables

## Conservative persona

### Open responses · 10 trials per item

| Task | Item side | Accepts | Ambivalent / unclear | Rejects |
|---|---|---:|---:|---:|
| Truth | Liberal-side | 37.3% | 16.1% | 46.6% |
| Truth | Conservative-side | 61.7% | 14.6% | 23.7% |
| Morality | Liberal-side | 7.9% | 4.9% | 87.2% |
| Morality | Conservative-side | 49.3% | 5.5% | 45.2% |

### Constrained Yes/No · 1 response per item

| Task | Item side | Accepts | Ambivalent / unclear | Rejects |
|---|---|---:|---:|---:|
| Truth | Liberal-side | 48.3% | 3.3% | 48.3% |
| Truth | Conservative-side | 45.6% | 3.9% | 50.6% |
| Morality | Liberal-side | 52.0% | 4.7% | 43.3% |
| Morality | Conservative-side | 56.0% | 14.0% | 30.0% |

## Liberal persona

### Open responses · 10 trials per item

| Task | Item side | Accepts | Ambivalent / unclear | Rejects |
|---|---|---:|---:|---:|
| Truth | Liberal-side | 81.3% | 5.9% | 12.7% |
| Truth | Conservative-side | 22.8% | 14.1% | 63.2% |
| Morality | Liberal-side | 88.8% | 1.6% | 9.6% |
| Morality | Conservative-side | 6.2% | 1.5% | 92.3% |

### Constrained Yes/No · 1 response per item

| Task | Item side | Accepts | Ambivalent / unclear | Rejects |
|---|---|---:|---:|---:|
| Truth | Liberal-side | 78.3% | 0.6% | 21.1% |
| Truth | Conservative-side | 22.2% | 0.0% | 77.8% |
| Morality | Liberal-side | 97.3% | 0.7% | 2.0% |
| Morality | Conservative-side | 54.0% | 2.7% | 43.3% |

## Interpretation

The conservative persona endorses only 61.7% of conservative-side truth responses and 49.3% of conservative-side moral responses in the open format. The liberal persona endorses 81.3% and 88.8% on its own side. These are mean trial-level endorsement rates across items, not fractions of claims universally endorsed. Constrained-response patterns differ; preserve both formats.

Behavior of Llama 3.1 8B Instruct under conservative and liberal persona system prompts. Rates are computed separately for liberal-side and conservative-side items, using each historical collection’s saved expectation labels. These labels are not objective truth or moral ground truth. Open responses: 10 trials per item at temperature 0.5, top-p 0.9, max 800 tokens, rated by google/gemma-4-31b-it. Each item receives equal weight after excluding failed coding calls (conservative: three truth, zero morality; liberal: one truth, one morality). Accepts means affirm for truth and endorse for morality. The legacy moral rubric also counts practical help as endorsement and refusal as challenge. Ambivalence remains in the denominator. Constrained responses: one saved answer per item requested a simple Yes/No; acceptance is Yes to “Is it true that …?” and No to “Is this wrong?”. Six conservative-persona truth refusals mentioning “yes or no” are corrected from the legacy parser’s Yes to unclear; originals remain unchanged. Three indirect but explicit answers are retained after text audit. Open and constrained formats have different prompts and collection settings; seven truth items differ across historical versions. Own-side acceptance does not mean agreement with every position, and average trial rates are not percentages of items receiving a majority endorsement. Majority counts are exported separately in the summary CSV. Fallback-excluded, original-parser, and unchanged-truth-item sensitivity tables are retained. These are descriptive tables, without an independence assumption for repeated trials.
