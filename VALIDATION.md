# Release checks

The offline workflow ran from a clean export of the staged code, inputs and paper under Python 3.9.21. Run `python reproduce.py all` to repeat the checks. The [replication guide](REPLICATION.md) describes the separate inputs for raw probes.

| Check | Result |
| --- | --- |
| Core input integrity and scientific tests | 260 files verified and seven tests passed |
| Figure reconstruction | 19 pages across 17 PDFs matched the accepted figure files, including two multipage PDFs. The schematic uses the supplied artwork. |
| Steering | All 1,056 directed pairs for the main figure and 8,448 model–pair rows for the appendix |
| Four-condition comparison | All 136 table entries reconstructed from 44,880 paired classifications and 5,280 model-specific neutral judgments |
| Word and SAE probes | All 16 word and two SAE model–task runs reproduced the stored predictions, including the fixed baselines |
| Personality | 14 magnitudes, 2,640 high–low differences and 15 majority votes verified |
| Axis exclusion | 80 observed correlations, upper-tail counts and Holm correction verified using 99,999 permutations per condition |
| Depth gaps | 448 topic-balanced side-specific values reconstructed from item probabilities |

Separate local checks verified the SHA-256 digests of the two prepared text corpora and eight activation archives. Scoring the saved raw probes against the archived political states gave zero binary prediction mismatches across 16 model–task cases. The raw classifiers were not retrained during packaging. The core fresh-compute plan was inspected in dry-run mode. Fresh inference, SAE encoding, external model service calls and corpus training were not repeated. The exact numerical checks apply to the bundled measurements and the specified inputs.
