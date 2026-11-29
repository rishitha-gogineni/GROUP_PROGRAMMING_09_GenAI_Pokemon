# Jiayi's common evaluation records

| Model | Colab run ID | Executed notebook | Original summaries | Run records |
| --- | --- | --- | --- | --- |
| A-J1 | `20261124T035857Z_5f9c3b29` | [Notebook](../../notebooks/jiayi/06_Common_Evaluation_A_J1.ipynb) | [CSV](A-J1/A_J1_comparison_summary.csv), [JSON](A-J1/A_J1_comparison_summary.json) | [Metadata](A-J1/run_info.json), [matches](A-J1/match_outcomes.csv), [games](A-J1/game_outcomes.csv) |
| A-J2 | `20261124T040209Z_b4e403e7` | [Notebook](../../notebooks/jiayi/06_Common_Evaluation_A_J2.ipynb) | [CSV](A-J2/A_J2_comparison_summary.csv), [JSON](A-J2/A_J2_comparison_summary.json) | [Metadata](A-J2/run_info.json), [matches](A-J2/match_outcomes.csv), [games](A-J2/game_outcomes.csv) |

| Reference opponent | Matches per model | A-J1 W–L–D | A-J2 W–L–D |
| --- | ---: | ---: | ---: |
| Random (`sample_random`) | 40 | 34–6–0 | 40–0–0 |
| First option (`first_options`) | 40 | 21–19–0 | 23–17–0 |
| Last option (`last_options`) | 40 | 40–0–0 | 40–0–0 |
| **Overall** | **120** | **95–25–0 (79.17%)** | **103–17–0 (85.83%)** |

The runs completed 272 individual games for A-J1 and 263 for A-J2, with zero errored or unfinished matches, invalid responses, engine rejections, or failed workers. The overall match score averages the three opponent score rates, where a win counts as 1 and a draw as 0.5. The earlier [40-battle heuristic evaluations](../../src/models/jiayi/evaluation_results.csv) used individual battles. [Model documentation](../../src/models/jiayi/README.md).

The original Colab private-results archives, named `Common_Evaluation_<run_id>_private_results.zip`, supplied the run metadata and the shared [protocol](protocol.json). The match CSVs transcribe match IDs, outcomes and game counts from each opponent's `report.json`. The game CSVs combine the original `games.csv` records and add the opponent column. Match IDs restart for each opponent. Both run metadata files record Python 3.13.18 on Linux x86_64, installed package versions, and the original runtime, candidate archive and input fingerprints. The checkpoint hashes in the model registry match the packaged `model.json` hashes in those records.

Both runs used the official sample deck on each side, a Python seed base of 91000 and the recorded seat and reverse schedule. Native RNG control was unverified. The three reference opponents and 40 matches per opponent limit what these scores say about broader performance. Hosted Kaggle evidence is recorded separately. [Submission records](../../submissions/jiayi/README.md).
