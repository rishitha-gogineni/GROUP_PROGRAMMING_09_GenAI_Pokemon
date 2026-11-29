# Jiayi's common evaluation records

| Model | Colab run ID | Executed notebook | Comparison summaries |
| --- | --- | --- | --- |
| A-J1 | `20261124T035857Z_5f9c3b29` | [Notebook](../../notebooks/jiayi/06_Common_Evaluation_A_J1.ipynb) | [CSV](A-J1/A_J1_comparison_summary.csv), [JSON](A-J1/A_J1_comparison_summary.json) |
| A-J2 | `20261124T040209Z_b4e403e7` | [Notebook](../../notebooks/jiayi/06_Common_Evaluation_A_J2.ipynb) | [CSV](A-J2/A_J2_comparison_summary.csv), [JSON](A-J2/A_J2_comparison_summary.json) |

Each model completed 40 best-of-three matches per reference opponent. The [model documentation](../../src/models/jiayi/) and [individual heuristic battle results](../../src/models/jiayi/evaluation_results.csv) are in Jiayi's model folder.

## Original Colab exports

These files are the original outputs from the two executed Colab Common Evaluation runs. The run IDs, protocol and runtime IDs, and per-opponent totals agree with the comparison CSV and JSON files above. Both runs used `group9_common_bo3_v1` in the same recorded Linux CPU runtime and completed 40 best-of-three matches against each reference opponent.

| Model | Matches won–lost–drawn | Individual games | Error matches | Invalid responses | Engine rejections |
| --- | ---: | ---: | ---: | ---: | ---: |
| A-J1 | 95–25–0 | 272 | 0 | 0 | 0 |
| A-J2 | 103–17–0 | 263 | 0 | 0 | 0 |

All six opponent processes exited successfully. The game CSV rows agree with the games in the match reports, and the reported match outcomes agree with the best-of-three rule.

### A-J1

[Run info](A-J1/20261124T035857Z_5f9c3b29/run_info.json) · [Protocol](A-J1/20261124T035857Z_5f9c3b29/protocol.json) · [Completion](A-J1/20261124T035857Z_5f9c3b29/completion.json)

| Opponent | Match report | Game records | Opponent summary | Worker status |
| --- | --- | --- | --- | --- |
| `sample_random` | [Report](A-J1/20261124T035857Z_5f9c3b29/sample_random/report.json) | [Games CSV](A-J1/20261124T035857Z_5f9c3b29/sample_random/games.csv) | [Summary](A-J1/20261124T035857Z_5f9c3b29/sample_random/summary.json) | [Process](A-J1/20261124T035857Z_5f9c3b29/sample_random/process.json) |
| `first_options` | [Report](A-J1/20261124T035857Z_5f9c3b29/first_options/report.json) | [Games CSV](A-J1/20261124T035857Z_5f9c3b29/first_options/games.csv) | [Summary](A-J1/20261124T035857Z_5f9c3b29/first_options/summary.json) | [Process](A-J1/20261124T035857Z_5f9c3b29/first_options/process.json) |
| `last_options` | [Report](A-J1/20261124T035857Z_5f9c3b29/last_options/report.json) | [Games CSV](A-J1/20261124T035857Z_5f9c3b29/last_options/games.csv) | [Summary](A-J1/20261124T035857Z_5f9c3b29/last_options/summary.json) | [Process](A-J1/20261124T035857Z_5f9c3b29/last_options/process.json) |

### A-J2

[Run info](A-J2/20261124T040209Z_b4e403e7/run_info.json) · [Protocol](A-J2/20261124T040209Z_b4e403e7/protocol.json) · [Completion](A-J2/20261124T040209Z_b4e403e7/completion.json)

| Opponent | Match report | Game records | Opponent summary | Worker status |
| --- | --- | --- | --- | --- |
| `sample_random` | [Report](A-J2/20261124T040209Z_b4e403e7/sample_random/report.json) | [Games CSV](A-J2/20261124T040209Z_b4e403e7/sample_random/games.csv) | [Summary](A-J2/20261124T040209Z_b4e403e7/sample_random/summary.json) | [Process](A-J2/20261124T040209Z_b4e403e7/sample_random/process.json) |
| `first_options` | [Report](A-J2/20261124T040209Z_b4e403e7/first_options/report.json) | [Games CSV](A-J2/20261124T040209Z_b4e403e7/first_options/games.csv) | [Summary](A-J2/20261124T040209Z_b4e403e7/first_options/summary.json) | [Process](A-J2/20261124T040209Z_b4e403e7/first_options/process.json) |
| `last_options` | [Report](A-J2/20261124T040209Z_b4e403e7/last_options/report.json) | [Games CSV](A-J2/20261124T040209Z_b4e403e7/last_options/games.csv) | [Summary](A-J2/20261124T040209Z_b4e403e7/last_options/summary.json) | [Process](A-J2/20261124T040209Z_b4e403e7/last_options/process.json) |
