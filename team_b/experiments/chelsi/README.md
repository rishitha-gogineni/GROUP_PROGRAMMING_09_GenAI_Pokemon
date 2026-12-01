# Chelsi: experiment records

| Folder | Contents |
| --- | --- |
| `B-BASE/` | heuristic-v1 local evaluation (200 BO3 vs random, 200 vs first), transcribed from `../results.csv` |
| `B-C1/`, `B-C2/` | Run `B-20261201-004911` from `python3 -m team_b.src.models.chelsi.train`: `run_settings.json`, `training_metrics.json` (offline metrics, L2 search / per-epoch history), `evaluation.json` (50 BO3 vs heuristic-v1, random and first, per-match outcomes) |

Common Group 9 evaluation outputs (`<MODEL_ID>_comparison_summary.csv/.json` from
`team_b/notebooks/06_Common_Agent_Evaluation.ipynb`) go in the same per-model folders.
