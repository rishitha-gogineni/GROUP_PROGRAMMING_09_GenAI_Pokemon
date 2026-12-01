# Chelsi: notebooks

| Notebook | Status |
| --- | --- |
| `B-C_training_colab.ipynb` | Clean copy: trains and evaluates B-C1 and B-C2 and builds both Kaggle archives |
| `06_Common_Agent_Evaluation_B-C1_executed.ipynb`, `..._B-C2_executed.ipynb` | Group 9 common evaluation runs `20261201T013014Z_136e8cfc` (B-C1) and `20261201T013316Z_5ee8b3a1` (B-C2), complete and valid |
| `B-C_training_colab_executed.ipynb` | Executed run `B-20261201-004911` (Colab CPU, Python 3.13, numpy 2.4.6, commit `4e8f0d6`) |

To rerun, open the clean copy in a fresh Colab CPU runtime (Runtime > Run all) and upload the
official competition ZIP when prompted.

B-BASE (heuristic-v1) has no notebook. It was evaluated with
`python3 -m team_b.scripts.evaluate` (see `team_b/experiments/chelsi/B-BASE/run_settings.json`).
