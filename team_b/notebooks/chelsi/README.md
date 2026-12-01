# Chelsi: notebooks

| Notebook | Status |
| --- | --- |
| `B-C_training_colab.ipynb` | Trains and evaluates B-C1 and B-C2 and builds both Kaggle archives. **Not yet executed.** |

Run it in a fresh Colab CPU runtime (Runtime > Run all) and upload the official competition ZIP
when prompted. Then commit the executed copy here as `B-C_training_colab_executed.ipynb`, along with
the files from the downloaded `chelsi_bc_results.zip` (weights, `experiments/chelsi/` and the
`results.csv` rows). The `.tar.gz` archives stay out of git.

B-BASE (heuristic-v1) has no notebook. It was evaluated with
`python3 -m team_b.scripts.evaluate` (see `team_b/experiments/chelsi/B-BASE/run_settings.json`).
