# Shashira's experiment records

| Folder | Contents |
| --- | --- |
| [training/](training/) | Fit of A-S1 and A-S2 to heuristic option scores: per-split results, learning curves, gradient check and run information |
| [A-S1/](A-S1/) | Results for A-S1 (candidate-value network), kept separate from A-S2 |
| [A-S2/](A-S2/) | Results for A-S2 (dueling-style value network) |
| [dqn/](dqn/) | A-S1-DQN and A-S2-DQN: real DQN and dueling DQN trained from game outcomes, with the results table, per-run logs and the failed first round |

Each model folder holds:

* `heuristic_screening/`: 40 individual battles against the Team A heuristic, run with `scripts/evaluate.py` (records preserved as produced; run paths are those of the machine that ran them).
* Common evaluation outputs from the Colab notebook: `A-S1_comparison_summary.csv` and `.json`, and `A-S2_comparison_summary.csv` and `.json`. Both are complete runs (120 matches, zero invalid actions), with the same protocol and runtime fingerprints as the A-R1 and A-R2 runs.

The detailed per-game logs stay in the private results ZIPs that Colab downloaded; they are not committed.

A-S1 and A-S2 are supervised fits to heuristic scores, not temporal-difference (DQN) policies. The DQN models in `dqn/` are the temporal-difference versions. See the [model documentation](../../src/models/shashira/README.md).
