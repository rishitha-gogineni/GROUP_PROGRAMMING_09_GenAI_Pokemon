# Shashira's executed notebooks

| Notebook | Model | Result |
| --- | --- | --- |
| [06_Common_Evaluation_A-S1.ipynb](06_Common_Evaluation_A-S1.ipynb) | A-S1 candidate-value network | 82.50% overall, eligible |
| [06_Common_Evaluation_A-S2.ipynb](06_Common_Evaluation_A-S2.ipynb) | A-S2 dueling-style value network | 83.33% overall, eligible |

Each is [06_Common_Agent_Evaluation.ipynb](../06_Common_Agent_Evaluation.ipynb) run unchanged in a fresh Colab CPU session, with the official competition ZIP and one model archive. The comparison CSV and JSON files are in [experiments/shashira](../../experiments/shashira/).


A-S1-DQN and A-S2-DQN have no Colab common evaluation notebook. They are trained with the `dqn.py` script, and their results, logs and the failed first round are in [experiments/shashira/dqn](../../experiments/shashira/dqn/).
