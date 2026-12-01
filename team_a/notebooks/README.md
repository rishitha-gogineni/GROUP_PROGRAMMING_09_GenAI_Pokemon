
# Team A notebooks

| Owner or purpose | Notebooks |
| --- | --- |
| Common evaluation template | [06_Common_Agent_Evaluation.ipynb](06_Common_Agent_Evaluation.ipynb); fresh Colab CPU session, official ZIP and one agent `.tar.gz` |
| Rishitha | [Eight executed notebooks and input requirements](rishitha/) |
| Jiayi | [Training](jiayi/AJ1_AJ2_Policy_Training.ipynb), [individual-battle heuristic evaluation](jiayi/AJ1_AJ2_Policy_Evaluation.ipynb), [self-play](jiayi/AJ1_AJ2_Policy_Self_Play.ipynb), [A-J1 common evaluation](jiayi/06_Common_Evaluation_A_J1.ipynb), [A-J2 common evaluation](jiayi/06_Common_Evaluation_A_J2.ipynb) |
| Shashira | [A-S1 and A-S2 common evaluation notebooks](shashira/); the DQN models are trained with the `dqn.py` script, not a notebook, and are documented in [experiments/shashira/dqn](../experiments/shashira/dqn/) |
| Kavya | Add completed notebooks or links through the member's model README when available |

Keep the shared common template at its existing path so team links continue to work. Its output is 120 matches per model against three simple controls. Jiayi's existing heuristic evaluation uses 40 individual battles per policy and is a different experiment.

Executed notebooks retain their saved code, execution counts, outputs and figures. The repository organization changes paths only; it does not rerun notebook computations. Jiayi's training notebook has one input-path update to the canonical A-R1 experiment; the original downloaded version is retained in the local cleanup backup.
