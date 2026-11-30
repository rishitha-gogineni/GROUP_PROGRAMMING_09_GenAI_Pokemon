# Shashira Guntuka: A-S1 and A-S2 candidate-value networks

Two small value-style networks that score each legal option with a number Q(s, a). The agent plays the highest-scoring option on supported decisions and uses Team A's frozen heuristic on everything else.

| ID | Architecture | Parameters | Artifact |
| --- | --- | ---: | --- |
| A-S1 | Ordinary candidate-value network: 140 active features → 64 → 32 → 1 (ReLU) | 11,137 | [a_s1.json](a_s1.json) |
| A-S2 | Dueling-style: state stream 21 → 32 → 1 gives V(s); candidate stream 140 → 64 → 32 → 1 gives A(s, a); Q = V + A − mean of A over the legal options | 11,874 | [a_s2.json](a_s2.json) |

## What these models are, and are not

Both were fitted by **supervised regression to the Team A heuristic's option scores**. Rishitha's demonstration collection recorded the heuristic's score for every legal option (`teacher_scores`), which gives a dense target for each decision. This is the warm start named in the original plan. **It is not DQN or Dueling DQN training:** there is no replay buffer, Bellman target or target network, and no model here was trained from game outcomes. Report the models as "candidate-value network" and "dueling-style value network" fitted to heuristic scores. The real DQN and Dueling DQN, trained with temporal-difference updates from game outcomes, are separate models: see the section below and [dqn.py](dqn.py).

Because the targets come from the heuristic, the ceiling is imitating that heuristic. Good agreement with it is not evidence of stronger play.

## How the dueling split behaves

V(s) is the same for every option in one decision, so it cannot change which option ranks first. A-S2's choices come from its advantage stream alone, and the unit tests check this. V(s) is still fitted and reported. It is harder to predict than the option ranking: the average heuristic score of a decision depends on which options exist, and 21 visible state numbers only partly capture that. That is why A-S2's score error is larger than A-S1's while its ranking agreement is similar.

## Data, features and training

* Data: Rishitha's 300 heuristic demonstration games, with her existing split by game (210 train, 45 validation, 45 held out; 2,161 / 539 / 390 decisions). Games are never split across sets. [Source](../../../experiments/rishitha/ar1_linear/training/).
* Features: the shared frozen `ar1-visible-v1` encoder ([features.py](../../features.py)). Of its 375 candidate features, 140 vary in the training games and are used; constant ones are dropped. A-S2's state stream uses the 21 visible state values from `describe_state`. Only the acting player's visible information is used.
* Supported decisions: MAIN selections with one required choice and at least two options. All other decisions, including the initial deck selection, use the heuristic.
* Training: numpy, Adam, learning rate 0.002, L2 1e-5, 64 decisions per batch, up to 200 epochs, seed 42. The epoch with the lowest validation RMSE is kept. Held-out games are used once, for the table below. Hand-written gradients were checked against finite differences (largest scaled error 1.2e-7).

## Offline results (not game results)

Score error is in heuristic-score units. "Top-set agreement" means the model's top option has the heuristic's maximum score; "exact" means it is the same option the heuristic chose.

| Model | Held-out RMSE | Held-out MAE | Top-set agreement | Exact agreement |
| --- | ---: | ---: | ---: | ---: |
| A-S1 | 1.42 | 0.43 | 99.74% | 95.38% |
| A-S2 | 14.77 | 10.37 | 98.97% | 96.41% |

All 390 held-out decisions are one sample; the 0.77 point gap in top-set agreement is 3 decisions. Full per-split numbers and learning curves: [training results](../../../experiments/shashira/training/).

## Game results

Individual battles against the Team A heuristic (40 battles, shared seeds and seat alternation from `configs/evaluation.json`, official sample deck), run with `scripts/evaluate.py`:

| Model | Wins / battles | Win rate | Wilson 95% interval | Invalid responses |
| --- | ---: | ---: | --- | ---: |
| A-S1 | 19 / 40 | 47.5% | 32.9% to 62.5% | 0 |
| A-S2 | 15 / 40 | 37.5% | 24.2% to 53.0% | 0 |

These intervals overlap, and 40 battles cannot separate the models. Native engine randomness is not controlled. Records: [A-S1](../../../experiments/shashira/A-S1/heuristic_screening/), [A-S2](../../../experiments/shashira/A-S2/heuristic_screening/). The Colab common evaluation results follow.

## Common evaluation (Colab)

`06_Common_Agent_Evaluation.ipynb` run unchanged in a fresh Colab CPU session per model: 40 best-of-three matches against each of three simple reference policies on the official sample deck. Protocol and runtime fingerprints match the A-R1 and A-R2 runs. Native engine randomness is not controlled.

| Model | Random | First option | Last option | Overall | Invalid actions | Mean decision time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A-S1 | 40/40 | 19/40 | 40/40 | 82.50% | 0 | 3.2 to 4.1 ms |
| A-S2 | 39/40 | 21/40 | 40/40 | 83.33% | 0 | 3.1 to 4.1 ms |

The models differ by one match out of 120, and the first-option results (19 and 21 of 40) swing by two matches. Treat them as equal. Both are copies of a heuristic, so they show that the learned networks reproduce its play, not that they improve on it. Records: [A-S1](../../../experiments/shashira/A-S1/), [A-S2](../../../experiments/shashira/A-S2/); executed notebooks in [notebooks/shashira](../../../notebooks/shashira/).

## Real DQN and Dueling DQN (A-S1-DQN, A-S2-DQN)

Same network shapes as A-S1 and A-S2, trained by [dqn.py](dqn.py) with a replay buffer, a hard-updated target network, TD(0) targets that maximise over the next legal options only, and game-outcome rewards (win +1, loss -1, with prize-lead shaping). Games are played in the official engine against the Team A heuristic, with heuristic-guided epsilon-greedy exploration. Artifacts: [a_s1_dqn.json](a_s1_dqn.json), [a_s2_dqn.json](a_s2_dqn.json), loaded by [model_dqn.py](model_dqn.py).

Against the Team A heuristic over 1,500 games per architecture (three seeds, 500 games each): DQN 54.3% (51.8% to 56.8%) and Dueling DQN 54.0% (51.5% to 56.5%). The first tuning round failed (about 25%) and is kept. Full method, tables and limits: [experiments/shashira/dqn](../../../experiments/shashira/dqn/). Both were submitted to Kaggle on 2026-11-29 and passed validation (readings 250 to 293 on 2026-11-30, still moving; the first A-S1-DQN copy's 448.1 was a frozen early value because Kaggle disabled it, so A-S1-DQN was resubmitted; see the submission register); the Colab common evaluation has not been run for them.

## Reproduce

From the repository root, with numpy installed:

```bash
python -m unittest team_a.src.models.shashira.test_value_models -v
python -m team_a.src.models.shashira.train --source team_a/experiments/rishitha/ar1_linear \
  --output team_a/src/models/shashira --results team_a/experiments/shashira/training --seed 42
python -m team_a.src.models.shashira.build_package --deck-file /path/to/official_sample/deck.csv \
  --output-dir /path/to/new_archives            # add --models A-S1-DQN A-S2-DQN for the TD models
python -m team_a.src.models.shashira.dqn --arch dqn --sdk-dir /path/to/official_sample \
  --out /path/to/run --iterations 500 --lr 2e-4 --target-sync 500 --p-self 0 --guided 0.8 --buffer 30000 --seed 3
```

Inference uses only the standard library. In a local sandbox run a decision took about 1.8 ms on average (maximum about 21 ms); the Colab diagnostics record the figures for that run.

```python
from team_a.src.models.shashira.model_1 import Model as CandidateValue
from team_a.src.models.shashira.model_2 import Model as DuelingValue

a_s1 = CandidateValue("team_a/src/models/shashira/a_s1.json")
a_s2 = DuelingValue("team_a/src/models/shashira/a_s2.json")
scores = a_s2.score_observation(observation)  # one score per legal option
```

## Limits

* Fitted to heuristic scores, so it inherits the heuristic's weaknesses.
* A-S1 and A-S2 are not trained with outcomes or temporal-difference updates; A-S1-DQN and A-S2-DQN are.
* Local engine runs only; not a Kaggle rating. Kaggle submission evidence is tracked in the [submission register](../../../submissions/register.csv).
