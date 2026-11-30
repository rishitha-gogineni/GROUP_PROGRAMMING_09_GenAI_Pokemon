# Shashira Guntuka: real DQN and Dueling DQN (A-S1-DQN, A-S2-DQN)

These two models are trained with **temporal-difference learning from game outcomes**, as the handbook describes. They are separate from the supervised A-S1 and A-S2 models, which stay as the warm-start candidates.

## Method

Code: [dqn.py](../../../src/models/shashira/dqn.py) (numpy; the saved models load with the standard-library inference code).

* **Data:** games played in the official engine, collected while training. About 8,000 games per run: the learner against the Team A heuristic, starting from random seats and first-player order. Rishitha's logged games record no outcomes, so they are not used here.
* **Transitions:** one `(s, a, r, s', done)` per supported MAIN decision, linking each decision to the same player's next supported decision. Unsupported decisions use the heuristic.
* **Reward:** +1 win, -1 loss, 0 draw at the end, plus potential-based shaping from the prize lead (0.25 per lead, discount 0.97). The shaping does not change which policy is best.
* **Exploration:** epsilon-greedy over the legal options, decaying from 0.6 to 0.05. In the main configuration an exploratory move is the heuristic's move 80% of the time and a uniformly random legal option otherwise ("heuristic-guided"). Q-learning is off-policy, so the targets stay valid.
* **DQN:** a replay buffer (30,000 decisions), a target network that is hard-synced every 500 updates, Huber loss, Adam learning rate 2e-4, batches of 64. Targets take the maximum over the next decision's legal options only.
* **Dueling DQN:** Q = V(s) + A(s, a) - mean of A over the legal options, as in A-S2.
* **Inputs:** the shared frozen 375-feature encoder; the same 140 active features and normalisation as A-S1/A-S2.
* **Selection:** the checkpoint with the best win rate on 100 validation games (seeds 5000-5099); test games use seeds 7000 onward; training games use seeds 100000 onward. Nothing is chosen on test games.
* **Correctness checks:** hand-written TD gradients agree with finite differences (error about 3e-11), and the unit tests check that only the taken option gets a TD error and that the next-state maximum uses each decision's own legal set.

## Results: win rate against the Team A heuristic

Greedy play, alternating seats and first player, official sample deck. Native engine randomness is not controlled. All files: [results.csv](results.csv) and [runs](runs/).

| Configuration | Games per run | DQN wins | Dueling DQN wins |
| --- | ---: | ---: | ---: |
| Round 1: lr 5e-4, 200 iterations, 30% self-play (failed, kept) | 200 | 49 (24.5%) | 52 (26.0%) |
| Round 2, seed 42: lr 2e-4, 500 iterations, no self-play, guided 0.8 | 200 | 123 (61.5%) | 122 (61.0%) |
| Same, seed 1 | 500 | 270 (54.0%) | 287 (57.4%) |
| Same, seed 2 | 500 | 270 (54.0%) | 255 (51.0%) |
| Same, seed 3 | 500 | 275 (55.0%) | 268 (53.6%) |
| Seeds 1 to 3 pooled (1,500 games) | 1,500 | 815 (54.3%, 51.8% to 56.8%) | 810 (54.0%, 51.5% to 56.5%) |

Checkpoints at the end of training (instead of the validation-selected one) pool to 53.8% for DQN and 51.5% for Dueling DQN over the same 1,500 games. The 200-game seed-42 rows are higher than the later seeds; with 200 games the interval is about plus or minus 7 points, so treat them as noise, not the typical result.

Reading it carefully:

* The DQN models win slightly more than half of their games against the heuristic. The supervised A-S1 won 19 of 40 (47.5%). The two numbers are not strongly different at these sample sizes, but the TD models are not worse and may be slightly better.
* The two architectures are not separable: 54.3% vs 54.0% pooled. As in A-S2, V(s) does not change the ranking inside one decision, so the dueling split has limited room to matter here.
* A first-round failure is part of the record: with a higher learning rate (5e-4), 30% self-play, a smaller buffer and fewer iterations, both models stayed near 25%. Round 2 changed the learning rate, target sync, buffer, iterations, self-play and the guided-exploration share together, so the data cannot say which change mattered.
* Round 2 also compared guided 0.5 against guided 0.8 once each (seed 42). Both were around 50% to 60%, which is within the noise of 200 games.

## Packages and checks

Standalone packages (same layout as A-S1/A-S2): `A-S1-DQN_Candidate_Q_Network.tar.gz` (seed 3) and `A-S2-DQN_Dueling_Q_Network.tar.gz` (seed 2), each chosen by its best validation win rate. A 40-battle check with `scripts/evaluate.py` against the heuristic in the official-style runner gave 20/40 (50.0%) for A-S1-DQN and 27/40 (67.5%) for A-S2-DQN, with 0 invalid responses. Forty battles cannot separate these from 54%, and the Colab common evaluation has not been run for these two.

## Limits

* Opponent: only the Team A heuristic (plus its own exploration), so the policies are tuned to beat that opponent. Strength against other agents is untested.
* The reward and exploration are small design choices made in two rounds of tuning on validation games.
* Kaggle ratings for both packages are recorded in the [submission register](../../../submissions/register.csv); On 2026-11-30 A-S2-DQN read 293.4 (frozen) and the resubmitted A-S1-DQN 260.2 (about three hours old). The first A-S1-DQN copy's 448.1 was a frozen early value (Kaggle disabled it under its active-submission limit), not a settled rating. Ratings at this stage move by tens of points, so no conclusion about DQN strength is drawn from Kaggle here; the local results (about 54 percent against the heuristic for both) are the evidence.
