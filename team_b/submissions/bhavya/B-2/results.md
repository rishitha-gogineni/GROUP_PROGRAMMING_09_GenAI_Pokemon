# Separate Actor Critic PPO Results

## Evaluation Setup

The Separate Actor Critic PPO model was evaluated after correcting the unordered multi-option probability calculation and adding explicit Yes/No option encoding.

- 50 best-of-three matches per comparison
- First-action baseline
- Random-action baseline
- Alternating starting seats
- Legal-action validation
- Error and fallback tracking

## Separate PPO Versus First Baseline

| Metric | Result |
|---|---:|
| Matches | 50 |
| Wins | 5 |
| Losses | 45 |
| Draws | 0 |
| Win rate | 10% |
| Error matches | 0 |
| Invalid actions | 0 |
| Fallbacks | 0 |
| Aborted games | 0 |

## Separate PPO Versus Random Baseline

| Metric | Result |
|---|---:|
| Matches | 50 |
| Wins | 1 |
| Losses | 49 |
| Draws | 0 |
| Win rate | 2% |
| Error matches | 0 |
| Invalid actions | 0 |
| Fallbacks | 0 |
| Aborted games | 0 |

## Summary

| Opponent | Matches | Wins | Losses | Win Rate |
|---|---:|---:|---:|---:|
| First-action baseline | 50 | 5 | 45 | 10% |
| Random-action baseline | 50 | 1 | 49 | 2% |

## Checkpoint Verification

The separate checkpoint was loaded into the expected `SeparateActorCritic` architecture.

- Missing keys: 0
- Extra keys: 0
- Maximum parameter difference after loading: 0.0

The poor performance was therefore not caused by an incorrectly loaded checkpoint.

## Reliability

All 100 matches completed successfully:

- Error matches: 0
- Invalid actions: 0
- Fallback responses: 0
- Aborted games: 0

The model followed the simulator's response contract even though its strategic performance was weak.

## Analysis

The Separate Actor Critic model achieved a 10% win rate against the first-action baseline and a 2% win rate against the random baseline.

Possible reasons include:

- Insufficient training episodes
- Limited rollout data
- Unsuitable PPO hyperparameters
- Insufficient exploration
- The difficulty of learning independent actor and critic representations
- A mismatch between training and evaluation conditions

The separate architecture may require longer training and more careful tuning than the shared architecture.

## Conclusion

The Separate Actor Critic PPO model was technically valid and produced legal actions, but it did not learn a competitive strategy under the tested training configuration. Future work should focus on longer training, better hyperparameter tuning, stronger exploration, and additional evaluation seeds.
