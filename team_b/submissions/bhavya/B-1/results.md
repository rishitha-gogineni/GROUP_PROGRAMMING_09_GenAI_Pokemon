# Shared Actor Critic PPO Results

## Evaluation Setup

The Shared Actor Critic PPO model was evaluated after correcting the unordered multi-option probability calculation and adding explicit Yes/No option encoding.

- 50 best-of-three matches per comparison
- First-action baseline
- Random-action baseline
- Alternating starting seats
- Legal-action validation
- Error and fallback tracking

## Shared PPO Versus First Baseline

| Metric | Result |
|---|---:|
| Matches | 50 |
| Wins | 27 |
| Losses | 23 |
| Draws | 0 |
| Win rate | 54% |
| Error matches | 0 |
| Invalid actions | 0 |
| Fallbacks | 0 |
| Aborted games | 0 |

## Shared PPO Versus Random Baseline

| Metric | Result |
|---|---:|
| Matches | 50 |
| Wins | 50 |
| Losses | 0 |
| Draws | 0 |
| Win rate | 100% |
| Error matches | 0 |
| Invalid actions | 0 |
| Fallbacks | 0 |
| Aborted games | 0 |

## Summary

| Opponent | Matches | Wins | Losses | Win Rate |
|---|---:|---:|---:|---:|
| First-action baseline | 50 | 27 | 23 | 54% |
| Random-action baseline | 50 | 50 | 0 | 100% |

## Analysis

The Shared Actor Critic model was the strongest model in the final experiments. It achieved a 54% win rate against the deterministic first-action baseline and won all 50 matches against the random baseline.

All 100 matches completed successfully. There were zero error matches, invalid actions, fallbacks, and aborted games. Therefore, the reported results reflect the model's actual decisions rather than replacement actions from the safe-agent wrapper.

The shared representation likely improved sample efficiency because the actor and critic learned from common game-state features.

## Conclusion

The Shared Actor Critic PPO model learned a competitive policy under the tested training configuration and followed the simulator's response contract reliably.
