# Separate Actor Critic PPO Model

## Overview

The Separate Actor Critic PPO model is a Proximal Policy Optimization agent developed for the Pokemon Trading Card Game AI simulator. It uses independent neural-network pathways for the actor and critic.

The actor selects legal actions, while the critic independently estimates the value of the current game state.

## Architecture

### Actor

- State input: 43 features
- Option input: 10 features per legal option
- Independent actor-state network
- Independent actor-option network
- Actor head for scoring legal options
- 128-unit hidden layers
- ReLU activation functions

### Critic

- State input: 43 features
- Independent critic network
- 128-unit hidden layers
- ReLU activation functions
- Scalar state-value output

The actor and critic do not share their feature representations.

## State and Option Encoding

The state encoder produces a normalized 43-dimensional vector containing game-state, player-state, status, and selection information.

Each legal option is represented by a 10-dimensional vector containing option type, context, card and deck information, effects, selection limits, resource costs, and position.

String option types are encoded explicitly:

```text
Yes = 1.0
No = -1.0
```

## PPO Training

Training was performed through interaction with the local Pokemon TCG simulator. Rollout transitions stored observations, selected responses, old log probabilities, critic values, rewards, and terminal indicators.

The PPO update used discounted returns, advantage estimates, a clipped policy objective, value loss, entropy regularization, and gradient clipping.

## Action Selection and Validation

The actor produces logits for legal options and converts them into probabilities using softmax. Multiple options are sampled without replacement, sorted, and checked against the simulator's rules.

The validator checks response type, duplicate indices, index range, minimum selection count, and maximum selection count.

The unordered response probability is consistent with the sampling process. If both options in a two-option menu must be selected, `[0, 1]` has probability 1.

## Checkpoint

```text
team_b/src/models/bhavyasree_ppo/checkpoints/separate_actor_critic.pt
```

The checkpoint was independently verified:

```text
Model type: SeparateActorCritic
Missing keys: 0
Extra keys: 0
Maximum parameter difference: 0.0
```

## Testing

- Full project test suite: 36 tests passed
- Regression tests passed for unordered response probability
- Regression tests passed for Yes/No encoding
- Legal-action validation tests passed

## Evaluation

The model was evaluated against first-action and random-action baselines using 50 best-of-three matches per comparison. Results are documented in `RESULTS_separate_ppo.md`.
