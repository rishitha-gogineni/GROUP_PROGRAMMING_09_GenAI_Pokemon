# Shared Actor Critic PPO Model

## Overview

The Shared Actor Critic PPO model is a Proximal Policy Optimization agent developed for the Pokemon Trading Card Game AI simulator. The actor selects legal actions and the critic estimates the value of the current game state.

## Architecture

- State input: 43 features
- Option input: 10 features per legal option
- Shared state network with 128 hidden units
- Tanh activation functions
- Actor head for scoring legal options
- Critic head for estimating state value

The actor and critic use a common state representation before branching into their respective heads.

## State Encoding

The 43-dimensional state vector includes turn and round information, player identity, first-player information, energy and board status, game result, turn-action count, deck and hand counts, active and bench information, discard and prize information, status conditions, selection context, selection limits, and the number of available legal options.

Numerical values are normalized before being passed to the network.

## Option Encoding

Each legal option is represented using a 10-dimensional vector containing:

- Option type and context
- Context card and deck information
- Effect
- Minimum and maximum selection counts
- Remaining damage counter
- Remaining energy cost
- Option position

String option types are encoded explicitly:

```text
Yes = 1.0
No = -1.0
```

## PPO Training

The model was trained through interaction with the local Pokemon TCG simulator. The rollout buffer stored observations, responses, old log probabilities, critic values, rewards, and terminal indicators.

Training used discounted returns, advantage estimation, the clipped PPO policy objective, value loss, entropy regularization, and gradient clipping.

## Action Selection and Validation

The actor produces logits for currently legal options. The logits are converted into probabilities using softmax. Multiple options are sampled without replacement, sorted, and validated before being returned to the simulator.

The validator checks that responses are lists of integer indices, contain no duplicates, remain within the option range, and satisfy the simulator's minimum and maximum selection counts.

The unordered response probability is calculated consistently with sampling. If both options in a two-option menu must be selected, `[0, 1]` is the only possible response and has probability 1.

## Checkpoint

```text
team_b/src/models/bhavyasree_ppo/checkpoints/shared_actor_critic.pt
```

## Testing

- Full project test suite: 36 tests passed
- Regression tests passed for unordered response probability
- Regression tests passed for Yes/No encoding
- Legal-action validation tests passed

## Evaluation

The model was evaluated against first-action and random-action baselines using 50 best-of-three matches per comparison. Results are documented in `RESULTS_shared_ppo.md`.
