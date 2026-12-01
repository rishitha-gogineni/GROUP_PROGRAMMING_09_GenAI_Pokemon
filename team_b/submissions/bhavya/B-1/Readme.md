# Shared Actor Critic PPO Model

## Overview

This directory contains the Shared Actor Critic PPO model developed for the Pokemon Trading Card Game AI simulator.

The model uses a common neural-network representation for both the actor and critic. The actor selects legal actions, while the critic estimates the value of the current game state.

## Architecture

- State input: 43 features
- Option input: 10 features per legal option
- Shared state network with 128 hidden units
- Tanh activation functions
- Actor head for action scoring
- Critic head for state-value estimation

The model combines the encoded game state with each available option and produces one score per legal option.

## State Encoding

The 43-dimensional state vector contains:

- Turn and round information
- Acting player index
- First-player information
- Energy, stadium, supporter, and retreat status
- Current game result
- Turn-action count
- Deck, hand, active, bench, discard, and prize information
- Bench capacity and win information
- Player status conditions
- Selection context and legal-option count

Numerical values are normalized before being passed to the network.

## Option Encoding

Each available legal option is encoded using 10 features:

- Option type
- Option context
- Context card
- Deck information
- Effect
- Minimum selection count
- Maximum selection count
- Remaining damage counter
- Remaining energy cost
- Option position

String option types are explicitly encoded:

```text
Yes = 1.0
No = -1.0
