"""Loaders for the TD-trained networks (A-S1-DQN and A-S2-DQN).

Same network shapes as A-S1 / A-S2; only the weights, the model ID and the
unit of the scores differ (discounted game return, not heuristic-score units).
"""

from .model_1 import Model as _Ordinary
from .model_2 import Model as _Dueling


class DQNModel(_Ordinary):
    MODEL_ID = "A-S1-DQN"


class DuelingDQNModel(_Dueling):
    MODEL_ID = "A-S2-DQN"
