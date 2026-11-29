"""A-S1: ordinary candidate-value network.

Q(s, a) = MLP(candidate features of (s, a)). Each legal option is scored on its
own with a ReLU network. The fitted network is a supervised warm start whose
targets are the Team A heuristic's option scores; it has not been trained with
temporal-difference (DQN) updates.
"""

from .value_model import ValueNetwork, load_layers, run_layers

MODEL_ID = "A-S1"
ARCHITECTURE = "Ordinary candidate-value network"


class Model(ValueNetwork):
    MODEL_ID = MODEL_ID

    def _load_weights(self, parameters):
        self.layers = load_layers(parameters.get("layers"), len(self.active), "layers")

    def _scores(self, state, normalized):
        # The state argument is unused: candidate vectors already contain
        # state interactions, so the contract passes an empty state.
        return [run_layers(self.layers, vector) for vector in normalized]
