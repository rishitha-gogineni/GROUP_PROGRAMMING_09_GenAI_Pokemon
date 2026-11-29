"""A-S2: dueling-style state value plus legal-candidate advantage network.

Q(s, a) = V(s) + A(s, a) - mean over the current legal options of A(s, .)

V(s) comes from a small network on the 21 visible state features. A(s, a) comes
from a separate network on the 375-feature candidate vector. The legal-set
mean makes the split identifiable. Because V(s) is the same for every option in
one decision, it cannot change which option ranks first; it is fitted and
reported, but the ranking comes from the advantage stream alone. The fitted
network is a supervised warm start on the Team A heuristic's option scores, not
a temporal-difference (Dueling DQN) trained policy.
"""

from .value_model import (STATE_DIMENSION, ValueNetwork, finite_vector,
                          load_layers, run_layers)

MODEL_ID = "A-S2"
ARCHITECTURE = "Dueling-style state value and legal-candidate advantage network"


class Model(ValueNetwork):
    MODEL_ID = MODEL_ID

    def _load_weights(self, parameters):
        self.state_mean = finite_vector(parameters.get("state_mean"), STATE_DIMENSION, "state_mean")
        self.state_scale = finite_vector(parameters.get("state_scale"), STATE_DIMENSION, "state_scale")
        if any(value <= 0 for value in self.state_scale):
            raise ValueError("State scales must be positive.")
        self.state_layers = load_layers(parameters.get("state_layers"), STATE_DIMENSION, "state_layers")
        self.advantage_layers = load_layers(parameters.get("advantage_layers"), len(self.active),
                                            "advantage_layers")

    def _scores(self, state, normalized):
        raw_state = finite_vector(state, STATE_DIMENSION, "state")
        state_vector = [(v - m) / s for v, m, s in zip(raw_state, self.state_mean, self.state_scale)]
        value = run_layers(self.state_layers, state_vector)
        advantages = [run_layers(self.advantage_layers, vector) for vector in normalized]
        average = sum(advantages) / len(advantages)
        return [value + advantage - average for advantage in advantages]
