"""Standard-library inference for the A-S1 and A-S2 candidate-value networks.

Both networks score each legal option with a number Q(s, a) in the same units
as the Team A heuristic's option scores (they were fitted to those scores).
Inference needs only the standard library, like the other Team A packages.
"""

import json
import math
from pathlib import Path

from ... import features

ARTIFACT_VERSION = 1
DIMENSION = len(features.FEATURE_NAMES)
STATE_DIMENSION = len(features.STATE_NAMES)


def finite_vector(values, size, name):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"{name} must contain {size} numbers.")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain finite numbers.")
    return tuple(float(value) for value in values)


def load_layers(layers, input_size, name):
    """Validate a list of dense layers and return plain tuples."""
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"{name} must be a non-empty list of layers.")
    result, width = [], input_size
    for position, layer in enumerate(layers):
        weights, bias = layer.get("W"), layer.get("b")
        if not isinstance(weights, list) or len(weights) != width:
            raise ValueError(f"{name} layer {position} has the wrong input size.")
        out = len(bias) if isinstance(bias, list) else -1
        if out <= 0:
            raise ValueError(f"{name} layer {position} has no bias.")
        result.append((tuple(finite_vector(row, out, f"{name} W row") for row in weights),
                       finite_vector(bias, out, f"{name} b")))
        width = out
    if width != 1:
        raise ValueError(f"{name} must end in one output.")
    return tuple(result)


def run_layers(layers, vector):
    """ReLU between layers, linear output; returns the single output value."""
    values = vector
    for position, (weights, bias) in enumerate(layers):
        out = list(bias)
        for value, row in zip(values, weights):
            if value:
                for j, weight in enumerate(row):
                    out[j] += value * weight
        last = position == len(layers) - 1
        values = out if last else [item if item > 0.0 else 0.0 for item in out]
    return values[0]


class ValueNetwork:
    """Common loading and scoring. Subclasses define the architecture."""

    MODEL_ID = None

    def __init__(self, model_path=None, *, parameters=None):
        if (model_path is None) == (parameters is None):
            raise ValueError("Supply exactly one of model_path or parameters.")
        if model_path is not None:
            parameters = json.loads(Path(model_path).read_text(encoding="utf-8"))
        if not isinstance(parameters, dict):
            raise ValueError("Model artifact must be a JSON object.")
        if parameters.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError("Unsupported artifact_version.")
        if parameters.get("model_id") != self.MODEL_ID:
            raise ValueError("Model ID mismatch.")
        if parameters.get("schema_version") != features.SCHEMA_VERSION:
            raise ValueError("Feature schema mismatch.")
        if parameters.get("feature_names") != list(features.FEATURE_NAMES):
            raise ValueError("Feature names or order mismatch.")
        active = parameters.get("active_indices")
        if (not isinstance(active, list) or not active or active != sorted(set(active))
                or any(type(i) is not int or not 0 <= i < DIMENSION for i in active)):
            raise ValueError("active_indices must be sorted unique feature positions.")
        self.active = tuple(active)
        self.mean = finite_vector(parameters.get("mean"), len(active), "mean")
        self.scale = finite_vector(parameters.get("scale"), len(active), "scale")
        if any(value <= 0 for value in self.scale):
            raise ValueError("Normalization scales must be positive.")
        self.target_mean = finite_vector([parameters.get("target_mean")], 1, "target_mean")[0]
        self.target_scale = finite_vector([parameters.get("target_scale")], 1, "target_scale")[0]
        if self.target_scale <= 0:
            raise ValueError("target_scale must be positive.")
        self._load_weights(parameters)

    # -- architecture hooks -------------------------------------------------
    def _load_weights(self, parameters):
        raise NotImplementedError

    def _scores(self, state, normalized):
        """Return one standardized value per legal option."""
        raise NotImplementedError

    # -- shared scoring -----------------------------------------------------
    def _normalize(self, option):
        raw = finite_vector(option, DIMENSION, "candidate")
        vector = [(raw[i] - m) / s for i, m, s in zip(self.active, self.mean, self.scale)]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Normalization produced nonfinite features.")
        return vector

    def score_options(self, state, options):
        """Return Q(s, a) in heuristic-score units, one per supplied option."""
        if not options:
            raise ValueError("At least one legal option is required.")
        normalized = [self._normalize(option) for option in options]
        standardized = self._scores(state, normalized)
        result = [value * self.target_scale + self.target_mean for value in standardized]
        if not all(math.isfinite(value) for value in result):
            raise ValueError("Model produced a nonfinite score.")
        return result

    def score_observation(self, observation):
        encoded = features.encode_observation(observation)
        state = list(features.describe_state(observation).values())
        return self.score_options(state, encoded["options"])
