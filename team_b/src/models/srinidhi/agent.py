"""CABT inference and deck handling with NumPy as the only runtime dependency."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FEATURE_SCHEMA, FEATURE_SCHEMAS, FEATURE_WIDTH, candidate_features, read_menu, valid_choice


ARCHITECTURES = ("linear", "mlp")


def read_deck(path):
    path = Path(path)
    try:
        cards = [int(row.strip()) for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
    except ValueError as error:
        raise ValueError(f"{path} must have one integer card ID per line with no header.") from error
    if len(cards) != 60 or any(card < 0 for card in cards):
        raise ValueError(f"{path} must have exactly 60 nonnegative card IDs; found {len(cards)} entries.")
    return cards


@dataclass(frozen=True)
class Weights:
    architecture: str
    source: str
    output: np.ndarray
    hidden: np.ndarray | None = None
    bias: np.ndarray | None = None
    feature_schema: str = FEATURE_SCHEMA

    def score_actions(self, features):
        if self.hidden is not None:
            features = np.maximum(features @ self.hidden + self.bias, 0.0)
        return features @ self.output


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        architecture = str(data["architecture"].item())
        source = str(data["source"].item())
        schema = data["feature_schema"].item()
        if schema not in FEATURE_SCHEMAS or architecture not in ARCHITECTURES:
            raise ValueError(f"Incompatible behavior-cloning model: {path}")
        output = data["output"].astype(np.float32)
        hidden = data["hidden"].astype(np.float32) if architecture == "mlp" else None
        bias = data["bias"].astype(np.float32) if architecture == "mlp" else None
    if architecture == "linear":
        if output.shape != (FEATURE_WIDTH,) or not np.isfinite(output).all():
            raise ValueError("Invalid linear checkpoint weights.")
    elif (
        output.ndim != 1
        or not output.size
        or hidden.shape != (FEATURE_WIDTH, output.size)
        or bias.shape != output.shape
        or not all(np.isfinite(tensor).all() for tensor in (output, hidden, bias))
    ):
        raise ValueError("Invalid MLP checkpoint weights.")
    return Weights(architecture, source, output, hidden, bias, schema)


def first_options(menu):
    return list(range(menu.maximum))


# This bootstrap policy is documented CABT option ordering for local comparisons.
# The stronger Chelsi baseline can be supplied as a separate callable.
STARTER_PRIORITY = {9: 5, 8: 4, 13: 3, 14: 2, 12: 1}


def starter_options(menu):
    if not menu.rankable:
        return first_options(menu)
    index = max(range(len(menu.options)), key=lambda i: STARTER_PRIORITY.get(menu.options[i].get("type"), 0))
    return [index]


class Agent:
    """Returns a deck at setup and current legal indices during play."""

    def __init__(self, deck, weights=None, reference="starter"):
        if reference not in ("starter", "first"):
            raise ValueError(f"Unknown reference policy: {reference}")
        self.deck = tuple(deck)
        self.weights = weights
        self.reference = first_options if reference == "first" else starter_options
        self.model_decisions = 0
        self.fallback_decisions = 0
        self.model_errors = 0

    def __call__(self, observation):
        menu = read_menu(observation)
        if menu is None:
            return list(self.deck) if observation.get("current") is None else []
        if self.weights is not None and menu.rankable:
            try:
                schema = getattr(self.weights, "feature_schema", FEATURE_SCHEMA)
                scores = self.weights.score_actions(candidate_features(observation, menu, schema=schema))
                if scores.shape != (len(menu.options),) or not np.isfinite(scores).all():
                    raise ValueError("The model returned invalid candidate scores.")
            except (TypeError, ValueError, OverflowError, FloatingPointError):
                self.model_errors += 1
            else:
                self.model_decisions += 1
                return [int(np.argmax(scores))]
        action = self.reference(menu)
        if not valid_choice(menu, action):
            raise ValueError("The reference policy returned an invalid action.")
        if self.weights is not None:
            self.fallback_decisions += 1
        return action
