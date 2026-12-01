"""B-C1: Linear contextual card-action scorer (owner: Chelsi).

score(state, option) = w . make_row(state, option)

make_row crosses the state (context group + board flags, features.encode_state_c1)
with the option vector (sadaf-v1 encode_option), so the same option feature can
carry a different weight in different decision contexts (e.g. "pick this energy"
is good when gaining cards and bad when discarding). A plain state term would be a
per-decision constant and could not change the ranking, so it is only used for
fitting the score level, never relied on for choices.

Fitting: ridge regression (closed form) on teacher scores; the L2 strength is
chosen on the validation games. numpy is needed to fit only; scoring and loading
use the standard library so the Kaggle agent stays dependency-free.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ...contracts import FeatureVector

MODEL_ID = "B-C1"
ARCHITECTURE = "Linear contextual card-action scorer"

N_GROUPS = 8          # features.GROUPS
N_FLAGS = 4           # features.FLAGS
N_OPTION = 59         # sadaf-v1 encode_option length
N_OPTION_TYPES = 17
CARD_TYPE_SLICE = slice(18, 25)  # card-type one-hot inside the option vector
N_CARD_TYPES = 7

N_FEATURES = (1 + N_GROUPS + N_GROUPS * N_OPTION
              + N_OPTION_TYPES * N_CARD_TYPES + N_OPTION_TYPES * N_FLAGS)


def make_row(state: FeatureVector, option: FeatureVector) -> list[float]:
    """Interaction row (length N_FEATURES).

    [bias | group one-hot | group x option | main: option-type x card-type | main: option-type x flags]
    """
    if len(state) != N_GROUPS + N_FLAGS or len(option) != N_OPTION:
        raise ValueError(f"B-C1 expects state {N_GROUPS + N_FLAGS} and option {N_OPTION} numbers")
    groups, flags = list(state[:N_GROUPS]), list(state[N_GROUPS:])
    row = [1.0] + groups
    for g in groups:
        row.extend(g * x for x in option) if g else row.extend([0.0] * N_OPTION)
    main = groups[0]
    opt_type = option[:N_OPTION_TYPES]
    card_type = option[CARD_TYPE_SLICE]
    for t in opt_type:
        row.extend(main * t * c for c in card_type)
    for t in opt_type:
        row.extend(main * t * f for f in flags)
    return row


class Model:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.weights: list[float] | None = None

    @property
    def is_trained(self) -> bool:
        return self.weights is not None

    # ------------------------------------------------------------- training
    def fit(self, rows: Sequence[Sequence[float]], targets: Sequence[float]) -> "Model":
        """Ridge regression in closed form; the bias is not penalised."""
        import numpy as np

        X = np.asarray(rows, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        penalty = np.full(X.shape[1], self.l2)
        penalty[0] = 0.0
        A = X.T @ X + np.diag(penalty)
        w = np.linalg.solve(A + 1e-9 * np.eye(X.shape[1]), X.T @ y)
        self.weights = [float(v) for v in w]
        return self

    # ------------------------------------------------------------- scoring
    def score_row(self, row: Sequence[float]) -> float:
        w = self.weights
        return sum(w[i] * x for i, x in enumerate(row) if x)

    def score_options(self, state: FeatureVector, options: Sequence[FeatureVector]) -> list[float]:
        """One finite score per option, same order as `options`."""
        if not options:
            return []
        if not self.is_trained:
            return [0.0] * len(options)
        scores = [self.score_row(make_row(state, opt)) for opt in options]
        return [s if math.isfinite(s) else 0.0 for s in scores]

    def describe(self) -> dict:
        if not self.is_trained:
            return {"trained": False, "l2": self.l2}
        nonzero = sum(1 for v in self.weights if abs(v) > 1e-9)
        return {"trained": True, "l2": self.l2, "n_features": N_FEATURES,
                "nonzero_weights": nonzero}

    # ------------------------------------------------------------- artifact
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({
            "model_id": MODEL_ID, "architecture": ARCHITECTURE, "kind": "linear",
            "schema_version": "chelsi-v1", "n_features": N_FEATURES, "l2": self.l2,
            "weights": [round(v, 6) for v in self.weights],
        }) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Model":
        data = json.loads(Path(path).read_text())
        if data.get("kind") != "linear" or len(data["weights"]) != N_FEATURES:
            raise ValueError(f"{path} is not a B-C1 weight file")
        m = cls(l2=data.get("l2", 1.0))
        m.weights = [float(v) for v in data["weights"]]
        return m
