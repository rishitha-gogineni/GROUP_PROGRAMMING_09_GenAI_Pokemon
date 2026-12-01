"""B-C2: Small card-action MLP (owner: Chelsi).

score(state, option) = MLP([state ; option])  with state = sadaf-v1 encode_state
(68 numbers) and option = sadaf-v1 encode_option (59 numbers), i.e. the same 127
inputs B-SA1/B-SA2 use. Two ReLU hidden layers (64, 32) learn the state-option
interactions the linear B-C1 has to be given by hand.

Training: MSE on teacher scores (divided by 100), Adam, mini-batches, early
stopping on the validation games. Inputs are z-scored with training-set
statistics stored alongside the weights. numpy is needed to fit only; scoring
and loading use the standard library so the Kaggle agent stays dependency-free.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ...contracts import FeatureVector

MODEL_ID = "B-C2"
ARCHITECTURE = "Small card-action MLP"
TARGET_SCALE = 100.0


def make_row(state: FeatureVector, option: FeatureVector) -> list[float]:
    return list(state) + list(option)


class Model:
    def __init__(self, hidden: tuple[int, ...] = (64, 32), lr: float = 1e-3, epochs: int = 60,
                 batch_size: int = 256, patience: int = 8, weight_decay: float = 1e-5, seed: int = 0):
        self.hidden = tuple(hidden)
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.patience, self.weight_decay, self.seed = patience, weight_decay, seed
        self.mean: list[float] | None = None
        self.std: list[float] | None = None
        self.layers: list[dict] | None = None   # [{"W": [[...] per output], "b": [...]}]
        self.history: list[dict] = []

    @property
    def is_trained(self) -> bool:
        return self.layers is not None

    # ------------------------------------------------------------- training
    def fit(self, rows, targets, val_rows=None, val_targets=None) -> "Model":
        import numpy as np

        rng = np.random.default_rng(self.seed)
        X = np.asarray(rows, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)[:, None] / TARGET_SCALE
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-6] = 1.0
        Xn = (X - mean) / std
        has_val = val_rows is not None and len(val_rows) > 0
        if has_val:
            Xv = (np.asarray(val_rows, dtype=np.float64) - mean) / std
            yv = np.asarray(val_targets, dtype=np.float64)[:, None] / TARGET_SCALE

        sizes = [X.shape[1], *self.hidden, 1]
        params = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            params.append([rng.normal(0.0, math.sqrt(2.0 / n_in), (n_in, n_out)), np.zeros(n_out)])
        m = [[np.zeros_like(p) for p in layer] for layer in params]
        v = [[np.zeros_like(p) for p in layer] for layer in params]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0

        def forward(inp):
            acts = [inp]
            for i, (W, b) in enumerate(params):
                z = acts[-1] @ W + b
                acts.append(np.maximum(z, 0.0) if i < len(params) - 1 else z)
            return acts

        def mse(inp, out):
            return float(np.mean((forward(inp)[-1] - out) ** 2))

        best = (math.inf, None, 0)
        bad = 0
        # numpy 2 + Apple Accelerate can emit spurious matmul warnings; real
        # divergence is caught by the finite-loss check below instead.
        with np.errstate(all="ignore"):
            for epoch in range(1, self.epochs + 1):
                order = rng.permutation(len(Xn))
                for start in range(0, len(order), self.batch_size):
                    idx = order[start:start + self.batch_size]
                    acts = forward(Xn[idx])
                    grad = 2.0 * (acts[-1] - y[idx]) / len(idx)
                    step += 1
                    for i in range(len(params) - 1, -1, -1):
                        W, b = params[i]
                        gW = acts[i].T @ grad + self.weight_decay * W
                        gb = grad.sum(axis=0)
                        if i > 0:
                            grad = (grad @ W.T) * (acts[i] > 0)
                        for j, g in enumerate((gW, gb)):
                            m[i][j] = b1 * m[i][j] + (1 - b1) * g
                            v[i][j] = b2 * v[i][j] + (1 - b2) * g * g
                            mhat = m[i][j] / (1 - b1 ** step)
                            vhat = v[i][j] / (1 - b2 ** step)
                            params[i][j] = params[i][j] - self.lr * mhat / (np.sqrt(vhat) + eps)
                train_mse = mse(Xn, y) * TARGET_SCALE ** 2
                val_mse = mse(Xv, yv) * TARGET_SCALE ** 2 if has_val else train_mse
                if not (math.isfinite(train_mse) and math.isfinite(val_mse)):
                    raise FloatingPointError(f"B-C2 training diverged at epoch {epoch}")
                self.history.append({"epoch": epoch, "train_mse": round(train_mse, 4),
                                     "val_mse": round(val_mse, 4)})
                if val_mse < best[0] - 1e-6:
                    best, bad = (val_mse, [[p.copy() for p in layer] for layer in params], epoch), 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        self.best_epoch = best[2]
        self.mean, self.std = [float(x) for x in mean], [float(x) for x in std]
        self.layers = [{"W": W.T.tolist(), "b": b.tolist()} for W, b in best[1]]
        return self

    # ------------------------------------------------------------- scoring
    def score_row(self, row: Sequence[float]) -> float:
        x = [(r - mu) / sd for r, mu, sd in zip(row, self.mean, self.std)]
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            z = [sum(w * xi for w, xi in zip(w_row, x)) + b for w_row, b in zip(layer["W"], layer["b"])]
            x = [zi if zi > 0.0 else 0.0 for zi in z] if i < last else z
        return x[0] * TARGET_SCALE

    def score_options(self, state: FeatureVector, options: Sequence[FeatureVector]) -> list[float]:
        """One finite score per option, same order as `options`."""
        if not options:
            return []
        if not self.is_trained:
            return [0.0] * len(options)
        scores = [self.score_row(make_row(state, opt)) for opt in options]
        return [s if math.isfinite(s) else 0.0 for s in scores]

    def describe(self) -> dict:
        info = {"hidden": list(self.hidden), "lr": self.lr, "batch_size": self.batch_size,
                "max_epochs": self.epochs, "patience": self.patience,
                "weight_decay": self.weight_decay, "seed": self.seed, "trained": self.is_trained}
        if self.is_trained:
            info["n_inputs"] = len(self.mean)
            info["parameters"] = sum(len(l["b"]) * (1 + len(l["W"][0])) for l in self.layers)
            info["best_epoch"] = getattr(self, "best_epoch", None)
            info["epochs_run"] = len(self.history)
        return info

    # ------------------------------------------------------------- artifact
    def save(self, path: Path) -> None:
        r = lambda xs: [round(x, 6) for x in xs]  # noqa: E731
        Path(path).write_text(json.dumps({
            "model_id": MODEL_ID, "architecture": ARCHITECTURE, "kind": "mlp",
            "schema_version": "chelsi-v1", "hidden": list(self.hidden),
            "target_scale": TARGET_SCALE, "mean": r(self.mean), "std": r(self.std),
            "layers": [{"W": [r(row) for row in l["W"]], "b": r(l["b"])} for l in self.layers],
        }) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Model":
        data = json.loads(Path(path).read_text())
        if data.get("kind") != "mlp":
            raise ValueError(f"{path} is not a B-C2 weight file")
        m = cls(hidden=tuple(data["hidden"]))
        m.mean, m.std, m.layers = data["mean"], data["std"], data["layers"]
        return m
