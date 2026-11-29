"""Fit A-S1 and A-S2 to the Team A heuristic's option scores (numpy only).

Targets are the heuristic scores that Rishitha's demonstration collection
recorded for EVERY legal option of each supported MAIN decision
(`teacher_scores`). This is supervised value regression, a warm start, and not
temporal-difference learning. Games are split by game_id exactly as in
Rishitha's `dataset_manifest.json`; the held-out games are used once, for the
final report, and never for model selection.

Run from the repository root:
    python -m team_a.src.models.shashira.train --source team_a/experiments/rishitha/ar1_linear \
        --output team_a/src/models/shashira --seed 42
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from ... import features

SPLITS = ("train", "validation", "held_out")
ARTIFACT_VERSION = 1
SEED, EPOCHS, BATCH_DECISIONS = 42, 200, 64
HIDDEN = (64, 32)
STATE_HIDDEN = (32,)
LEARNING_RATE, L2 = 0.002, 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


# ---------------------------------------------------------------- data ----
def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_split(source, split, manifest):
    rows = read_rows(Path(source) / "training" / (split + ".jsonl"))
    entry = manifest[split]
    require(len(rows) == entry["rows"], f"{split}: row count differs from the manifest.")
    require({row["game_id"] for row in rows} == set(entry["game_ids"]),
            f"{split}: game groups differ from the manifest.")
    examples = []
    for row in rows:
        encoded = features.encode_observation(row["observation"])
        options = np.asarray(encoded["options"], dtype=np.float64)
        scores = np.asarray(row["teacher_scores"], dtype=np.float64)
        chosen = row["chosen_option_index"]
        require(options.shape == (len(scores), len(features.FEATURE_NAMES)),
                "Candidate matrix and teacher score count differ.")
        require(encoded["option_indices"] == row["legal_option_indices"], "Option order mismatch.")
        require(np.isfinite(options).all() and np.isfinite(scores).all(), "Nonfinite values.")
        require(type(chosen) is int and 0 <= chosen < len(scores), "Invalid chosen index.")
        require(scores[chosen] == scores.max(), "Teacher did not choose a maximum-score option.")
        state = np.asarray(list(features.describe_state(row["observation"]).values()), dtype=np.float64)
        examples.append({"x": options, "y": scores, "state": state, "chosen": chosen,
                         "game_id": row["game_id"], "step": row["step"]})
    return examples


def load_dataset(source):
    manifest = json.loads((Path(source) / "training" / "dataset_manifest.json").read_text())
    data = {split: load_split(source, split, manifest) for split in SPLITS}
    groups = [{e["game_id"] for e in data[split]} for split in SPLITS]
    require(not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]),
            "Game split leakage.")
    return manifest, data


def fit_normalization(train):
    matrix = np.concatenate([e["x"] for e in train])
    mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
    active = np.flatnonzero(scale >= 1e-6)
    states = np.stack([e["state"] for e in train])
    state_mean, state_scale = states.mean(axis=0), states.std(axis=0)
    state_scale[state_scale < 1e-6] = 1.0
    targets = np.concatenate([e["y"] for e in train])
    return {"active": active, "mean": mean[active], "scale": scale[active],
            "state_mean": state_mean, "state_scale": state_scale,
            "target_mean": float(targets.mean()), "target_scale": float(targets.std())}


def prepare(examples, norm):
    """Normalized, packed arrays: one row per legal option plus group bookkeeping."""
    x = np.concatenate([(e["x"][:, norm["active"]] - norm["mean"]) / norm["scale"] for e in examples])
    y = np.concatenate([(e["y"] - norm["target_mean"]) / norm["target_scale"] for e in examples])
    sizes = np.asarray([len(e["y"]) for e in examples])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    states = np.stack([(e["state"] - norm["state_mean"]) / norm["state_scale"] for e in examples])
    return {"x": x, "y": y, "sizes": sizes, "starts": starts, "states": states,
            "raw_y": np.concatenate([e["y"] for e in examples]),
            "chosen": np.asarray([e["chosen"] for e in examples])}


def batch(packed, decisions):
    """Select whole decisions; keeps each decision's options together."""
    rows = np.concatenate([np.arange(packed["starts"][d], packed["starts"][d] + packed["sizes"][d])
                           for d in decisions])
    sizes = packed["sizes"][decisions]
    return {"x": packed["x"][rows], "y": packed["y"][rows], "sizes": sizes,
            "starts": np.r_[0, np.cumsum(sizes)[:-1]], "states": packed["states"][decisions]}


# ------------------------------------------------------------ networks ----
def init_layers(rng, widths):
    layers = []
    for fan_in, fan_out in zip(widths[:-1], widths[1:]):
        layers.append({"W": rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)),
                       "b": np.zeros(fan_out)})
    return layers


def forward_layers(layers, x):
    activations, value = [x], x
    for position, layer in enumerate(layers):
        value = value @ layer["W"] + layer["b"]
        if position < len(layers) - 1:
            value = np.maximum(value, 0.0)
        activations.append(value)
    return activations


def backward_layers(layers, activations, grad_out):
    """grad_out has shape (N, 1). Returns per-layer gradients."""
    grads, grad = [None] * len(layers), grad_out
    for position in range(len(layers) - 1, -1, -1):
        inputs = activations[position]
        grads[position] = {"W": inputs.T @ grad, "b": grad.sum(axis=0)}
        if position:
            grad = (grad @ layers[position]["W"].T) * (activations[position] > 0)
    return grads


class OrdinaryValueNet:
    """A-S1: Q = MLP(candidate)."""

    def __init__(self, rng, inputs):
        self.layers = init_layers(rng, (inputs,) + HIDDEN + (1,))

    def params(self):
        return {"layers": self.layers}

    def predict(self, data):
        return forward_layers(self.layers, data["x"])[-1][:, 0]

    def loss_and_grads(self, data):
        acts = forward_layers(self.layers, data["x"])
        q = acts[-1][:, 0]
        error = q - data["y"]
        loss = 0.5 * np.mean(error ** 2)
        grads = backward_layers(self.layers, acts, (error / len(error))[:, None])
        return loss, {"layers": grads}


class DuelingValueNet:
    """A-S2: Q = V(state) + A(candidate) - mean_legal(A)."""

    def __init__(self, rng, inputs, state_inputs):
        self.state_layers = init_layers(rng, (state_inputs,) + STATE_HIDDEN + (1,))
        self.advantage_layers = init_layers(rng, (inputs,) + HIDDEN + (1,))

    def params(self):
        return {"state_layers": self.state_layers, "advantage_layers": self.advantage_layers}

    def _forward(self, data):
        s_acts = forward_layers(self.state_layers, data["states"])
        a_acts = forward_layers(self.advantage_layers, data["x"])
        sizes, starts = data["sizes"], data["starts"]
        advantage = a_acts[-1][:, 0]
        mean_adv = np.add.reduceat(advantage, starts) / sizes
        value = s_acts[-1][:, 0]
        q = np.repeat(value - mean_adv, sizes) + advantage
        return s_acts, a_acts, q

    def predict(self, data):
        return self._forward(data)[2]

    def loss_and_grads(self, data):
        s_acts, a_acts, q = self._forward(data)
        sizes, starts = data["sizes"], data["starts"]
        error = q - data["y"]
        loss = 0.5 * np.mean(error ** 2)
        dq = error / len(error)
        group_sum = np.add.reduceat(dq, starts)
        d_value = group_sum[:, None]
        d_adv = (dq - np.repeat(group_sum / sizes, sizes))[:, None]
        return loss, {"state_layers": backward_layers(self.state_layers, s_acts, d_value),
                      "advantage_layers": backward_layers(self.advantage_layers, a_acts, d_adv)}


def flatten(params):
    for name, layers in params.items():
        for position, layer in enumerate(layers):
            yield (name, position, "W"), layer["W"]
            yield (name, position, "b"), layer["b"]


class Adam:
    def __init__(self, params, lr, l2, betas=(0.9, 0.999), eps=1e-8):
        self.lr, self.l2, self.betas, self.eps, self.t = lr, l2, betas, eps, 0
        self.m = {key: np.zeros_like(value) for key, value in flatten(params)}
        self.v = {key: np.zeros_like(value) for key, value in flatten(params)}

    def step(self, params, grads):
        self.t += 1
        b1, b2 = self.betas
        grad_lookup = {(n, p, k): g[k] for n, gl in grads.items() for p, g in enumerate(gl) for k in ("W", "b")}
        for key, value in flatten(params):
            grad = grad_lookup[key] + (self.l2 * value if key[2] == "W" else 0.0)
            self.m[key] = b1 * self.m[key] + (1 - b1) * grad
            self.v[key] = b2 * self.v[key] + (1 - b2) * grad ** 2
            m_hat = self.m[key] / (1 - b1 ** self.t)
            v_hat = self.v[key] / (1 - b2 ** self.t)
            value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ------------------------------------------------------------- metrics ----
def metrics(model, packed, norm):
    q = model.predict(packed) * norm["target_scale"] + norm["target_mean"]
    truth = packed["raw_y"]
    top_set = exact = 0
    for d, (start, size) in enumerate(zip(packed["starts"], packed["sizes"])):
        scores, teacher = q[start:start + size], truth[start:start + size]
        pick = int(np.argmax(scores))
        top_set += teacher[pick] == teacher.max()
        exact += pick == packed["chosen"][d]
    n = len(packed["sizes"])
    return {"rmse": float(np.sqrt(np.mean((q - truth) ** 2))), "mae": float(np.mean(np.abs(q - truth))),
            "top_set_agreement": top_set / n, "exact_agreement": exact / n, "decisions": n,
            "options": int(len(truth))}


def snapshot(params):
    return {name: [{k: layer[k].copy() for k in ("W", "b")} for layer in layers]
            for name, layers in params.items()}


def restore(params, saved):
    for name, layers in params.items():
        for layer, kept in zip(layers, saved[name]):
            layer["W"][...], layer["b"][...] = kept["W"], kept["b"]


def train_model(model, train, validation, norm, seed, epochs):
    rng = np.random.default_rng(seed)
    optimizer = Adam(model.params(), LEARNING_RATE, L2)
    count = len(train["sizes"])
    best, best_state, history = (float("inf"), 0), None, []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(count)
        losses = []
        for begin in range(0, count, BATCH_DECISIONS):
            part = batch(train, order[begin:begin + BATCH_DECISIONS])
            loss, grads = model.loss_and_grads(part)
            optimizer.step(model.params(), grads)
            losses.append(loss)
        val = metrics(model, validation, norm)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_rmse": val["rmse"],
                        "validation_top_set_agreement": val["top_set_agreement"]})
        if val["rmse"] < best[0]:
            best, best_state = (val["rmse"], epoch), snapshot(model.params())
    restore(model.params(), best_state)
    return best[1], history


def gradient_check(seed=7):
    """Compare analytic gradients with central differences on a tiny fixture.

    The error is scaled with a floor of 1e-3 so two near-zero gradients cannot
    produce a misleading large ratio."""
    rng = np.random.default_rng(seed)
    sizes = np.asarray([3, 2, 4])
    data = {"x": rng.normal(size=(9, 5)), "y": rng.normal(size=9), "sizes": sizes,
            "starts": np.r_[0, np.cumsum(sizes)[:-1]], "states": rng.normal(size=(3, 4))}
    worst = {}
    for label, model in (("A-S1", OrdinaryValueNet(rng, 5)), ("A-S2", DuelingValueNet(rng, 5, 4))):
        _, grads = model.loss_and_grads(data)
        lookup = {(n, p, k): g[k] for n, gl in grads.items() for p, g in enumerate(gl) for k in ("W", "b")}
        error = 0.0
        for key, array in flatten(model.params()):
            flat = array.reshape(-1)
            for i in rng.choice(len(flat), size=min(6, len(flat)), replace=False):
                kept = flat[i]
                flat[i] = kept + 1e-6
                up = model.loss_and_grads(data)[0]
                flat[i] = kept - 1e-6
                down = model.loss_and_grads(data)[0]
                flat[i] = kept
                numeric = (up - down) / 2e-6
                analytic = lookup[key].reshape(-1)[i]
                error = max(error, abs(numeric - analytic) / max(1e-3, abs(numeric) + abs(analytic)))
        worst[label] = error
    return worst


# ------------------------------------------------------------ artifacts ----
def to_json_layers(layers):
    return [{"W": layer["W"].tolist(), "b": layer["b"].tolist()} for layer in layers]


def artifact(model_id, model, norm, best_epoch, seed, manifest):
    base = {"artifact_version": ARTIFACT_VERSION, "model_id": model_id,
            "schema_version": features.SCHEMA_VERSION, "feature_names": list(features.FEATURE_NAMES),
            "active_indices": [int(i) for i in norm["active"]], "mean": norm["mean"].tolist(),
            "scale": norm["scale"].tolist(), "target_mean": norm["target_mean"],
            "target_scale": norm["target_scale"],
            "target": "Team A heuristic option scores (A-HEUR-01), units of heuristic score",
            "training": {"method": "supervised value regression (warm start), not TD/DQN",
                         "seed": seed, "best_epoch": best_epoch, "optimizer": "Adam",
                         "learning_rate": LEARNING_RATE, "l2": L2, "batch_decisions": BATCH_DECISIONS,
                         "hidden": list(HIDDEN), "split_seed": manifest["split_seed"],
                         "teacher_id": manifest["teacher_id"]}}
    if model_id == "A-S1":
        base["layers"] = to_json_layers(model.layers)
    else:
        base.update(state_mean=norm["state_mean"].tolist(), state_scale=norm["state_scale"].tolist(),
                    state_layers=to_json_layers(model.state_layers),
                    advantage_layers=to_json_layers(model.advantage_layers))
        base["training"]["state_hidden"] = list(STATE_HIDDEN)
    return base


def parameter_count(model):
    return int(sum(array.size for _, array in flatten(model.params())))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit A-S1 and A-S2 to heuristic option scores.")
    parser.add_argument("--source", type=Path, required=True,
                        help="Rishitha's collection folder containing training/*.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Folder for the model JSON files")
    parser.add_argument("--results", type=Path, help="Folder for results.csv and training history")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)

    started = time.time()
    check = gradient_check()
    print("Gradient check (max relative error):", {k: f"{v:.2e}" for k, v in check.items()})
    require(all(v < 1e-4 for v in check.values()), "Gradient check failed.")
    manifest, data = load_dataset(args.source)
    norm = fit_normalization(data["train"])
    packed = {split: prepare(data[split], norm) for split in SPLITS}
    print("Active features:", len(norm["active"]), "of", len(features.FEATURE_NAMES),
          "| decisions:", {s: len(packed[s]["sizes"]) for s in SPLITS})
    results, histories = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for model_id in ("A-S1", "A-S2"):
        rng = np.random.default_rng(args.seed)
        model = (OrdinaryValueNet(rng, len(norm["active"])) if model_id == "A-S1"
                 else DuelingValueNet(rng, len(norm["active"]), len(features.STATE_NAMES)))
        best_epoch, history = train_model(model, packed["train"], packed["validation"], norm,
                                          args.seed, args.epochs)
        row = {"model_id": model_id, "parameters": parameter_count(model), "best_epoch": best_epoch,
               "seed": args.seed}
        for split in SPLITS:
            for key, value in metrics(model, packed[split], norm).items():
                row[f"{split}_{key}"] = value
        results.append(row)
        histories += [dict(item, model_id=model_id) for item in history]
        name = "a_s1.json" if model_id == "A-S1" else "a_s2.json"
        (args.output / name).write_text(json.dumps(artifact(model_id, model, norm, best_epoch,
                                                            args.seed, manifest)) + "\n", encoding="utf-8")
        print(model_id, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                         if k.startswith("held_out") or k in ("parameters", "best_epoch")})
    if args.results:
        args.results.mkdir(parents=True, exist_ok=True)
        for filename, rows in (("results.csv", results), ("training_history.csv", histories)):
            with (args.results / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        (args.results / "gradient_check.json").write_text(json.dumps(check, indent=2) + "\n")
    print(f"Done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
