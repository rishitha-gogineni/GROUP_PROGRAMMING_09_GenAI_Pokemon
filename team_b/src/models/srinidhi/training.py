"""Train and compare legal-option behavior-cloning rankers."""

from dataclasses import dataclass
from pathlib import Path
from random import Random
import json
import os

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from .agent import ARCHITECTURES, load_weights
from .features import FEATURE_SCHEMA, FEATURE_SCHEMAS, FEATURE_WIDTH
from .replays import DATA_SOURCES, file_digest


@dataclass(frozen=True)
class Decision:
    episode_id: str
    features: np.ndarray
    choice: int
    feature_schema: str = FEATURE_SCHEMA


def load_dataset(path):
    decisions = []
    sources = set()
    schemas = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line, record in enumerate(stream, start=1):
            row = json.loads(record)
            features = np.asarray(row["features"], dtype=np.float32)
            choice = row["choice"]
            schema = row["feature_schema"]
            if (
                schema not in FEATURE_SCHEMAS or row["source"] not in DATA_SOURCES
                or not isinstance(row["episode_id"], str) or not row["episode_id"]
                or features.ndim != 2 or features.shape[1] != FEATURE_WIDTH or features.shape[0] < 2
                or not np.isfinite(features).all()
                or type(choice) is not int or not 0 <= choice < len(features)
            ):
                raise ValueError(f"Invalid decision record on line {line} of {path}.")
            decisions.append(Decision(row["episode_id"], features, choice, schema))
            sources.add(row["source"])
            schemas.add(schema)
    if len(sources) != 1:
        raise ValueError("Train on one nonempty demonstration source per run.")
    if len(schemas) != 1:
        raise ValueError("Use one feature schema per dataset.")
    return decisions, sources.pop()


def split_by_episode(decisions, seed):
    episode_ids = sorted({row.episode_id for row in decisions})
    if len(episode_ids) < 3:
        raise ValueError("Use at least three labeled episodes for disjoint train, validation, and test splits.")
    Random(seed).shuffle(episode_ids)
    holdout = max(1, int(0.15 * len(episode_ids)))
    train_end = len(episode_ids) - 2 * holdout
    ids = {
        "train": episode_ids[:train_end],
        "validation": episode_ids[train_end:train_end + holdout],
        "test": episode_ids[train_end + holdout:],
    }
    membership = {episode: partition for partition, group in ids.items() for episode in group}
    rows = {partition: [] for partition in ids}
    for decision in decisions:
        rows[membership[decision.episode_id]].append(decision)
    return rows, ids


def collate(batch):
    maximum = max(len(row.features) for row in batch)
    features = torch.zeros((len(batch), maximum, FEATURE_WIDTH), dtype=torch.float32)
    mask = torch.zeros((len(batch), maximum), dtype=torch.bool)
    labels = torch.empty(len(batch), dtype=torch.long)
    for i, row in enumerate(batch):
        count = len(row.features)
        features[i, :count] = torch.from_numpy(row.features)
        mask[i, :count] = True
        labels[i] = row.choice
    return features, mask, labels


def model_for(architecture, hidden_width=64):
    if architecture == "linear":
        return nn.Linear(FEATURE_WIDTH, 1, bias=False)
    if architecture == "mlp":
        return nn.Sequential(
            nn.Linear(FEATURE_WIDTH, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1, bias=False),
        )
    raise ValueError(f"Unknown architecture: {architecture}")


def logits_for(model, features, mask):
    return model(features).squeeze(-1).masked_fill(~mask, float("-inf"))


def evaluate(model, batches, device):
    model.eval()
    count = correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for features, mask, labels in batches:
            features, mask, labels = features.to(device), mask.to(device), labels.to(device)
            scores = logits_for(model, features, mask)
            total_loss += cross_entropy(scores, labels, reduction="sum").item()
            correct += (scores.argmax(dim=1) == labels).sum().item()
            count += len(labels)
    return {"decisions": count, "accuracy": correct / count, "log_loss": total_loss / count}


def evaluate_exported(weights, decisions):
    correct = 0
    total_loss = 0.0
    for row in decisions:
        scores = weights.score_actions(row.features).astype(np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("The exported model returned invalid candidate scores.")
        correct += int(scores.argmax() == row.choice)
        total_loss += float(np.logaddexp.reduce(scores) - scores[row.choice])
    return {
        "decisions": len(decisions), "correct": correct,
        "accuracy": correct / len(decisions), "log_loss": total_loss / len(decisions),
    }


def export_weights(model, architecture, source, path, *, feature_schema=FEATURE_SCHEMA):
    payload = {
        "architecture": architecture,
        "feature_schema": feature_schema,
        "source": source,
    }
    if architecture == "linear":
        payload["output"] = model.weight.detach().cpu().numpy()[0]
    else:
        payload["hidden"] = model[0].weight.detach().cpu().numpy().T
        payload["bias"] = model[0].bias.detach().cpu().numpy()
        payload["output"] = model[2].weight.detach().cpu().numpy()[0]
    with Path(path).open("wb") as stream:
        np.savez_compressed(stream, **payload)


def train(dataset, run_dir, epochs=12, batch_size=96, learning_rate=0.004, seed=266, device_name="auto"):
    if epochs < 1 or batch_size < 1 or not 0 < learning_rate <= 1:
        raise ValueError("Use positive epochs and batch size and a learning rate in (0, 1].")
    examples, source = load_dataset(dataset)
    schema = examples[0].feature_schema
    rows, episode_ids = split_by_episode(examples, seed)
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch on the GPU host.")
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    validation = DataLoader(rows["validation"], batch_size=batch_size, collate_fn=collate)
    test = DataLoader(rows["test"], batch_size=batch_size, collate_fn=collate)
    names = {part: {"episodes": len(ids), "decisions": len(rows[part])} for part, ids in episode_ids.items()}

    summary = {
        "feature_schema": schema,
        "source": source,
        "dataset_sha256": file_digest(dataset),
        "seed": seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "data_split": names,
        "episode_ids": episode_ids,
        "test_references": {
            "first_legal_accuracy": sum(row.choice == 0 for row in rows["test"]) / len(rows["test"]),
            "uniform_expected_accuracy": float(np.mean([1.0 / len(row.features) for row in rows["test"]])),
        },
        "models": {},
    }
    for architecture in ARCHITECTURES:
        torch.manual_seed(seed)
        model = model_for(architecture).to(device)
        loader = DataLoader(
            rows["train"], batch_size=batch_size, shuffle=True, collate_fn=collate,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        best_loss = float("inf")
        best_state = None
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            for features, mask, labels in loader:
                features, mask, labels = features.to(device), mask.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = cross_entropy(logits_for(model, features, mask), labels)
                loss.backward()
                optimizer.step()
            valid_metrics = evaluate(model, validation, device)
            history.append({"epoch": epoch, **valid_metrics})
            if valid_metrics["log_loss"] < best_loss:
                best_loss = valid_metrics["log_loss"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_epoch = epoch

        if best_state is None:
            raise ValueError(f"No finite validation checkpoint for {architecture}.")
        model.load_state_dict(best_state)
        checkpoint = run_dir / f"{architecture}.npz"
        export_weights(model, architecture, source, checkpoint, feature_schema=schema)
        summary["models"][architecture] = {
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": file_digest(checkpoint),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "validation_history": history,
            "test": evaluate(model, test, device),
            "exported_test": evaluate_exported(load_weights(checkpoint), rows["test"]),
        }
    (run_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
