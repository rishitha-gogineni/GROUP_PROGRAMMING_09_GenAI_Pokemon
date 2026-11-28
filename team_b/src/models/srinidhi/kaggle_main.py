"""Kaggle's standalone CABT callback. Pack with deck.csv and model.npz."""

from pathlib import Path
import sys


_policy = None


def _load_policy(configuration):
    locations = [Path("/kaggle_simulations/agent")]
    raw_path = (configuration or {}).get("__raw_path__")
    if raw_path:
        locations.insert(0, Path(raw_path).resolve().parent)
    if "__file__" in globals():
        locations.insert(0, Path(__file__).resolve().parent)
    locations.append(Path.cwd())
    for directory in locations:
        if (directory / "deck.csv").is_file() and (directory / "team9_srinidhi_bc").is_dir():
            break
    else:
        raise FileNotFoundError("Cannot locate the bundled deck.csv and agent code.")

    sys.path.insert(0, str(directory))
    try:
        from team9_srinidhi_bc.agent import Agent, load_weights, read_deck
    finally:
        sys.path.pop(0)

    return Agent(read_deck(directory / "deck.csv"), load_weights(directory / "model.npz"))


def agent(observation, configuration=None):
    global _policy
    if _policy is None:
        _policy = _load_policy(configuration)
    return _policy(observation)
