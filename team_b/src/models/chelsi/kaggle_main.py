"""Kaggle entry point for Chelsi's agents (B-C1 linear scorer / B-C2 small MLP).

Built by `python3 -m team_b.src.models.chelsi.package --model linear|mlp`, which
reuses Chelsi's packager (deck.csv, cg/, teamb/) and adds chelsi_model.json.

Safety: if the weight file cannot be loaded, the agent plays Team B's frozen
heuristic-v1 baseline instead; safe_agent() also replaces any illegal move
with a legal one, so the agent can never submit an invalid action.
"""

import json
import os
import sys


def _agent_dirs():
    dirs = []
    if "__file__" in globals():  # the simulator may exec this file without __file__
        dirs.append(os.path.dirname(os.path.abspath(__file__)))
    dirs += [os.getcwd(), "/kaggle_simulations/agent"]
    return [d for d in dirs if os.path.exists(os.path.join(d, "deck.csv"))]


_AGENT_DIR = _agent_dirs()[0]
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

from teamb.adapter import read_deck, safe_agent  # noqa: E402  (created by the packager)
from teamb.baseline import baseline_response  # noqa: E402

try:
    from teamb.models.chelsi import features as _F  # noqa: E402

    _path = os.path.join(_AGENT_DIR, "chelsi_model.json")
    with open(_path) as _f:
        _kind = json.load(_f)["kind"]
    if _kind == "linear":
        from teamb.models.chelsi.model_1 import Model as _Model  # noqa: E402
        _encoder = _F.encode_state_c1
    else:
        from teamb.models.chelsi.model_2 import Model as _Model  # noqa: E402
        _encoder = _F.sadaf_state
    _inner = _F.make_policy(_Model.load(_path), _encoder)
except Exception:  # never fail to start: fall back to the frozen baseline
    _inner = baseline_response

_POLICY = safe_agent(_inner, read_deck(os.path.join(_AGENT_DIR, "deck.csv")))


def agent(obs_dict: dict) -> list[int]:
    """Entry point; kept as the last function defined in this file."""
    return _POLICY(obs_dict)
