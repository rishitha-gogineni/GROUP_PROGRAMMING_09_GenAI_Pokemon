"""Chelsi's encoders and policy wrapper for B-C1 / B-C2 (schema chelsi-v1).

Both models score the options of one decision through the team contract
`model.score_options(state, options)`:

- **Option vector** (59 numbers): Sadaf's `encode_option` (sadaf-v1), reused so
  B-C1/B-C2 and B-SA1/B-SA2 see the same option information.
- **B-C1 state vector** (12 numbers): which decision-context group this is plus
  four board flags. The linear model crosses these with the option vector
  (see model_1.make_row); a state term on its own would add the same constant
  to every option and could never change the ranking.
- **B-C2 state vector** (68 numbers): Sadaf's full `encode_state`. The MLP
  learns its own state-option interactions from the concatenated 127 numbers.

Only information visible to the acting player is used. Targets are Chelsi's
`teacher_option_scores` (heuristic-v1 preferences, not true action values).
"""

from __future__ import annotations

import random

from ... import baseline as B
from ...adapter import top_k
from ..sadaf import pipeline as SP

SCHEMA_VERSION = "chelsi-v1"

# Context groups: the heuristic treats these families of SelectContext differently,
# so the linear scorer gets one weight vector per family.
GROUPS = ["main", "harm_target", "heal", "switch", "minimise", "attach", "setup_active", "gain"]
FLAGS = ["bench_empty", "bench_full", "stalled", "active_low_hp"]
STATE_C1_SIZE = len(GROUPS) + len(FLAGS)

# Layout of SP.encode_option: 17 option-type one-hot, then card_vector
# (1 unknown flag, 7 card-type one-hot, ...), then 10 option numbers.
N_OPTION_TYPES = SP.N_OPTION_TYPES
CARD_TYPE_SLICE = slice(N_OPTION_TYPES + 1, N_OPTION_TYPES + 1 + 7)


def context_group(context: int) -> int:
    if context == B.CTX_MAIN:
        return 0
    if context in B.HARMFUL_TARGET_CONTEXTS:
        return 1
    if context in (B.CTX_HEAL, B.CTX_REMOVE_DAMAGE_COUNTER):
        return 2
    if context in (B.CTX_SWITCH, B.CTX_TO_ACTIVE):
        return 3
    if context in B.MINIMISE_CONTEXTS:
        return 4
    if context in (B.CTX_ATTACH_FROM, B.CTX_ATTACH_TO):
        return 5
    if context == B.CTX_SETUP_ACTIVE:
        return 6
    return 7


def encode_state_c1(obs: dict) -> list[float]:
    """Context-group one-hot + four public board flags (acting player's view)."""
    cur = obs["current"]
    me = cur["yourIndex"]
    mine = cur["players"][me]
    bench = mine.get("bench") or []
    active = B._active(mine)
    group = [0.0] * len(GROUPS)
    group[context_group(obs["select"]["context"])] = 1.0
    return group + [
        float(not bench),
        float(len(bench) >= mine.get("benchMax", 5)),
        float(cur.get("turnActionCount", 0) > 40),
        float(bool(active) and active.get("hp", 0) <= 30 and bool(bench)),
    ]


def sadaf_state(obs: dict) -> list[float]:
    """B-C2 state vector: Sadaf's sadaf-v1 encode_state (68 numbers)."""
    return SP.encode_state(obs)


def encode_options(obs: dict) -> list[list[float]]:
    return [SP.encode_option(obs, opt) for opt in obs["select"]["option"]]


# ----------------------------------------------------------------- data

def collect(n_games: int, deck: list[int], seed: int = 0) -> list[dict]:
    """Heuristic-vs-random games (same recipe as Sadaf's), every decision of both
    players. Returns one dict per decision with both state encodings, the option
    vectors, the teacher scores and the game id."""
    from ... import simulator  # training only; not needed inside the agent

    rng = random.Random(seed)
    decisions: list[dict] = []
    game = {"id": 0}

    def recorder(obs, _response):
        decisions.append({
            "game": game["id"],
            "state_c1": encode_state_c1(obs),
            "state_c2": SP.encode_state(obs),
            "options": encode_options(obs),
            "targets": B.teacher_option_scores(obs),
        })

    rand = lambda obs: B.random_response(obs, rng)  # noqa: E731
    for g in range(n_games):
        game["id"] = g
        a, b = (B.heuristic_response, rand) if g % 2 == 0 else (rand, B.heuristic_response)
        simulator.play_game(a, b, deck, deck, recorder=recorder)
    return decisions


def split_by_game(decisions: list[dict], seed: int = 0, val: float = 0.15, test: float = 0.15):
    """Decision lists for train/val/test, each complete game in exactly one split."""
    games = sorted({d["game"] for d in decisions})
    if len(games) < 3:
        raise ValueError("need at least 3 games to make train/val/test splits")
    random.Random(seed).shuffle(games)
    n_val, n_test = max(1, int(len(games) * val)), max(1, int(len(games) * test))
    val_g, test_g = set(games[:n_val]), set(games[n_val:n_val + n_test])
    out = {"train": [], "val": [], "test": []}
    for d in decisions:
        out["val" if d["game"] in val_g else "test" if d["game"] in test_g else "train"].append(d)
    return out


# ----------------------------------------------------------------- metrics + policy

def offline_metrics(model, decisions: list[dict], state_key: str) -> dict:
    """MSE against teacher scores and top-1 agreement (model's best option has the
    teacher's best score). Diagnostics only: agreement is not playing strength."""
    sq, n, hits = 0.0, 0, 0
    for d in decisions:
        pred = model.score_options(d[state_key], d["options"])
        sq += sum((p - t) ** 2 for p, t in zip(pred, d["targets"]))
        n += len(pred)
        best = max(range(len(pred)), key=lambda i: (pred[i], -i))
        hits += d["targets"][best] == max(d["targets"])
    return {"decisions": len(decisions), "option_rows": n,
            "mse": round(sq / n, 4) if n else None,
            "top1_agreement": round(hits / len(decisions), 4) if decisions else None}


def make_policy(model, state_encoder):
    """obs -> legal option indices. The model ranks the options; how many to pick
    follows heuristic-v1's rule (B._selection_count), so only the ranking is learned."""
    def policy(obs: dict) -> list[int]:
        scores = model.score_options(state_encoder(obs), encode_options(obs))
        return top_k(scores, B._selection_count(obs))
    return policy
