"""Run CABT matches, record own-team demonstrations, and compare agents."""

from copy import copy
from dataclasses import dataclass, field
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from random import Random
from time import perf_counter_ns
from uuid import uuid4
import csv
import json
import random
import runpy
import sys

from .agent import Agent, load_weights, read_deck
from .features import read_menu, valid_choice
from .replays import file_digest


@dataclass
class Decisions:
    milliseconds: list = field(default_factory=list)
    invalid: int = 0
    exceptions: int = 0


def make_environment():
    try:
        from kaggle_environments import make
    except ImportError as error:
        raise RuntimeError(
            "Install the pinned kaggle-environments package in a CABT-compatible Python environment. "
            "The CPU smoke run can proceed without the simulator."
        ) from error
    try:
        return make("cabt", configuration={"version": 2, "bo": 3})
    except (KeyError, OSError, ValueError) as error:
        raise RuntimeError(f"Couldn't initialize CABT v2: {error}") from error


def policy_for(specification, deck):
    if specification in ("starter", "first"):
        return Agent(deck, reference=specification)
    path = Path(specification).resolve()
    if path.suffix == ".npz":
        weights = load_weights(path)
        if weights.source == "smoke":
            raise ValueError("Use weights trained on actual replays or own-team demonstrations for CABT evaluation.")
        return Agent(deck, weights)
    if path.suffix != ".py":
        raise ValueError(f"Use starter, first, a model .npz, or a trusted local agent .py: {specification}")

    # A trusted team agent can import modules next to its entry point.
    sys.path.insert(0, str(path.parent))
    try:
        callback = runpy.run_path(str(path))["agent"]
    finally:
        sys.path.pop(0)
    parameters = signature(callback)
    try:
        parameters.bind({}, {})
    except TypeError:
        parameters.bind({})

        def adapter(observation, configuration):
            return callback(observation)
    else:
        def adapter(observation, configuration):
            agent_configuration = copy(configuration)
            agent_configuration["__raw_path__"] = str(path)
            return callback(observation, agent_configuration)
    return adapter


def tracked_policy(policy, deck, tracking):
    def callback(observation, configuration):
        menu = read_menu(observation)
        if menu is None:
            return list(deck) if observation.get("current") is None else []
        start = perf_counter_ns()
        try:
            action = policy(observation) if isinstance(policy, Agent) else policy(observation, configuration)
        except Exception:
            tracking.exceptions += 1
            raise
        finally:
            tracking.milliseconds.append((perf_counter_ns() - start) / 1_000_000)
        if isinstance(action, dict):
            action = action.get("action")
        if not valid_choice(menu, action):
            tracking.invalid += 1
            raise ValueError("Agent chose indices outside the current CABT legal menu.")
        return action
    return callback


def play_match(deck, policy, opponent_deck, opponent, seat=0, policy_seed=266):
    policies = [policy, opponent] if seat == 0 else [opponent, policy]
    decks = [deck, opponent_deck] if seat == 0 else [opponent_deck, deck]
    timings = [Decisions(), Decisions()]
    random.seed(policy_seed)
    environment = make_environment()
    steps = environment.run([tracked_policy(a, d, t) for a, d, t in zip(policies, decks, timings)])
    if not steps or len(steps[-1]) != 2:
        raise RuntimeError("CABT returned no completed episode state.")
    final = [dict(entry) for entry in steps[-1]]
    other = 1 - seat
    statuses = [final[seat].get("status"), final[other].get("status")]
    rewards = (final[seat].get("reward"), final[other].get("reward"))
    outcomes = {(1, -1): "win", (-1, 1): "loss", (0, 0): "draw"}
    valid = statuses == ["DONE", "DONE"] and rewards in outcomes
    audit = timings[seat]
    result = {
        "seat": seat,
        "policy_seed": policy_seed,
        "outcome": outcomes[rewards] if valid else "failed",
        "status": statuses[0],
        "opponent_status": statuses[1],
        "decisions": len(audit.milliseconds),
        "mean_decision_ms": sum(audit.milliseconds) / len(audit.milliseconds) if audit.milliseconds else None,
        "max_decision_ms": max(audit.milliseconds, default=None),
        "invalid_outputs_observed": audit.invalid,
        "callback_errors_observed": audit.exceptions,
        "model_decisions": getattr(policy, "model_decisions", 0),
        "fallback_decisions": getattr(policy, "fallback_decisions", 0),
        "model_errors": getattr(policy, "model_errors", 0),
    }
    return result, steps


def replay_steps(steps):
    for frame in steps:
        tracked = []
        for state in frame:
            observation = state.get("observation", {})
            status = state.get("status")
            visible = {key: observation.get(key) for key in ("current", "select")} if status == "ACTIVE" else {}
            tracked.append({
                "status": status,
                "action": state.get("action"),
                "observation": visible,
            })
        yield tracked


def collect(deck_path, output, matches, demonstrator="starter", opponent="first", seed=266):
    if matches < 1:
        raise ValueError("Request at least one match.")
    deck = read_deck(deck_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = []
    written = []
    for match in range(matches):
        result, steps = play_match(
            deck, policy_for(demonstrator, deck), deck, policy_for(opponent, deck),
            policy_seed=seed + match,
        )
        report.append(result)
        if result["outcome"] == "failed":
            continue
        episode_id = f"team-b-{uuid4().hex}"
        episode = {
            "name": "cabt",
            "configuration": {"version": 2, "bo": 3},
            "info": {
                "EpisodeId": episode_id,
                "bc_data_source": "team-b-demonstration",
                "demonstrator": demonstrator,
                "demonstrator_seat": 0,
                "opponent_policy": opponent,
                "deck_sha256": file_digest(deck_path),
            },
            "steps": list(replay_steps(steps)),
        }
        path = output / (episode_id + ".json")
        path.write_text(json.dumps(episode, separators=(",", ":")), encoding="utf-8")
        written.append(path.name)
    manifest = {"demonstrator": demonstrator, "opponent": opponent, "episodes": written, "matches": report}
    (output / "collection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not written:
        raise RuntimeError(f"No usable demonstrations. Inspect {output / 'collection_manifest.json'}.")
    return manifest


def compare(deck_path, opponent_deck_path, candidates, opponent, matches, seed, output):
    if matches < 1 or not candidates:
        raise ValueError("Provide at least one candidate and one match per candidate.")
    deck = read_deck(deck_path)
    rival = read_deck(opponent_deck_path)
    starting_seat = Random(seed).randrange(2)
    rows = []
    summaries = []
    for spec in candidates:
        candidate_rows = []
        for match in range(matches):
            result, _ = play_match(
                deck, policy_for(spec, deck), rival, policy_for(opponent, rival),
                seat=(starting_seat + match) % 2, policy_seed=seed + match,
            )
            candidate_rows.append({"candidate": spec, "match": match + 1, **result})
        rows.extend(candidate_rows)
        wins = sum(row["outcome"] == "win" for row in candidate_rows)
        losses = sum(row["outcome"] == "loss" for row in candidate_rows)
        draws = sum(row["outcome"] == "draw" for row in candidate_rows)
        completed = wins + losses + draws
        decisions = sum(row["decisions"] for row in candidate_rows)
        model_decisions = sum(row["model_decisions"] for row in candidate_rows)
        fallback_decisions = sum(row["fallback_decisions"] for row in candidate_rows)
        summaries.append({
            "candidate": spec,
            "candidate_sha256": file_digest(spec) if Path(spec).is_file() else None,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "failed": matches - completed,
            "win_rate_on_completed": wins / completed if completed else None,
            "invalid_outputs_observed": sum(row["invalid_outputs_observed"] for row in candidate_rows),
            "callback_errors_observed": sum(row["callback_errors_observed"] for row in candidate_rows),
            "model_errors": sum(row["model_errors"] for row in candidate_rows),
            "mean_decision_ms": (
                sum((row["mean_decision_ms"] or 0) * row["decisions"] for row in candidate_rows) / decisions
                if decisions else None
            ),
            "model_decisions": model_decisions,
            "fallback_decisions": fallback_decisions,
            "fallback_fraction": fallback_decisions / (model_decisions + fallback_decisions)
            if model_decisions + fallback_decisions else None,
        })

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "environment": "cabt",
        "package_version": version("kaggle-environments"),
        "engine_version": 2,
        "best_of": 3,
        "matches_per_candidate": matches,
        "policy_seed": seed,
        "engine_seed": None,
        "candidate_deck_sha256": file_digest(deck_path),
        "opponent_deck_sha256": file_digest(opponent_deck_path),
        "opponent": opponent,
        "opponent_sha256": file_digest(opponent) if Path(opponent).is_file() else None,
        "candidates": summaries,
    }
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if any(item["failed"] for item in summaries):
        print("At least one match failed. Investigate the status and error counts before using the win-rate comparison.")
    return summary
