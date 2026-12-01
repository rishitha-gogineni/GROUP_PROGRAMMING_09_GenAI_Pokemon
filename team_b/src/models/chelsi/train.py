"""Train + evaluate Chelsi's models (B-C1 linear scorer, B-C2 small MLP).

Run from the repository root (needs the engine in team_b/data/raw and numpy):
    python3 -m team_b.src.models.chelsi.train --model both --games 300 --matches 50 --record

Steps: collect heuristic-vs-random games once -> split by whole game 70/15/15 ->
fit each model on the training games (B-C1 picks its L2 strength on validation;
B-C2 early-stops on validation) -> offline metrics -> save weights JSON ->
reload the saved file and play BO3 matches vs heuristic-v1, random and first ->
write run_settings.json, training_metrics.json and an evaluation JSON per model.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

from team_b.src import baseline as B
from team_b.src import simulator
from team_b.src.adapter import read_deck, safe_agent
from team_b.src.evaluation import outcomes_from_series, summarize_matches, write_experiment
from team_b.src.models.chelsi import features as F
from team_b.src.models.chelsi import model_1, model_2
from team_b.scripts.evaluate import deck_hash as team_deck_hash

TEAM_B = Path(__file__).resolve().parents[3]
DECK = TEAM_B / "data" / "raw" / "deck_sample.csv"
WEIGHTS = Path(__file__).resolve().parent / "weights"
EVIDENCE = TEAM_B / "experiments" / "chelsi"
MEMBER = "Chelsi Shulamit Elthuri"
OPPONENTS = {"baseline": B.baseline_response, "random": B.random_response, "first": B.first_response}
L2_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

SPECS = {
    "linear": {"module": model_1, "state_key": "state_c1", "encoder": F.encode_state_c1},
    "mlp": {"module": model_2, "state_key": "state_c2", "encoder": F.sadaf_state},
}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def build_xy(module, decisions: list[dict], state_key: str):
    import numpy as np

    n = sum(len(d["options"]) for d in decisions)
    first = decisions[0]
    width = len(module.make_row(first[state_key], first["options"][0]))
    X, y, i = np.empty((n, width)), np.empty(n), 0
    for d in decisions:
        for opt, t in zip(d["options"], d["targets"]):
            X[i], y[i] = module.make_row(d[state_key], opt), t
            i += 1
    return X, y


def fit(kind: str, split: dict, seed: int):
    spec = SPECS[kind]
    module, key = spec["module"], spec["state_key"]
    Xtr, ytr = build_xy(module, split["train"], key)
    t0 = time.time()
    search = []
    if kind == "linear":
        best = None
        for l2 in L2_GRID:
            m = module.Model(l2=l2).fit(Xtr, ytr)
            val = F.offline_metrics(m, split["val"], key)
            search.append({"l2": l2, **{f"val_{k}": v for k, v in val.items() if k in ("mse", "top1_agreement")}})
            if best is None or val["mse"] < best[0]:
                best = (val["mse"], m)
        model = best[1]
    else:
        Xva, yva = build_xy(module, split["val"], key)
        model = module.Model(seed=seed).fit(Xtr, ytr, Xva, yva)
    return model, round(time.time() - t0, 2), search


def evaluate(policy_model, kind: str, deck, matches: int, seed: int) -> dict:
    results = {}
    for name, opponent in OPPONENTS.items():
        agent = safe_agent(F.make_policy(policy_model, SPECS[kind]["encoder"]), deck)
        t0 = time.time()
        summary = simulator.run_series(agent, opponent, deck, deck, matches=matches, seed=seed)
        outcomes = outcomes_from_series(summary)
        stats = summarize_matches(outcomes)
        results[name] = {
            "wins": stats["wins"], "losses": stats["losses"], "draws": stats["draws"],
            "errors": stats["crashes"], "completed": stats["matches"],
            "win_rate": stats["win_rate"], "wilson95": [stats["interval_lower"], stats["interval_upper"]],
            "games": summary["games"], "aborted_games": summary["aborted_games"],
            "invalid_responses": summary["invalid_responses_a"],
            "fallbacks": agent.stats["fallbacks"], "fallback_errors": agent.stats["errors"],
            "decisions": agent.stats["decisions"],
            "mean_decision_ms": round(summary["mean_decision_ms_a"], 4),
            "seconds": round(time.time() - t0, 1), "outcomes": outcomes,
        }
        r = results[name]
        print(f"  [vs {name}] W-L-D {r['wins']}-{r['losses']}-{r['draws']} (errors {r['errors']})  "
              f"win {r['win_rate']:.1%}  95% CI {r['wilson95']}  {r['mean_decision_ms']} ms/decision  "
              f"fallbacks {r['fallbacks']}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["linear", "mlp", "both"], default="both")
    ap.add_argument("--games", type=int, default=300, help="training games to record")
    ap.add_argument("--matches", type=int, default=50, help="BO3 matches per opponent")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", action="store_true", help="append rows to results.csv")
    args = ap.parse_args()
    kinds = ["linear", "mlp"] if args.model == "both" else [args.model]

    deck = read_deck(DECK)
    deck_hash = team_deck_hash(deck)  # same hash of the card list as scripts/evaluate.py
    t0 = time.time()
    decisions = F.collect(args.games, deck, seed=args.seed)
    split = F.split_by_game(decisions, seed=args.seed)
    collect_seconds = round(time.time() - t0, 1)
    sizes = {k: {"games": len({d["game"] for d in v}), "decisions": len(v),
                 "option_rows": sum(len(d["options"]) for d in v)} for k, v in split.items()}
    print(f"[data] {args.games} games, {len(decisions)} decisions {sizes}  {collect_seconds}s")

    import numpy

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for kind in kinds:
        module = SPECS[kind]["module"]
        model_id, key = module.MODEL_ID, SPECS[kind]["state_key"]
        print(f"[{model_id}] fitting {module.ARCHITECTURE}")
        model, fit_seconds, search = fit(kind, split, args.seed)

        WEIGHTS.mkdir(parents=True, exist_ok=True)
        weights = WEIGHTS / f"{model_id}.json"
        model.save(weights)
        artifact_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
        deployed = module.Model.load(weights)  # evaluate exactly what gets packaged
        offline = {k: F.offline_metrics(deployed, split[k], key) for k in ("train", "val", "test")}
        print(f"  [fit] {fit_seconds}s  val MSE {offline['val']['mse']}  test MSE {offline['test']['mse']}  "
              f"test top-1 agreement {offline['test']['top1_agreement']:.1%}")

        results = evaluate(deployed, kind, deck, args.matches, args.seed)
        experiment_id = f"B-{stamp}-{model_id}"
        out_dir = EVIDENCE / model_id
        out_dir.mkdir(parents=True, exist_ok=True)
        run_settings = {
            "experiment_id": experiment_id, "model_id": model_id, "architecture": module.ARCHITECTURE,
            "member": MEMBER, "commit": git_commit(), "schema_version": F.SCHEMA_VERSION,
            "option_features": "sadaf-v1 encode_option (59)",
            "state_features": ("chelsi-v1 context group + flags (12), crossed with option"
                               if kind == "linear" else "sadaf-v1 encode_state (68)"),
            "target": "teacher_option_scores (heuristic-v1)", "objective": "regression (MSE)",
            "data": {"source": "heuristic-v1 vs random self-play, both players' decisions",
                     "games": args.games, "split": "by whole game 70/15/15", "split_seed": args.seed,
                     "sizes": sizes, "deck": "deck_sample.csv both sides", "deck_hash": deck_hash},
            "model": deployed.describe() if kind == "linear" else model.describe(),
            "evaluation": {"unit": "best_of_three_match", "seat_protocol": "alternating",
                           "matches_per_opponent": args.matches, "opponents": list(OPPONENTS),
                           "seed": args.seed, "engine_seeded": False},
            "environment": {"python": platform.python_version(), "numpy": numpy.__version__,
                            "platform": platform.platform()},
            "command": f"python3 -m team_b.src.models.chelsi.train --model {args.model} --games {args.games} "
                       f"--matches {args.matches} --seed {args.seed}",
            "weights": f"team_b/src/models/chelsi/weights/{model_id}.json",
            "artifact_hash": f"sha256:{artifact_hash}",
        }
        metrics = {"experiment_id": experiment_id, "fit_seconds": fit_seconds,
                   "collect_seconds": collect_seconds, "offline": offline,
                   "l2_search": search, "history": getattr(model, "history", [])}
        evaluation = {"experiment_id": experiment_id, "model_id": model_id,
                      "artifact_hash": f"sha256:{artifact_hash}", "results": results}
        for name, payload in (("run_settings", run_settings), ("training_metrics", metrics),
                              ("evaluation", evaluation)):
            (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"  [saved] {out_dir.relative_to(TEAM_B.parent)}/ and {weights.relative_to(TEAM_B.parent)}")

        if args.record:
            for name, r in results.items():
                write_experiment({
                    "date": dt.date.today().isoformat(), "team": "B", "member": MEMBER,
                    "experiment_id": f"{experiment_id}-vs-{name}", "model_id": model_id,
                    "architecture": module.ARCHITECTURE, "commit": run_settings["commit"],
                    "artifact_hash": artifact_hash[:12], "schema_version": F.SCHEMA_VERSION,
                    "target": "teacher_option_scores", "objective": "regression (MSE)",
                    "training_seed": args.seed, "training_rows_or_episodes": f"{args.games} games",
                    "evaluation_config": json.dumps({"opponent": name, "matches": args.matches,
                                                     "unit": "best_of_three_match", "seats": "alternating",
                                                     "deck_hash": deck_hash, "engine_seeded": False},
                                                    separators=(",", ":")),
                    **summarize_matches(r["outcomes"]),
                    "invalid_responses": r["invalid_responses"],
                    "mean_decision_ms": r["mean_decision_ms"],
                    "fallback_fraction": round(r["fallbacks"] / r["decisions"], 4) if r["decisions"] else 0.0,
                    "status": "measured_local",
                    "notes": f"vs {name}; evidence experiments/chelsi/{model_id}/evaluation.json",
                })
            print("  [recorded] rows appended to team_b/experiments/results.csv")


if __name__ == "__main__":
    main()
