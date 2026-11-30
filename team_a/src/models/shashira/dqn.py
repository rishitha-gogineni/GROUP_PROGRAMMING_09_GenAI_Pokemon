"""Real DQN and Dueling DQN for Team A (numpy), trained from simulator games.

Unlike train.py (supervised fit to heuristic scores), this module learns from
GAME OUTCOMES with temporal-difference updates:

* epsilon-greedy exploration over the legal options of supported MAIN decisions
  (optionally "heuristic-guided": an exploratory move is the heuristic's move
  with probability `guided`, otherwise uniform over legal options);
* a replay buffer of (s, a, r, s', done) transitions between consecutive
  supported decisions of the same seat;
* a hard-updated target network; the target maximises over the NEXT legal set
  only (invalid actions never enter the max);
* reward: +1 win, -1 loss, 0 draw at the end, plus potential-based shaping from
  the prize lead (Phi = 0.25 * prize lead, policy-invariant).

Dueling DQN: Q = V(s) + A(s,a) - mean over legal A(s,.), as in model_2.py.

Run from the repository root with the official SDK directory as cwd-independent
`--sdk-dir` (it must contain cg/ and deck.csv):
    python -m team_a.src.models.shashira.dqn --arch dqn --sdk-dir <sdk> --out <folder>
"""

import argparse
import collections
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from ... import features, heuristic
from ...heuristic_runner import run_battle
from . import train as sup

HERE = Path(__file__).resolve().parent
GAMMA = 0.97
SHAPING = 0.25
LEARNING_RATE = 5e-4
BATCH = 64
TARGET_SYNC = 250
HUBER = 1.0


# ------------------------------------------------------------ networks ----
class TDNet:
    """Mixin giving the supervised networks a TD loss on chosen-option rows only."""

    def td_loss_and_grads(self, data, rows, targets):
        raise NotImplementedError


class DQNNet(sup.OrdinaryValueNet, TDNet):
    def td_loss_and_grads(self, data, rows, targets):
        acts = sup.forward_layers(self.layers, data["x"])
        q = acts[-1][:, 0]
        error = q[rows] - targets
        loss = float(np.mean(np.where(np.abs(error) <= HUBER, 0.5 * error ** 2,
                                      HUBER * (np.abs(error) - 0.5 * HUBER))))
        dq = np.zeros_like(q)
        dq[rows] = np.clip(error, -HUBER, HUBER) / len(error)
        return loss, {"layers": sup.backward_layers(self.layers, acts, dq[:, None])}


class DuelingDQNNet(sup.DuelingValueNet, TDNet):
    def td_loss_and_grads(self, data, rows, targets):
        s_acts, a_acts, q = self._forward(data)
        sizes, starts = data["sizes"], data["starts"]
        error = q[rows] - targets
        loss = float(np.mean(np.where(np.abs(error) <= HUBER, 0.5 * error ** 2,
                                      HUBER * (np.abs(error) - 0.5 * HUBER))))
        dq = np.zeros_like(q)
        dq[rows] = np.clip(error, -HUBER, HUBER) / len(error)
        group_sum = np.add.reduceat(dq, starts)
        d_adv = (dq - np.repeat(group_sum / sizes, sizes))[:, None]
        return loss, {"state_layers": sup.backward_layers(self.state_layers, s_acts, group_sum[:, None]),
                      "advantage_layers": sup.backward_layers(self.advantage_layers, a_acts, d_adv)}


def build_net(arch, rng, n_active):
    if arch == "dqn":
        return DQNNet(rng, n_active)
    return DuelingDQNNet(rng, n_active, len(features.STATE_NAMES))


def load_norm():
    one = json.loads((HERE / "a_s1.json").read_text(encoding="utf-8"))
    two = json.loads((HERE / "a_s2.json").read_text(encoding="utf-8"))
    return {"active": np.asarray(one["active_indices"]), "mean": np.asarray(one["mean"]),
            "scale": np.asarray(one["scale"]), "state_mean": np.asarray(two["state_mean"]),
            "state_scale": np.asarray(two["state_scale"])}


# ------------------------------------------------------------ one game ----
def prize_lead_seat0(observation):
    players = observation["current"]["players"]
    return (len(players[1]["prize"]) - len(players[0]["prize"])) / 6


def encode(observation, norm):
    options = np.asarray(features.encode_observation(observation)["options"], dtype=np.float64)
    x = (options[:, norm["active"]] - norm["mean"]) / norm["scale"]
    state = np.asarray(list(features.describe_state(observation).values()), dtype=np.float64)
    return x, (state - norm["state_mean"]) / norm["state_scale"]


def q_values(net, x, state):
    data = {"x": x, "states": state[None, :], "sizes": np.asarray([len(x)]), "starts": np.asarray([0])}
    return net.predict(data)


def make_agent(net, norm, rng, epsilon, guided, trajectory):
    """Learner callback. Appends one record per supported decision to `trajectory`."""
    def act(observation):
        if observation.get("select") is None or not features.supports_observation(observation):
            return heuristic.agent(observation)
        x, state = encode(observation, norm)
        count = len(x)
        if rng.random() < epsilon:
            if rng.random() < guided:
                action = heuristic.agent(observation)
                index = action[0] if len(action) == 1 and 0 <= action[0] < count else rng.randrange(count)
            else:
                index = rng.randrange(count)
        else:
            index = int(np.argmax(q_values(net, x, state)))
        if trajectory is not None:
            seat = observation["current"]["yourIndex"]
            lead = prize_lead_seat0(observation)
            trajectory.append({"x": x.astype(np.float32), "s": state.astype(np.float32), "a": index,
                               "phi": SHAPING * (lead if seat == 0 else -lead)})
        return [index]
    return act


def transitions_from(trajectory, terminal):
    """Turn one seat's decisions into (s, a, r, s', done) transitions."""
    out = []
    for position, step in enumerate(trajectory):
        last = position == len(trajectory) - 1
        following = None if last else trajectory[position + 1]
        next_phi = 0.0 if last else following["phi"]
        reward = (terminal if last else 0.0) + GAMMA * next_phi - step["phi"]
        out.append({"x": step["x"], "s": step["s"], "a": step["a"], "r": reward, "done": last,
                    "nx": None if last else following["x"], "ns": None if last else following["s"]})
    return out


def play_training_game(net, norm, rng, epsilon, guided, p_self, seed):
    """Learner vs heuristic (or vs a copy of itself). Returns transitions, outcome."""
    self_play = rng.random() < p_self
    learner_seat = rng.randrange(2)
    trajectories = [[], []]
    agents = [None, None]
    for seat in (0, 1):
        if seat == learner_seat or self_play:
            agents[seat] = make_agent(net, norm, rng, epsilon, guided, trajectories[seat])
        else:
            agents[seat] = heuristic.agent
    record = run_battle(agents, seed=seed, reverse_player=bool(rng.getrandbits(1)))
    if record["status"] != "passed" or not record["finished"]:
        return [], None, record
    result = record["result_code"]
    transitions = []
    for seat in (0, 1):
        if trajectories[seat]:
            terminal = 0.0 if result == 2 else 1.0 if result == seat else -1.0
            transitions += transitions_from(trajectories[seat], terminal)
    outcome = None if self_play else ("win" if result == learner_seat else "draw" if result == 2 else "loss")
    return transitions, outcome, record


def greedy_win_rate(net, norm, seeds, opponent=None):
    """Greedy (epsilon 0) policy vs the heuristic; alternates seats and first player."""
    wins = draws = games = 0
    for index, seed in enumerate(seeds):
        seat = index % 2
        agents = [None, None]
        agents[seat] = make_agent(net, norm, random.Random(0), 0.0, 0.0, None)
        agents[1 - seat] = opponent or heuristic.agent
        record = run_battle(agents, seed=seed, reverse_player=bool((index // 2) % 2))
        if record["status"] != "passed" or not record["finished"]:
            continue
        games += 1
        wins += record["result_code"] == seat
        draws += record["result_code"] == 2
    return wins, draws, games


# ------------------------------------------------------------- batches ----
def pack(blocks):
    """blocks: list of (x, s). Returns packed arrays with group bookkeeping."""
    sizes = np.asarray([len(x) for x, _ in blocks])
    return {"x": np.concatenate([x for x, _ in blocks]).astype(np.float64),
            "states": np.stack([s for _, s in blocks]).astype(np.float64), "sizes": sizes,
            "starts": np.r_[0, np.cumsum(sizes)[:-1]]}


def td_step(net, target, optimizer, buffer, rng):
    chosen = rng.sample(range(len(buffer)), BATCH)
    batch = [buffer[i] for i in chosen]
    data = pack([(t["x"], t["s"]) for t in batch])
    rows = data["starts"] + np.asarray([t["a"] for t in batch])
    targets = np.asarray([t["r"] for t in batch], dtype=np.float64)
    live = [i for i, t in enumerate(batch) if not t["done"]]
    if live:
        following = pack([(batch[i]["nx"], batch[i]["ns"]) for i in live])
        next_q = target.predict(following)
        best = np.maximum.reduceat(next_q, following["starts"])  # max over the NEXT legal set only
        targets[live] += GAMMA * best
    loss, grads = net.td_loss_and_grads(data, rows, targets)
    optimizer.step(net.params(), grads)
    return loss


def sync(target, net):
    sup.restore(target.params(), sup.snapshot(net.params()))


# ----------------------------------------------------------- artifacts ----
def artifact(arch, net, norm, config):
    model_id = config["model_id"]
    base = {"artifact_version": sup.ARTIFACT_VERSION, "model_id": model_id,
            "schema_version": features.SCHEMA_VERSION, "feature_names": list(features.FEATURE_NAMES),
            "active_indices": [int(i) for i in norm["active"]], "mean": norm["mean"].tolist(),
            "scale": norm["scale"].tolist(), "target_mean": 0.0, "target_scale": 1.0,
            "target": "Discounted game return (win +1, loss -1) with prize-lead shaping",
            "training": dict(config, method="DQN: replay buffer, target network, TD(0) on game outcomes")}
    if arch == "dqn":
        base["layers"] = sup.to_json_layers(net.layers)
    else:
        base.update(state_mean=norm["state_mean"].tolist(), state_scale=norm["state_scale"].tolist(),
                    state_layers=sup.to_json_layers(net.state_layers),
                    advantage_layers=sup.to_json_layers(net.advantage_layers))
    return base


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train DQN or Dueling DQN from simulator games.")
    parser.add_argument("--arch", choices=("dqn", "dueling"), required=True)
    parser.add_argument("--sdk-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--games-per-iteration", type=int, default=16)
    parser.add_argument("--updates-per-iteration", type=int, default=40)
    parser.add_argument("--buffer", type=int, default=12000)
    parser.add_argument("--eps-start", type=float, default=0.6)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--guided", type=float, default=0.5)
    parser.add_argument("--p-self", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--target-sync", type=int, default=TARGET_SYNC)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-games", type=int, default=100)
    parser.add_argument("--test-games", type=int, default=200)
    args = parser.parse_args(argv)

    os.chdir(args.sdk_dir)
    sys.path.insert(0, str(args.sdk_dir))
    args.out.mkdir(parents=True, exist_ok=True)
    model_id = args.model_id or ("A-S1-DQN" if args.arch == "dqn" else "A-S2-DQN")
    norm = load_norm()
    rng_np = np.random.default_rng(args.seed)
    rng = random.Random(args.seed)
    net = build_net(args.arch, rng_np, len(norm["active"]))
    target = build_net(args.arch, np.random.default_rng(args.seed + 1), len(norm["active"]))
    sync(target, net)
    optimizer = sup.Adam(net.params(), args.lr, 0.0)
    buffer = collections.deque(maxlen=args.buffer)
    val_seeds = list(range(5000, 5000 + args.val_games))
    test_seeds = list(range(7000, 7000 + args.test_games))
    log, best = [], (-1.0, 0, None)
    updates = games_played = 0
    started = time.time()
    ramp = max(1, int(0.6 * args.iterations))
    for iteration in range(1, args.iterations + 1):
        epsilon = max(args.eps_end, args.eps_start + (args.eps_end - args.eps_start) * (iteration - 1) / ramp)
        outcomes = collections.Counter()
        for _ in range(args.games_per_iteration):
            games_played += 1
            transitions, outcome, record = play_training_game(
                net, norm, rng, epsilon, args.guided, args.p_self, seed=100000 + games_played)
            buffer.extend(transitions)
            if outcome:
                outcomes[outcome] += 1
        losses = []
        if len(buffer) >= 4 * BATCH:
            for _ in range(args.updates_per_iteration):
                losses.append(td_step(net, target, optimizer, buffer, rng))
                updates += 1
                if updates % args.target_sync == 0:
                    sync(target, net)
        row = {"iteration": iteration, "games": games_played, "epsilon": round(epsilon, 3),
               "buffer": len(buffer), "updates": updates,
               "td_loss": round(float(np.mean(losses)), 5) if losses else "",
               "train_wins_vs_heuristic": outcomes["win"],
               "train_games_vs_heuristic": sum(outcomes.values()),
               "val_win_rate": "", "seconds": round(time.time() - started)}
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            wins, draws, games = greedy_win_rate(net, norm, val_seeds)
            rate = wins / games if games else 0.0
            row["val_win_rate"] = round(rate, 4)
            if rate >= best[0]:
                best = (rate, iteration, sup.snapshot(net.params()))
            print(f"[{args.arch}] iter {iteration} eps {epsilon:.2f} buf {len(buffer)} "
                  f"loss {row['td_loss']} val {wins}/{games} ({time.time()-started:.0f}s)", flush=True)
        log.append(row)
        write_csv(args.out / "training_log.csv", log)

    final_state = sup.snapshot(net.params())
    summary = {"model_id": model_id, "arch": args.arch, "config": vars(args) | {"sdk_dir": str(args.sdk_dir),
               "out": str(args.out)}, "best_val_win_rate": best[0], "best_iteration": best[1]}
    for label, state in (("best_validation_checkpoint", best[2]), ("final_checkpoint", final_state)):
        sup.restore(net.params(), state)
        wins, draws, games = greedy_win_rate(net, norm, test_seeds)
        summary[label] = {"test_wins_vs_heuristic": wins, "draws": draws, "games": games,
                          "win_rate": wins / games if games else None}
        print(f"[{args.arch}] {label}: {wins}/{games} vs heuristic", flush=True)
        if label == "best_validation_checkpoint":
            config = {"model_id": model_id, "seed": args.seed, "gamma": GAMMA, "shaping": SHAPING,
                      "learning_rate": args.lr, "batch": BATCH, "target_sync_updates": args.target_sync,
                      "iterations": args.iterations, "games": games_played, "updates": updates,
                      "buffer": args.buffer, "guided": args.guided, "p_self": args.p_self,
                      "best_iteration": best[1], "selected_by": "validation win rate vs heuristic"}
            (args.out / "model.json").write_text(json.dumps(artifact(args.arch, net, norm, config)) + "\n")
    summary["wall_seconds"] = round(time.time() - started)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
