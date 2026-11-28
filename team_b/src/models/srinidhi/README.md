# B-SR1 and B-SR2 replay imitation

Srinidhi Jaya Revanth's B-SR1 linear ranker and B-SR2 MLP learn to score legal actions from recorded player choices. Both use masked cross-entropy and keep every decision from an episode in the same data split. See the [24-replay results](../../../experiments/revanth-24-replay-results.md) for measured move agreement and best-of-three results.

## Reproduce the training run

Run these commands from the repository root in a Python 3.11 or 3.12 virtual environment. The original CPU run used PyTorch 2.14.0.

```sh
python -m pip install -r team_b/src/models/srinidhi/requirements.txt
python -m unittest discover -s team_b/src/models/srinidhi/tests
python -m team_b.src.models.srinidhi smoke --out team_b/outputs/srinidhi-smoke
```

Place only the 24 original episode JSONs in `team_b/data/raw/srinidhi-replays24`. Download them from the [October 19 Playground episode dataset](https://www.kaggle.com/datasets/kaggle/the-pokemon-company-ptcg-ai-battle-challenge-playground-episodes-2026-10-19).

```text
125022509 125022573 125022654 125022669 125022675 125022688
125022690 125022701 125022704 125022743 125022744 125022792
125022825 125022862 125022873 125022952 125022961 125023017
125023086 125023115 125023121 125023125 125023126 125023127
```

```sh
python -m team_b.src.models.srinidhi extract team_b/data/raw/srinidhi-replays24 \
  --source kaggle-replay \
  --source-ref https://www.kaggle.com/datasets/kaggle/the-pokemon-company-ptcg-ai-battle-challenge-playground-episodes-2026-10-19 \
  --out team_b/data/processed/srinidhi-decisions.jsonl
python -m team_b.src.models.srinidhi train \
  --dataset team_b/data/processed/srinidhi-decisions.jsonl \
  --epochs 12 --batch-size 96 --learning-rate 0.004 --seed 268 --device cpu \
  --out team_b/outputs/srinidhi-replays24
```

The original extraction produced 7,919 decisions under schema `cabt-bc-v2`. The training output contains `linear.npz`, `mlp.npz`, and `training_metrics.json`, including the episode split and held-out metrics. Local dependencies and hardware can affect the resulting weights.

## Evaluate and package

Use the official sample deck at `team_b/data/raw/deck_sample.csv` as described in the [Team B setup](../../../README.md). The standalone evaluator below uses the Kaggle environment and its starter policy. The reported benchmark used Team B's native runner and heuristic-v1 instead, with the sample deck on both sides and policy seeds 7 and 8.

```sh
python -m pip install -r team_b/src/models/srinidhi/requirements-sim.txt
python -m team_b.src.models.srinidhi evaluate \
  --deck team_b/data/raw/deck_sample.csv --opponent starter --matches 12 \
  --candidate team_b/outputs/srinidhi-replays24/linear.npz \
  --candidate team_b/outputs/srinidhi-replays24/mlp.npz \
  --out team_b/outputs/srinidhi-replays24/matches.json
python -m team_b.src.models.srinidhi pack \
  --deck team_b/data/raw/deck_sample.csv \
  --checkpoint team_b/outputs/srinidhi-replays24/linear.npz \
  --out team_b/outputs/srinidhi-replays24/B-SR1.tar.gz
python -m team_b.src.models.srinidhi pack \
  --deck team_b/data/raw/deck_sample.csv \
  --checkpoint team_b/outputs/srinidhi-replays24/mlp.npz \
  --out team_b/outputs/srinidhi-replays24/B-SR2.tar.gz
```

The packager copies `kaggle_main.py` to `main.py` inside the archive and runs a callback preflight. The archived Python files for the original B-SR1 and B-SR2 uploads match this source. Each original archive has its own SHA-256 and Kaggle submission ID. Rebuilt tar archives can have different hashes due to archive metadata and model retraining.
