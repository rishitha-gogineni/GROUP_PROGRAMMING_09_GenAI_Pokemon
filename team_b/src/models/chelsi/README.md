# Chelsi Shulamit Elthuri (Team B, GROUP_PROGRAMMING_09_b)

**Primary responsibility:** Team B simulator, card data, heuristic baseline, packages and uploads.

**Status (30 Nov 2026):** B-C1 and B-C2 are trained and evaluated locally (Colab run
`B-20261201-004911`, commit `4e8f0d6`). Both were uploaded to Kaggle on 30 Nov 2026 (B-C1 submission
59183074, B-C2 submission 59183145) and passed validation (Complete, initial rating 600.0).

| ID | Architecture | vs heuristic-v1 (50 BO3) | vs random (50 BO3) | vs first (50 BO3) | ms / decision |
| --- | --- | --- | --- | --- | --- |
| B-BASE | Rule-based heuristic scorer (`heuristic-v1`) | n/a | 197–3 of 200 | 103–97 of 200 | 0.008 |
| B-C1 | Linear contextual scorer (668 features, L2 0.01) | 23–27, 46% (95% CI 33–60%) | 50–0 | 22–28, 44% (31–58%) | 0.45 |
| B-C2 | Small MLP (127→64→32→1, 10,305 parameters) | 27–23, 54% (95% CI 40–67%) | 49–1 | 29–21, 58% (44–71%) | 3.6–3.9 |

All runs had 0 invalid responses, 0 fallbacks and 0 aborted games. The engine shuffles are not
seedable, so reruns differ by a few matches.

| Offline (held-out test games) | MSE vs teacher | Top-1 agreement with teacher |
| --- | --- | --- |
| B-C1 | 59.4 | 88.5% |
| B-C2 | 14.5 | 95.4% |

> **Commit note:** Training and packaging ran at commit 4e8f0d6. That commit's message was later reworded on this branch, so it now appears as 0ee1cf8. The files are identical: both have git tree e46df228f3e04c4db56747f51d5d1018ad952a57.
> Check with `git rev-parse 0ee1cf8^{tree}`.

### Group 9 common evaluation (30 Nov 2026)

Team notebook `team_b/notebooks/06_Common_Agent_Evaluation.ipynb`, fresh Colab CPU session per
agent, 40 BO3 matches against each of three reference policies. Both runs are complete and valid
(0 invalid responses, 0 engine rejections) under the same protocol as B-SA1/B-SA2 (`b5071f21…`).
Each archive hash matches the uploaded Kaggle archive.

| ID | sample_random | first_options | last_options | Mean match score | ms / decision |
| --- | --- | --- | --- | --- | --- |
| B-C1 | 39–1 (95% CI 87.1–99.6%) | 23–17 (42.2–71.5%) | 40–0 (91.2–100%) | 0.850 | 0.43–0.57 |
| B-C2 | 40–0 (91.2–100%) | 21–19 (37.5–67.1%) | 40–0 (91.2–100%) | 0.842 | 3.3–4.0 |

For comparison, Sadaf's runs under the same protocol scored 0.842 (B-SA1) and 0.858 (B-SA2). All
four learners are within two matches of each other out of 120, and every interval overlaps, so
they are tied on this benchmark. `first_options` is the hardest reference for all of them.

**Findings:**
- The MLP fits the teacher far better than the linear model (MSE 14.5 vs 59.4) and plays at least
  as well. Neither result separates from heuristic-v1, since both intervals include 50%. That is
  expected when imitating the teacher's own scores.
- B-C1's L2 strength barely mattered (val MSE 71.57–71.82 for 0.01–10). The linear model is limited
  by its features, not by overfitting.
- B-C2's best validation epoch was 56 of the 60-epoch budget, so a longer run may still improve it.
- B-C2 is about 8× slower per decision than B-C1 but still far inside Kaggle's limits (worst
  smoke-test decision 60 ms).

Evidence: `team_b/experiments/chelsi/B-C1|B-C2/` (run settings, training metrics with per-epoch
history and L2 search, per-match outcomes), rows in `team_b/experiments/results.csv`, executed
notebook `team_b/notebooks/chelsi/B-C_training_colab_executed.ipynb`; common evaluation in
`<MODEL_ID>_comparison_summary.csv/.json` and `notebooks/chelsi/06_Common_Agent_Evaluation_<MODEL_ID>_executed.ipynb`.

## Approach

Both models regress Chelsi's `teacher_option_scores` (heuristic-v1 preferences, **not** true
action values) with MSE and plug into the team contract `score_options(state, options)`. The
model ranks the legal options. How many options to pick follows heuristic-v1's rule
(`baseline._selection_count`), so only the ranking is learned. `safe_agent` replaces any illegal
output with a legal one.

- **Data:** 300 heuristic-vs-random games with every decision from both players. The split is
  by **whole game**, 70/15/15. This is the same recipe as B-SA1/B-SA2, so the four learners can
  be compared directly.
- **Option features:** Sadaf's `encode_option` (sadaf-v1, 59 numbers), shared with B-SA1/B-SA2.
- **B-C1 (linear):** the state is a decision-context group one-hot (8) plus 4 board flags (bench
  empty, bench full, stalled turn, low-HP active). `model_1.make_row` **crosses** state with
  option: group × option features, plus option-type × card-type and option-type × flags in the
  main-turn context. That gives 668 features. A state-only term would add the same constant to
  every option and could never change the ranking. Ridge regression is solved in closed form,
  with L2 ∈ {0.01, 0.1, 1, 10, 100} chosen on validation MSE.
- **B-C2 (MLP):** input is Sadaf's `encode_state` (68) plus `encode_option` (59) = 127, z-scored
  with training statistics. Two ReLU layers (64, 32), Adam (lr 1e-3, batch 256, weight decay
  1e-5), up to 60 epochs with early stopping on validation MSE (patience 8). Targets are ÷100.
- **Metrics:** MSE and top-1 agreement with the teacher (offline diagnostics only), then BO3
  matches vs heuristic-v1, random and first-option, with fallbacks and invalid responses counted.

numpy is needed for **training only**. Weights are saved as JSON, and scoring/loading use the
standard library, so the Kaggle agent needs no extra packages.

## Files

| File | Purpose |
| --- | --- |
| `features.py` | B-C1 state encoder, data collection, split by game, offline metrics, game policy |
| `model_1.py` | B-C1 linear scorer: `make_row` interactions, ridge fit, JSON save/load |
| `model_2.py` | B-C2 MLP: numpy training, pure-Python scoring, JSON save/load |
| `train.py` | Collect → fit both → offline metrics → BO3 evaluation → evidence JSON (+ `--record`) |
| `kaggle_main.py` | Kaggle entry point; falls back to heuristic-v1 if the weights can't load |
| `package.py` | Builds `team_b/outputs/B-C1.tar.gz` / `B-C2.tar.gz` and smoke-tests them |
| `plan.json` | Model status and evidence paths |
| `weights/B-C1.json`, `weights/B-C2.json` | Trained weights exactly as packaged (`chelsi_model.json` in each archive) |

The heuristic baseline itself lives in the shared modules `team_b/src/baseline.py` (policy and
teacher scores), `simulator.py`, `adapter.py`, `engine.py` and `card_features.py`, because the
whole team imports them.

### Folder layout (team convention)

```text
team_b/notebooks/chelsi/                 Colab training/evaluation notebook (+ executed copy)
team_b/experiments/chelsi/<MODEL_ID>/    run_settings.json, training_metrics.json, evaluation.json
team_b/submissions/chelsi/<MODEL_ID>/    Kaggle screenshots and submission record
team_b/src/models/chelsi/                source, weights/, plan.json, this README
```

## Reproduce

Colab (recommended, since it uses the official Linux engine): open
`team_b/notebooks/chelsi/B-C_training_colab.ipynb`, run all, and upload the official competition ZIP.

Locally, with the engine in `team_b/data/raw/` (see the [Team B README](../../../README.md))
and numpy installed:

```bash
python3 -m unittest discover -s team_b/tests -t .
python3 -m team_b.src.models.chelsi.train --model both --games 300 --matches 50 --record
python3 -m team_b.src.models.chelsi.package --model linear   # B-C1
python3 -m team_b.src.models.chelsi.package --model mlp      # B-C2
```

## Remaining

- Add later Kaggle ratings as dated observations in `submissions/chelsi/` and `register.csv`.
