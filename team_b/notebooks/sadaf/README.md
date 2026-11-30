# Sadaf (B-SA1, B-SA2): notebooks

Training and local evaluation were run as scripts, not notebooks, so they can be rerun exactly:

```bash
python3 -m team_b.src.models.sadaf.train --model tree --games 300 --matches 100 --record
python3 -m team_b.src.models.sadaf.train --model forest --games 300 --matches 100 --record
```

Their metrics and run settings are in `team_b/experiments/sadaf/<MODEL_ID>/`.

The Group 9 common evaluation used the shared team notebook
`team_b/notebooks/06_Common_Agent_Evaluation.ipynb`, unchanged, in a fresh Colab CPU session per
model (24 Nov 2026). Its exported results are in `team_b/experiments/sadaf/B-SA1/` and
`team_b/experiments/sadaf/B-SA2/`.

`06_Common_Agent_Evaluation_B-SA2_executed.ipynb` is the executed copy saved by Colab (run
`20261124T034621Z_1480fb39`, archive `a2833e8a…`, mean match score 0.858, selection eligible).
Colab keeps only the latest run's outputs in the notebook, so the earlier B-SA1 run (run
`20261124T034339Z_8aa29cf1`, mean 0.842) is documented by its exported CSV/JSON in
`team_b/experiments/sadaf/B-SA1/`.
