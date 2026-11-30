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
