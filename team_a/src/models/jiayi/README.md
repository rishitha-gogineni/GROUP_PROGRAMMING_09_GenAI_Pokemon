# A-J1 and A-J2 policy training and evaluation

Jiayi trained two policies using Team A's Day 4 heuristic demonstrations. A-J1 is a linear weighted sum of candidate features. A-J2 uses a 32-unit tanh hidden layer and a scalar output for each candidate. Both score legal candidates in their original order using the shared `ar1-visible-v1` schema. Each raw candidate has 375 features, including state interactions, so the separate `state` argument is `[]`. The work was merged in [PR #8](https://github.com/rishitha-gogineni/GROUP_PROGRAMMING_09_GenAI_Pokemon/pull/8).

| Configuration | Model artifact | Validation cross entropy | Held-out cross entropy | Held-out exact-choice accuracy |
| --- | --- | ---: | ---: | ---: |
| A-J1 linear chosen-action BC | [aj1_bc.json](aj1_bc.json) | 0.681347 | 0.678851 | 97.18% |
| A-J2 32-unit tanh MLP chosen-action BC | [aj2_bc.json](aj2_bc.json) | 0.648977 | 0.652052 | 98.46% |
| A-J1 linear outcome-weighted BC, β = 0.5 | [aj1_weighted_bc.json](aj1_weighted_bc.json) | 0.681863 | 0.676058 | 96.92% |

The MLP had the highest held-out imitation accuracy. Outcome weighting lowered held-out cross entropy from 0.678851 to 0.676058, raised validation cross entropy from 0.681347 to 0.681863, and reduced held-out exact agreement by one decision (379/390 to 378/390). These metrics measure imitation on recorded decisions. The weighted variant was an offline comparison.

## Reproduce training

Open the [executed training notebook](../../../notebooks/jiayi/AJ1_AJ2_Policy_Training.ipynb) to review the training outputs, comparison table, and validation learning curves. For a new run, use a Python kernel with NumPy, pandas, and Matplotlib, started from the repository root or `team_a/notebooks/jiayi/`. For the recorded CPU setup, set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` to `1` before starting the kernel.

The notebook calls [train.py](train.py) and uses seed 42 with the existing 210/45/45 game splits. Scaling is fitted on training candidates, and checkpoints are selected by validation cross entropy before scoring the held-out split. The notebook writes the three JSON artifacts and [results.csv](results.csv) to `team_a/src/models/jiayi/` when executed. The CSV includes training, validation, and held-out metrics.

All three runs used Adam, batch size 64, and 60 epochs. The two linear runs used learning rate 0.03 and selected epochs 48 (unweighted) and 39 (weighted). The MLP used 0.003 and selected epoch 54. The unweighted models use chosen-action cross entropy. The weighted run scales that loss by the recorded terminal outcome for the acting player (`β = 0.5`).

## Load a trained policy

From the repository root, use the existing loaders directly. Inference uses the standard library and the repository's shared feature encoder.

```python
from pathlib import Path
from team_a.src.models.jiayi.model_1 import Model as LinearPolicy
from team_a.src.models.jiayi.model_2 import Model as MLPPolicy

models = Path("team_a/src/models/jiayi")
linear = LinearPolicy(models / "aj1_bc.json")
weighted_linear = LinearPolicy(models / "aj1_weighted_bc.json")
mlp = MLPPolicy(models / "aj2_bc.json")
```

Use `score_options([], options)` for logits and `policy_probabilities([], options)` for probabilities over supplied legal candidates. The `score_observation` and `probabilities_observation` helpers use the shared encoder, which supports MAIN decisions with exactly one required choice and at least two candidates. The callable agents use deterministic highest-score selection for supported decisions and Team A’s heuristic for unsupported decisions.

Run the inference and training tests from the repository root.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest team_a.src.models.jiayi.test_inference team_a.src.models.jiayi.test_training -v
```

## Rewards and self-play

[self_play.py](self_play.py) assigns terminal rewards from the acting player's seat (+1 for a win, −1 for a loss, and 0 for a draw). The shaping diagnostic adds the change in normalized visible prize lead scaled by 0.25, with zero terminal potential. The [executed self-play notebook](../../../notebooks/jiayi/AJ1_AJ2_Policy_Self_Play.ipynb) uses seeds 61000–61003 and 10% uniform legal exploration mixed with policy sampling. It completed four battles per architecture with zero invalid responses or engine rejections. Both reward schemes were applied to the same trajectories, so the experiment measures how the reward signal changes without testing the effect of shaping on trained playing strength.

Run the self-play notebook from the repository in a Linux environment with `PTCG_SDK_DIR` pointing to the official SDK and sample deck.

### Run self-play in Colab

#### Prepare both ZIPs in a Colab CPU runtime

Create a separate preparation notebook in Google Colab and connect to a Linux CPU runtime. Get the two input archives through your browser and upload them to `/content/` using the Colab **Files** pane.

1. In GitHub, open `GROUP_PROGRAMMING_09_GenAI_Pokemon` at the revision that contains Jiayi’s fitted weights and self-play code. Use **Code → Download ZIP**, then upload that repository ZIP as `repository_source.zip`.
2. On the official Kaggle competition’s **Data** tab, download the competition ZIP and upload it as `kaggle_data.zip`.

Run this code in the preparation notebook. It finds the repository’s `team_a/` directory and the innermost official `sample_submission/` that contains both `cg/libcg.so` and `deck.csv`.

```python
from pathlib import Path
from shutil import make_archive
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

content = Path('/content')

with TemporaryDirectory(dir=content) as work_dir:
    repo_root = Path(work_dir) / 'repository'
    kaggle_root = Path(work_dir) / 'kaggle'
    with ZipFile(content / 'repository_source.zip') as source:
        source.extractall(repo_root)
    with ZipFile(content / 'kaggle_data.zip') as source:
        source.extractall(kaggle_root)

    team_dirs = [
        path for path in repo_root.rglob('team_a')
        if (path / 'src/models/jiayi/aj1_bc.json').is_file()
        and (path / 'src/models/jiayi/aj2_bc.json').is_file()
        and (path / 'src/models/jiayi/self_play.py').is_file()
    ]
    assert len(team_dirs) == 1, 'Expected one team_a/ with the Jiayi weights and self-play code.'
    make_archive(str(content / 'jiayi_team_a_selfplay'), 'zip',
                 root_dir=team_dirs[0].parent, base_dir='team_a')

    sdk_dirs = [
        path for path in kaggle_root.rglob('sample_submission')
        if (path / 'cg/libcg.so').is_file() and (path / 'deck.csv').is_file()
    ]
    assert sdk_dirs, 'Could not find sample_submission/ with cg/libcg.so and deck.csv.'
    sdk_dir = max(sdk_dirs, key=lambda path: len(path.parts))
    with ZipFile(content / 'ptcg_sdk.zip', 'w', compression=ZIP_DEFLATED) as sdk_zip:
        sdk_zip.write(sdk_dir / 'deck.csv', 'deck.csv')
        sdk_zip.write(sdk_dir / 'cg', 'cg')
        for path in (sdk_dir / 'cg').rglob('*'):
            sdk_zip.write(path, path.relative_to(sdk_dir))
```

`jiayi_team_a_selfplay.zip` contains the full `team_a/` tree at its root, including the model weights, self-play code, shared features, and simulator dependencies. `ptcg_sdk.zip` contains `cg/` and `deck.csv` directly at its root, with no `sample_submission/` wrapper. The original Kaggle Data ZIP is the input archive. Kaggle submission `.tar.gz` archives package agents for submission.

Run this in a second preparation cell to download both ZIPs. You can also download each file from the Colab **Files** pane.

```python
from google.colab import files

files.download('/content/jiayi_team_a_selfplay.zip')
files.download('/content/ptcg_sdk.zip')
```

#### Run the self-play notebook in Colab

1. Upload `AJ1_AJ2_Policy_Self_Play.ipynb` to Colab and connect to a Linux CPU runtime.
2. If the execution runtime already has both prepared ZIPs in `/content/`, use them there. Otherwise, upload the two downloaded ZIPs to `/content/` through the **Files** pane, keeping their filenames.
3. Run the notebook’s existing first code cell. It extracts `team_a/` into `/content/team_a/` and the SDK into `/content/ptcg_sdk/`. Verify that it prints `Self-play environment ready!`.
4. Run the remaining cells in order, then use **File → Download → Download .ipynb** to save the executed notebook.

## Evaluate callable agents in Colab

Open [AJ1_AJ2_Policy_Evaluation.ipynb](../../../notebooks/jiayi/AJ1_AJ2_Policy_Evaluation.ipynb) in a Linux Colab runtime with the repository and official SDK available. Set `REPO_DIR` and `SDK_DIR` in its first code cell (or the `PTCG_REPO_DIR` and `PTCG_SDK_DIR` environment variables). The SDK directory must contain `cg/` and the official `deck.csv`. Run all cells and save the executed notebook. Native evaluation is intentionally blocked on macOS.

The notebook reuses Team A's evaluator for 40 individual battles per policy against the fixed heuristic, with seeds 60000–60039, alternating player seats, and the same deck and limits. A-J1 won 19 and lost 21 (47.5%). A-J2 won 20 and lost 20 (50.0%). Both completed all battles with zero draws, invalid responses, or engine rejections. The [battle CSV](evaluation_results.csv) records outcomes, errors, and timings. Win rates use valid completed battles. Python seeds provide a consistent schedule, but native-engine randomness was not verified as controllable.

[agents.py](agents.py) stages [aj1/main.py](aj1/main.py) or [aj2/main.py](aj2/main.py) with its existing fitted weights as `model.json` and the supplied `deck.csv`. The entry points support the evaluator's `__raw_path__` contract without `__file__` or a particular working directory.

For direct integration, call `stage_policy("A-J1", destination, deck_file)` (or `"A-J2"`) from `team_a.src.models.jiayi.agents`, then pass the staged directory to the existing evaluator. The destination must not already exist. Shared-runner bookkeeping remains temporary in the notebook; no new integrity bookkeeping is implemented here.

Run non-native integration tests with:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest team_a.src.models.jiayi.test_agents team_a.src.models.jiayi.test_inference team_a.src.models.jiayi.test_training -v
```

## Build standalone agent archives

[package_submissions.py](package_submissions.py) builds separate A-J1 and A-J2 archives with the official sample deck. Each archive contains a top-level `main.py`, `deck.csv`, the selected fitted weights as `model.json`, and only the inference modules needed by the policy, frozen feature encoder, and heuristic fallback.

```bash
python -m team_a.src.models.jiayi.package_submissions \
  --deck-file /path/to/official/sample_submission/deck.csv \
  --output-dir /path/to/output
```

The outputs are `A-J1_Linear_Policy.tar.gz` and `A-J2_MLP_Policy.tar.gz`. They run without a repository checkout and satisfy the Common Agent Evaluation callback contract: `agent` is the final callable, `__file__` is not required, the fixed deck is returned initially, and gameplay responses are legal option indices. Run the focused packaging test locally without the native SDK:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest team_a.src.models.jiayi.test_packaging -v
```

## Common best-of-three evaluation

Both archives completed the same common benchmark in Colab under matching protocol and runtime settings. Each played 40 best-of-three matches per reference opponent.

| Policy | Sample random wins | First options wins | Last options wins | Overall W–L–D | Macro match score |
| --- | ---: | ---: | ---: | ---: | ---: |
| A-J1 | 34/40 | 21/40 | 40/40 | 95–25–0 | 79.17% |
| A-J2 | 40/40 | 23/40 | 40/40 | 103–17–0 | 85.83% |

Both runs reported zero invalid responses and zero engine rejections. The [common evaluation index](../../../experiments/jiayi/) links the executed notebooks and original Colab summaries by run ID. Per-opponent results are in the [shared experiment log](../../../experiments/results.csv). The scores describe these reference opponents and do not establish a statistically significant improvement or predict hosted ratings. Both agents rely on the existing heuristic outside the supported MAIN decision scope.

To reproduce the benchmark, run [06_Common_Agent_Evaluation.ipynb](../../../notebooks/06_Common_Agent_Evaluation.ipynb) in a fresh Colab CPU session once per archive. Save each run's `comparison_summary.csv` and `comparison_summary.json` under distinct policy names.

## Kaggle submission status

The Kaggle screenshot shows both submissions as Complete, with Skill Ratings of 271.7 for A-J1 and 313.5 for A-J2. The [submission register](../../../submissions/register.csv) records these observations. [Kaggle screenshot](../../../submissions/jiayi/A-J1-J2/Kaggle_AJ1_AJ2.png).
