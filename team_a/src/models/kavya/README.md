# Kavya — Team A

## Implementation and Results

### 1. Feature Engineering

Implemented in `team_a/src/models/kavya/features.py`.

- `encode_state()`: 21 state features, reusing Rishitha's state encoder.
- `encode_options()`: 30 features per legal option.
- Combined model input: 51 dimensions.
- Supported selection types: 0, 1, 4, 8, 9.

#### Action Feature Breakdown

| Feature Category | Dimensions |
|---|---:|
| Selection type one-hot | 5 |
| Action type one-hot (including unknown) | 16 |
| Normalized numerical fields | 9 |
| **Total** | **30** |

Numerical fields: `index`, `count`, `number`, `area`, `inPlayArea`, `inPlayIndex`, `playerIndex`, `energyIndex`, and `attackId`.

### 2. Encoded Examples

| Example | Selection Type | State Dimensions | Option Dimensions |
|---|---:|---:|---:|
| 1 | 9 | 21 | 30 |
| 2 | 1 | 21 | 30 |
| 3 | 1 | 21 | 30 |

**Example 1**
- State prefix: [0.0, 0.0333, 0.0, 0.0, 0.0]
- Option prefix: [0.0, 0.0, 0.0, 0.0, 1.0]

**Example 2**
- State prefix: [0.0, 0.0667, 0.0, 0.0, 0.0]
- Option prefix: [0.0, 1.0, 0.0, 0.0, 0.0]

**Example 3**
- State prefix: [0.0, 0.1, 0.0, 0.0, 0.0]
- Option prefix: [0.0, 1.0, 0.0, 0.0, 0.0]

### 3. Model Architectures

#### A-K1 — Concatenated State-Option MLP

- Input dimensions: 51
- Hidden layers: 128, 64
- Activation: ReLU
- Output: One score per legal option
- Trainable parameters: 14,977
- Implementation: `model_1.py`

#### A-K2 — Separate State and Option Encoders

- State encoder: 21 → 64 → 32
- Option encoder: 30 → 64 → 32
- Joint scoring head: 64 → 64 → 1
- Activation: ReLU
- Output: One score per legal option
- Trainable parameters: 11,777
- Implementation: `model_2.py`

Both architectures use a matched heuristic-teacher imitation objective to enable comparison between concatenated and separate state-option representations.

### 4. Training Configuration

| Configuration | Value |
|---|---|
| Dataset | Heuristic-teacher imitation data |
| Training records | 2,161 |
| Validation records | 539 |
| Held-out records | 390 |
| Total records | 3,090 |
| Split grouping | Game ID |
| Epochs | 20 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Soft-target cross-entropy |
| Framework | PyTorch |
| Hardware | MacBook Air with MPS |

Game-level splitting was used to reduce data leakage between training, validation, and held-out datasets.

### 5. Held-Out Imitation Evaluation

| Metric | A-K1 | A-K2 |
|---|---:|---:|
| Verified held-out accuracy | 86.4103% | 93.5897% |
| Verified held-out loss | 0.80096224 | 0.79235658 |
| Verified validation loss | 0.83488220 | 0.83452606 |
| Validation accuracy | 84.6011% | 93.5065% |
| Training loss | 0.82305695 | 0.84241090 |
| Training accuracy | 85.5160% | 92.2258% |
| Trainable parameters | 14,977 | 11,777 |

A-K2 achieved higher reported held-out agreement with the heuristic teacher while using approximately 21.4% fewer parameters than A-K1.

Agent legality tests: **79/79 passed.**

These results measure imitation accuracy, not battle win rate.

#### Validation Metric Reconciliation

Independent checkpoint evaluation identified an A-K1 validation loss of approximately 0.83488, compared with the previously documented value of 0.7725.

The discrepancy was resolved on November 30, 2026, by evaluating the original saved checkpoints on CPU using PyTorch 2.14.0 and the existing validation split. The verified A-K1 validation loss is 0.83488220. The previous value of 0.7725 is superseded. The cause of the original discrepancy is unknown.

A-K2 held-out accuracy was independently verified as 93.5897%. Both checkpoints were evaluated without retraining.

### 6. Common Agent Battle Evaluation

Both agents were evaluated using Team A's common evaluation protocol in Google Colab with the official competition runtime and sample deck.

Each evaluation consisted of 120 matches across three reference opponents:

- Sample random agent
- First-options agent
- Last-options agent

#### Initial Evaluation — November 26, 2026

| Metric | A-K1 | A-K2 |
|---|---:|---:|
| Valid matches | 120 | 120 |
| Wins | 94 | 101 |
| Losses | 26 | 19 |
| Draws | 0 | 0 |
| Sample random win rate | 85.00% | 100.00% |
| First-options win rate | 50.00% | 52.50% |
| Last-options win rate | 100.00% | 100.00% |
| Overall match score | 78.33% | 84.17% |
| Invalid responses | 0 | 0 |
| Engine rejections | 0 | 0 |

A-K2 achieved a higher overall match score in the initial common evaluation, outperforming A-K1 by approximately 5.83 percentage points.

#### Latest A-K1 Evaluation — November 30, 2026

Run ID: `20261130T233331Z_89edeb1e`

| Opponent | Matches | Wins | Losses | Win Rate |
|---|---:|---:|---:|---:|
| Sample random | 40 | 37 | 3 | 92.50% |
| First options | 40 | 18 | 22 | 45.00% |
| Last options | 40 | 40 | 0 | 100.00% |
| **Overall** | **120** | **95** | **25** | **79.17%** |

- Invalid responses: 0
- Engine rejections: 0
- Selection eligible: Yes

The latest A-K1 evaluation is a separate run from the initial evaluation. Both results are retained because the native runtime RNG is not seeded.


#### Latest A-K2 Evaluation — November 30, 2026

Run ID: `20261130T235016Z_f05a22ac`

- Overall common evaluation score: **85.83%**
- Separate CSV and JSON summaries are available under
  `team_a/experiments/kavya/A-K2/`.

#### Latest Common Evaluation Comparison

| Model | Overall Match Score |
|---|---:|
| A-K1 | 79.17% |
| A-K2 | 85.83% |

#### Evaluation Limitations

- Evaluation uses three simple reference opponents.
- Native runtime randomness is not seeded.
- Common evaluation scores are not official Kaggle leaderboard scores.
- Hosted Kaggle performance must be documented separately.
- Separate A-K1 and A-K2 CSV and JSON evaluation summaries are available in the repository.

### 7. Kaggle Deployment

Both models were converted into standalone inference agents suitable for Kaggle submission.

The deployment implementation uses Python's standard library and exported JSON model weights, avoiding a PyTorch dependency during inference.

The agent uses:

- Trained MLP scoring for supported single-choice MAIN decisions.
- Heuristic fallback for other selection types.
- Legal-option handling.
- Local model and deck loading.

#### Submission Package Structure

Each Kaggle submission archive contains:

- `main.py` — Standalone inference agent
- `model.json` — Exported trained model weights
- `deck.csv` — Deck configuration

#### PyTorch-to-Standalone Numerical Verification

| Model | Maximum Absolute Score Difference |
|---|---:|
| A-K1 | 6.84 × 10⁻⁷ |
| A-K2 | 2.72 × 10⁻⁵ |

Both models passed local standalone archive and inference checks.


#### Hosted Kaggle Submission Results

| Model | Submission | Status | Observed Score |
|---|---|---|---:|
| A-K1 | A-K1.tar.gz | Complete | 295.8 |
| A-K2 | A-K2.tar.gz | Complete | 240.4 |

Scores observed on November 30, 2026.
Hosted Kaggle scores may change and are separate from
common evaluation scores.

Evidence:
- `team_a/submissions/kavya/kaggle_submission.png`
- `team_a/submissions/kavya/submission_details.json`

Exact submission IDs and timestamps are unavailable.

### 8. Kaggle Packaging Script

A reusable packaging script has been implemented:

`team_a/src/models/kavya/package_kaggle.py`

The script:

- Generates A-K1 and A-K2 submission archives.
- Includes the inference source, exported weights, and deck configuration.
- Verifies model identity.
- Verifies archive contents against source files.
- Reports archive size and SHA256 hash.
- Prevents overwriting existing archives.

#### Packaging Test Results

| Test | A-K1 | A-K2 |
|---|---|---|
| Archive generation | Passed | Passed |
| Model identity verification | Passed | Passed |
| Archive content verification | Passed | Passed |
| Generated archive size | 152,582 bytes | 123,603 bytes |

These packaging tests verify archive integrity. Newly generated archive hashes differ from the original evaluated submission archives and do not represent additional hosted Kaggle evaluations.

### 9. Repository Organization

#### Model Source

`team_a/src/models/kavya/`

- `features.py`
- `model_1.py`
- `model_2.py`
- `train.py`
- `kavya_agent.py`
- `kaggle_inference.py`
- `model_1.json`
- `model_2.json`
- `package_kaggle.py`
- `plan.json`
- `README.md`

#### Evaluation Notebooks

`team_a/notebooks/kavya/`

- `A-K1_Common_Agent_Evaluation.ipynb`
- `A-K2_Common_Agent_Evaluation.ipynb`

#### Experiment Results

`team_a/experiments/kavya/`

- `A-K1/comparison_summary.csv`
- `A-K1/comparison_summary.json`

- `A-K2/comparison_summary.csv`
- `A-K2/comparison_summary.json`
- `training_metrics.csv`
- `training_metrics.json`
- `checkpoint_evaluation.log`

#### Submission Artifacts

`team_a/submissions/kavya/`

**A-K1/**
- `main.py`
- `model.json`
- `deck.csv`

**A-K2/**
- `main.py`
- `model.json`
- `deck.csv`

Original compressed archives and PyTorch checkpoints are available locally; their additional repository upload is pending.

### 10. Reproducibility

#### Train Model 1

`python -m team_a.src.models.kavya.train --model 1 --epochs 20`

#### Train Model 2

`python -m team_a.src.models.kavya.train --model 2 --epochs 20`

#### Original Saved Checkpoints

- `team_a/experiments/kavya/model_1.pt`
- `team_a/experiments/kavya/model_2.pt`

#### Generate Kaggle Submission Archives

`python team_a/src/models/kavya/package_kaggle.py --output-dir /tmp/kavya_kaggle_packages`

#### Evaluate Both Agents

Open the corresponding common evaluation notebook in Google Colab, upload the official competition ZIP and the appropriate agent archive, and execute the evaluation cells.

### 11. Contributions and Integration Status

| Contribution | Status |
|---|---|
| State and action feature engineering | Completed |
| A-K1 architecture and training | Completed |
| A-K2 architecture and training | Completed |
| Held-out imitation evaluation | Completed and verified |
| Agent legality testing | Completed |
| Common battle evaluation | Completed for both models |
| Standalone Kaggle inference implementation | Completed |
| JSON model weight export | Completed |
| Kaggle archive preparation | Completed |
| Reusable packaging script | Implemented and tested |
| Evaluation notebook upload | Completed |
| A-K1 evaluation CSV and JSON upload | Completed |
| A-K2 evaluation CSV and JSON upload | Completed |
| Original archives and checkpoint upload | Pending |
| Kaggle screenshots and submission details | Completed |
| Checkpoint evaluation metrics and log | Completed |
| Historical epoch-by-epoch training logs | Not recovered |
| Shared registry updates | Completed |

### 12. Conclusion

Both A-K1 and A-K2 demonstrate successful heuristic-teacher imitation learning and standalone battle-agent deployment.

A-K2 achieved higher reported held-out imitation accuracy and higher initial common battle evaluation performance while using fewer trainable parameters.

The completed feature engineering, model architectures, training implementation, standalone inference source, exported model weights, evaluation notebooks, and reusable packaging script provide a reproducible foundation for Team A's final model comparison and integration.
