# Shashira's Kaggle evidence

One folder per model: [A-S1](A-S1/). Update the matching row in [register.csv](../register.csv) from the same evidence.

## A-S1 (submitted)

`A-S1_Candidate_Value_Network.tar.gz` was submitted by ShashiraGuntuka on 2026-11-28 (about 23:30 PST) and Kaggle shows **Complete**. The screenshot [Kaggle_A-S1_submissions_2026-11-29_1752_PST.png](A-S1/Kaggle_A-S1_submissions_2026-11-29_1752_PST.png) was taken on 2026-11-29 at 17:52 PST, about 18 hours after upload, and shows a score of **262.4**. An earlier reading that morning (10:41 PST) was 267.2.

The rating began at 600.0 and fell (469.7, then 318.5, within the first hour), then drifted from 267.2 to 262.4 over the next seven hours, so it may still move. Kaggle did not show a submission ID or an uncertainty value in the pages we could open, so the register leaves those blank. For comparison, other submissions listed on the same page earlier: Rishitha's heuristic 251.9, A-R1 268.3, A-R2 242.6.

## Submitted 2026-11-28 to 2026-11-30

Screenshots in this repository: [13:59 PST on 2026-11-30](Kaggle_all_submissions_2026-11-30_1359_PST.png) (all rows below) and [17:52 PST on 2026-11-29](A-S1/Kaggle_A-S1_submissions_2026-11-29_1752_PST.png) (A-S1). The readings at 22:13 PST on 2026-11-29 and 10:28 PST on 2026-11-30 come from screenshots that Shashira holds and that are not in the repository. All four models show **Complete**.

| Model | Package | Readings (PST) | Status on the 13:59 Nov 30 screenshot |
| --- | --- | --- | --- |
| A-S1 | `A-S1_Candidate_Value_Network.tar.gz` | 269.2 (Nov 29 22:13, Nov 30 10:28 and 13:59) | disabled badge, frozen |
| A-S2 | `A-S2_Dueling_Value_Network.tar.gz` | 296.9, 301.0, 250.2 (Nov 29 22:13; Nov 30 10:28, 13:59) | active |
| A-S2-DQN | `A-S2-DQN_Dueling_Q_Network.tar.gz` | 286.0, 299.3, 293.4 (same times) | disabled badge, frozen |
| A-S1-DQN, first copy | `A-S1-DQN_Candidate_Q_Network.tar.gz` | 448.1 (Nov 29 22:13 and Nov 30 10:28, 13:59) | disabled badge, frozen early |
| A-S1-DQN, resubmitted | same file, uploaded about 10:59 Nov 30 | 260.2 (Nov 30 13:59) | active, about 3 hours old |

How to read these:

* Kaggle disables older submissions when the competition's active-submission limit is reached. Hovering over the small badge shows "disabled due to a competition's active submission list limit" (reported by Shashira). A disabled submission stops playing and its score is frozen.
* The first A-S1-DQN copy was disabled about four hours after upload, so its 448.1 is an early value, **not a settled rating**. It was resubmitted so that a real rating could develop; the resubmission read 260.2 after about three hours and may still move.
* A-S2 fell from 301.0 to 250.2 in about three hours while active. Ratings at this stage move by tens of points, so the differences among A-S1, A-S2, A-S2-DQN and the resubmitted A-S1-DQN (250 to 293) are **not evidence that one model is stronger**. They are all in the range of the other Team A submissions (240 to 314).
* Locally, both DQN models won about 54 percent of games against the heuristic, so there is no local evidence that either DQN is stronger than the other.
* Kaggle did not show submission IDs in the pages we could open, so those register fields are blank.

A first upload of A-S1-DQN failed Kaggle validation (**Error: Validation Episode failed**). The package was missing `model_2.py`, which `model_dqn.py` imports. A local test had missed it because it could still see the full repository. The package was rebuilt, tested with only the package contents visible, and resubmitted; the error row remains in the submissions list.
