# Learning moves from Pokémon match replays

We trained two policies to imitate the action recorded at each decision. Each policy scored the legal options available to the player. B-SR1 used a linear scorer and B-SR2 used a multilayer perceptron (MLP). We kept each replay entirely within one split so that earlier turns from a test game could not also appear in training. The 24 replays yielded 5,868 training decisions (18 games), 971 validation decisions (three games) and 1,080 test decisions (three games).

| Model | Recorded moves matched on test | BO3 wins against heuristic-v1 | Kaggle submission ID |
| --- | ---: | ---: | ---: |
| B-SR1, linear | 478/1,080 (44.3%) | 228/400 (57.0%) | 58980886 |
| B-SR2, MLP | 518/1,080 (48.0%) | 243/400 (60.75%) | 58900105 |

Both policies used the official sample deck against the same heuristic opponent with alternating seats. Across 800 best-of-three matches, there were zero invalid responses and zero aborted games. B-SR2 matched 40 more recorded moves and won 15 more matches. The comparison covers one deck and one local opponent. Three held-out replays give limited evidence about unfamiliar decks or play styles, and the engine's shuffles vary between runs.

## Presentation slide and speaking notes

**Slide title** Can a bot learn useful moves by watching past games?

Show the two model rows above. Label the middle columns “Matched replay moves” and “Won against our baseline.” Keep the denominators visible.

**Speaker notes** We gave both bots the same 24 replay games. The linear bot learned a weight for each feature. The MLP could also learn how features work together. On three unseen games, the MLP copied more moves. We then asked a different question: could it win a whole match? It won 243 of 400 against Chelsi’s baseline. A different move can still be a good move, so matching a replay and winning measure different things. Both bots passed Kaggle validation. Our strongest local result is specific to the sample deck and this opponent.

## Evidence

- [Kaggle replay dataset, October 19 snapshot](https://www.kaggle.com/datasets/kaggle/the-pokemon-company-ptcg-ai-battle-challenge-playground-episodes-2026-10-19)
- [Team B experiment record](../../../../team_b/experiments/revanth-24-replay-results.md)
- [Submission register](../../../../team_b/submissions/register.csv)
