# Group 9: GenAI Pokémon TCG agents

DATA 266, Fall 2026. Eight members use one shared repository with two Kaggle teams. The group submits one combined academic report and presentation covering both teams.

| Team | Kaggle name | Members | Start here |
| --- | --- | --- | --- |
| A | GROUP_PROGRAMMING_09_a | Rishitha Gogineni, Kavya Ayyappan, Shashira Guntuka, Jiayi Liang | [Team A overview, results and notebooks](team_a/) |
| B | GROUP_PROGRAMMING_09_b | Chelsi Shulamit Elthuri, Sadaf Fatima Syeda, Bhavyasree Kondi, Srinidhi Jaya Revanth Srirangarajapally | [Team B overview](team_b/) |

## For reviewers

1. Open the team README for the member/model map and measured results.
2. Follow the model explanation and executed notebook links.
3. Review experiment records and original Kaggle evidence separately; benchmark percentages are not Kaggle ratings.
4. Read the combined report, presentation and actual contribution table when finalized.

[Course requirements](docs/requirements.md), [execution plan](docs/execution_plan.md), [contributions](docs/contributions.csv), [report outline](docs/report/) and [slide requirements](docs/slides/).

Team A includes completed A-R1/A-R2 common evaluations and the energy attachment pilot. Its latest supplied Kaggle screenshots are historical observations; use the linked evidence histories rather than treating an old displayed rating as live.

Team B includes the `heuristic-v1` baseline (B-BASE), Sadaf's tree-based imitation models B-SA1/B-SA2 with completed common evaluations, and Revanth's replay-imitation policies B-SR1/B-SR2. Four Team B uploads have passed Kaggle validation (B-BASE, B-SR2, B-SR1 and B-SA1); IDs, archive hashes and dated ratings are in the [Team B submission register](team_b/submissions/register.csv). Member-owned work follows `notebooks/<member>/`, `experiments/<member>/<MODEL_ID>/`, `submissions/<member>/<MODEL_ID>/` and `src/models/<member>/`.

Other members' progress is documented in their own folders.

## Reproduce and contribute

[Team workflow](CONTRIBUTING.md). Each team documents its runtime, dependencies, input files and execution commands. Official competition ZIPs, SDK binaries, decks, credentials and generated submission archives stay local. Selected measured results and fitted parameters are deliberately included for review and reproduction.

Both teams' reusable common Colab evaluation notebooks stay at their existing shared paths. Team A's [notebook index](team_a/notebooks/) separates the shared template from member-owned executed work. Its [shared command instructions](team_a/scripts/) distinguish individual-battle evaluation from the common match protocol.

Folders and branches organize work; they do not restrict repository readers. Follow the applicable competition sharing rules and record any required clarification. Repository visibility and collaborator permissions are not changed by this organization.

Official references: [competition](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground), [rules](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/rules), [simulator documentation](https://matsuoinstitute.github.io/cabt/).
