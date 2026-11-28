from os.path import relpath
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from team_b.src.models.srinidhi.agent import Agent
from team_b.src.models.srinidhi.packaging import package
from team_b.src.models.srinidhi.replays import decisions
from team_b.src.models.srinidhi.simulate import play_match, policy_for, replay_steps
from team_b.src.models.srinidhi.training import export_weights, model_for
from collections import Counter


class RuntimeTest(unittest.TestCase):
    def test_external_policy_preserves_optional_cabt_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.py"
            path.write_text(
                "def agent(observation, configuration=None):\n"
                "    assert configuration['__raw_path__'] == __file__\n"
                "    configuration['version'] += 1\n"
                "    return [configuration['version']]\n",
                encoding="utf-8",
            )
            config = {"version": 2}
            self.assertEqual(policy_for(path, [])({}, config), [3])
            self.assertEqual(config, {"version": 2})

            path.write_text("def agent(observation):\n    return observation['action']\n", encoding="utf-8")
            self.assertEqual(policy_for(path, [])({"action": [1]}, config), [1])

    def test_standalone_archive_shape_and_callback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            deck = root / "deck.csv"
            deck.write_text("801\n" * 60, encoding="utf-8")
            checkpoint = root / "model.npz"
            export_weights(model_for("mlp"), "mlp", "smoke", checkpoint)
            archive = root / "agent.tar.gz"
            with self.assertRaisesRegex(ValueError, "actual replays"):
                package(deck, checkpoint, archive)
            self.assertFalse(archive.exists())
            manifest = package(deck, checkpoint, relpath(archive), fixture=True)
            self.assertIn("five example menus", manifest["offline_preflight"])
            with tarfile.open(archive) as bundle:
                self.assertEqual(bundle.getnames(), manifest["root_members_and_runtime"])
                self.assertEqual(set(bundle.getnames()), {
                    "main.py", "deck.csv", "model.npz", "team9_srinidhi_bc/__init__.py",
                    "team9_srinidhi_bc/agent.py", "team9_srinidhi_bc/features.py",
                })

    def test_match_callback_protocol_and_seat_one_reward(self):
        class ExampleEnvironment:
            def run(self, agents):
                initial = {"select": None, "current": None}
                self.decks = [agent(initial, {}) for agent in agents]
                observation = {
                    "select": {"minCount": 1, "maxCount": 1, "option": [{"type": 14}, {"type": 13}]},
                    "current": {"yourIndex": 1, "players": [{}, {}]},
                }
                chosen = agents[1](observation, {})
                return [
                    [
                        {"status": "INACTIVE", "observation": {}, "action": self.decks[0]},
                        {"status": "ACTIVE", "observation": observation, "action": self.decks[1]},
                    ],
                    [
                        {"status": "DONE", "reward": -1, "action": None},
                        {"status": "DONE", "reward": 1, "action": chosen},
                    ],
                ]

        env = ExampleEnvironment()
        with patch("team_b.src.models.srinidhi.simulate.make_environment", return_value=env):
            result, steps = play_match([801] * 60, Agent([801] * 60), [802] * 60, Agent([802] * 60), seat=1)
        self.assertEqual(env.decks, [[802] * 60, [801] * 60])
        self.assertEqual(result["outcome"], "win")
        self.assertEqual(result["decisions"], 1)
        records = list(decisions(list(replay_steps(steps)), "m1", "team-b-demonstration", Counter(), 1))
        self.assertEqual(records[0]["choice"], 1)


if __name__ == "__main__":
    unittest.main()
