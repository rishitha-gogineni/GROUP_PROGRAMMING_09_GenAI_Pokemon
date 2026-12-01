import gzip
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from team_b.src.models.srinidhi.replays import decisions, extract, make_fixtures
from collections import Counter


class ReplayTest(unittest.TestCase):
    def test_actions_are_taken_from_the_next_step_for_the_same_seat(self):
        observation = {
            "current": {"yourIndex": 1, "players": [{}, {}]},
            "select": {"minCount": 1, "maxCount": 1, "option": [{"type": 13}, {"type": 14}]},
        }
        stale_active = {"status": "INACTIVE", "observation": observation, "action": [0]}
        pre = {"status": "ACTIVE", "observation": observation, "action": [0]}
        post = {"status": "DONE", "action": {"action": [1]}}
        audit = Counter()
        rows = list(decisions([[stale_active, pre], [stale_active, post]], "m1", "smoke", audit))
        self.assertEqual([(row["player"], row["choice"]) for row in rows], [(1, 1)])
        invalid = {"status": "INVALID", "action": [0]}
        self.assertFalse(list(decisions([[stale_active, pre], [stale_active, invalid]], "m1", "smoke", audit)))
        self.assertEqual(audit["invalid_labels_skipped"], 1)

    def test_zipped_input_duplicates_and_source_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            make_fixtures(root / "replays", episodes=2, decisions_per_episode=4)
            one = root / "replays" / "fixture_000.json"
            archive = root / "replay.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.write(one, "nested/one.json")
                bundle.writestr("nested/one-again.json.gz", gzip.compress(one.read_bytes()))
                bundle.write(root / "replays" / "fixture_001.json", "nested/two.json")
            output = root / "decisions.jsonl"
            report = extract([archive], output, "smoke")
            self.assertEqual(report["counts"]["duplicate_episodes_skipped"], 1)
            self.assertEqual(report["counts"]["episodes_written"], 2)
            self.assertEqual(report["counts"]["written_decisions"], 8)
            before = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "declares source"):
                extract([archive], output, "kaggle-replay")
            self.assertEqual(output.read_bytes(), before)
            for line in before.splitlines():
                self.assertEqual(json.loads(line)["source"], "smoke")

    def test_team_demonstrations_use_the_recorded_teacher_and_report_label_alignment(self):
        def active(seat):
            return {
                "status": "ACTIVE",
                "observation": {
                    "current": {"yourIndex": seat, "players": [{}, {}]},
                    "select": {"minCount": 1, "maxCount": 1, "option": [{"type": 13}, {"type": 14}]},
                },
            }

        idle = {"status": "INACTIVE"}
        first = active(0)
        second = active(1)
        episode = {
            "name": "cabt",
            "configuration": {"version": 2},
            "info": {"EpisodeId": "recorded-fixture", "demonstrator_seat": 1, "demonstrator": "teacher"},
            "steps": [[first, idle], [{**idle, "action": [0]}, second], [idle, {"status": "DONE", "action": [1]}]],
        }
        with tempfile.TemporaryDirectory() as folder:
            replay = Path(folder) / "replay.json"
            replay.write_text(json.dumps(episode), encoding="utf-8")
            output = Path(folder) / "decisions.jsonl"
            report = extract([replay], output, "team-b-demonstration", source_ref="fixture collection")
            decision = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual((decision["player"], decision["choice"]), (1, 1))
            self.assertEqual(report["demonstrator_episodes"], {"teacher": 1})
            self.assertEqual(report["source_ref"], "fixture collection")
            self.assertEqual(report["example_decision"], {
                "episode_file": "replay.json",
                "episode_id": "recorded-fixture",
                "observation_step": 1,
                "action_step": 2,
                "player": 1,
                "legal_option_count": 2,
                "selected_index": 1,
            })
            with self.assertRaisesRegex(ValueError, "records demonstrator seat 1"):
                extract([replay], output, "team-b-demonstration", player=0)

            del episode["info"]["demonstrator_seat"]
            replay.write_text(json.dumps(episode), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "explicit --player filter"):
                extract([replay], output, "team-b-demonstration")
            extract([replay], output, "team-b-demonstration", player=1)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), decision)


if __name__ == "__main__":
    unittest.main()
