from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from team_b.src.models.srinidhi.agent import Agent, load_weights
from team_b.src.models.srinidhi.features import FEATURE_WIDTH
from team_b.src.models.srinidhi.training import Decision, collate, export_weights, logits_for, model_for, split_by_episode


class TrainingTest(unittest.TestCase):
    def test_mask_and_whole_episode_split(self):
        rows = [
            Decision(str(i % 7), np.zeros((2 + (i % 2), FEATURE_WIDTH), dtype=np.float32), 0)
            for i in range(18)
        ]
        split, ids = split_by_episode(rows, 266)
        self.assertEqual(sum(len(rows) for rows in split.values()), 18)
        self.assertEqual(len(set(sum(ids.values(), []))), 7)
        features, mask, _ = collate(rows[:2])
        logits = logits_for(model_for("linear"), features, mask)
        self.assertEqual(logits.shape, (2, 3))
        self.assertTrue(torch.isneginf(logits[0, -1]))
        self.assertFalse(torch.isneginf(logits[1, -1]))

    def test_both_numpy_exports_match_pytorch(self):
        rows = np.random.default_rng(266).standard_normal((5, FEATURE_WIDTH)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            for architecture in ("linear", "mlp"):
                with self.subTest(architecture=architecture):
                    path = Path(folder) / (architecture + ".npz")
                    model = model_for(architecture)
                    export_weights(model, architecture, "smoke", path)
                    weights = load_weights(path)
                    with torch.no_grad():
                        expected = model(torch.from_numpy(rows)).squeeze(-1).numpy()
                    np.testing.assert_allclose(weights.score_actions(rows), expected, atol=2e-6, rtol=1e-5)

    def test_inference_fallback_and_deck_request(self):
        class BadModel:
            def score_actions(self, features):
                return np.array([float("nan")] * len(features))

        callback = Agent([801] * 60, BadModel())
        self.assertEqual(callback({"current": None, "select": None}), [801] * 60)
        menu = {"minCount": 1, "maxCount": 1, "option": [{"type": 14}, {"type": 13}]}
        current = {"players": [{}, {}], "yourIndex": 0}
        self.assertEqual(callback({"current": current, "select": menu}), [1])
        self.assertEqual((callback.model_errors, callback.fallback_decisions), (1, 1))
        menu["maxCount"] = 2
        self.assertEqual(callback({"current": current, "select": menu}), [0, 1])


if __name__ == "__main__":
    unittest.main()
