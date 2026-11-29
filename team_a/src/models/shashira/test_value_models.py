"""Tests for A-S1 / A-S2: artifact loading, numpy/stdlib parity, dueling structure, agent validity.

Run from the repository root:
    python -m unittest team_a.src.models.shashira.test_value_models -v
"""

import copy
import json
from pathlib import Path
import unittest

import numpy as np

from ... import features
from . import train
from .agents import choose_action
from .model_1 import Model as ModelOne
from .model_2 import Model as ModelTwo

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER.parents[2] / "experiments" / "rishitha" / "ar1_linear"


def sample_rows(count=40):
    rows = []
    with (SOURCE / "training" / "held_out.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if len(rows) == count:
                break
    return rows


def artifact(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


class GradientTests(unittest.TestCase):
    def test_analytic_gradients_match_finite_differences(self):
        for label, error in train.gradient_check().items():
            self.assertLess(error, 1e-4, label)


class ArtifactTests(unittest.TestCase):
    def test_artifacts_load_and_declare_their_method(self):
        for name, loader, model_id in (("a_s1.json", ModelOne, "A-S1"), ("a_s2.json", ModelTwo, "A-S2")):
            parameters = artifact(name)
            loader(parameters=parameters)
            self.assertEqual(parameters["model_id"], model_id)
            self.assertIn("not TD/DQN", parameters["training"]["method"])

    def test_wrong_model_id_or_schema_is_rejected(self):
        parameters = artifact("a_s1.json")
        wrong = copy.deepcopy(parameters)
        wrong["model_id"] = "A-S2"
        with self.assertRaises(ValueError):
            ModelOne(parameters=wrong)
        wrong = copy.deepcopy(parameters)
        wrong["schema_version"] = "other"
        with self.assertRaises(ValueError):
            ModelOne(parameters=wrong)

    def test_nonfinite_weights_are_rejected(self):
        wrong = copy.deepcopy(artifact("a_s1.json"))
        wrong["layers"][0]["b"][0] = float("nan")
        with self.assertRaises(ValueError):
            ModelOne(parameters=wrong)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = sample_rows()
        cls.one = ModelOne(FOLDER / "a_s1.json")
        cls.two = ModelTwo(FOLDER / "a_s2.json")

    def test_scores_are_finite_and_match_the_option_count(self):
        for row in self.rows:
            count = len(row["legal_option_indices"])
            for model in (self.one, self.two):
                scores = model.score_observation(row["observation"])
                self.assertEqual(len(scores), count)
                self.assertTrue(all(np.isfinite(scores)))

    def test_standard_library_scores_match_the_numpy_networks(self):
        # Rebuild the numpy forward pass from the saved JSON and compare it with inference.
        for model, parameters, key in ((self.one, artifact("a_s1.json"), "layers"),):
            layers = [{"W": np.asarray(l["W"]), "b": np.asarray(l["b"])} for l in parameters[key]]
            for row in self.rows[:10]:
                encoded = features.encode_observation(row["observation"])
                x = np.asarray(encoded["options"])[:, parameters["active_indices"]]
                x = (x - np.asarray(parameters["mean"])) / np.asarray(parameters["scale"])
                expected = train.forward_layers(layers, x)[-1][:, 0]
                expected = expected * parameters["target_scale"] + parameters["target_mean"]
                np.testing.assert_allclose(model.score_observation(row["observation"]), expected, atol=1e-6)

    def test_dueling_scores_average_to_the_state_value(self):
        parameters = artifact("a_s2.json")
        state_layers = [{"W": np.asarray(l["W"]), "b": np.asarray(l["b"])} for l in parameters["state_layers"]]
        for row in self.rows[:10]:
            state = np.asarray(list(features.describe_state(row["observation"]).values()))
            state = (state - np.asarray(parameters["state_mean"])) / np.asarray(parameters["state_scale"])
            value = train.forward_layers(state_layers, state[None, :])[-1][0, 0]
            value = value * parameters["target_scale"] + parameters["target_mean"]
            scores = self.two.score_observation(row["observation"])
            self.assertAlmostEqual(float(np.mean(scores)), float(value), places=6)

    def test_state_value_never_changes_the_ranking(self):
        row = self.rows[0]
        encoded = features.encode_observation(row["observation"])
        state = list(features.describe_state(row["observation"]).values())
        base = self.two.score_options(state, encoded["options"])
        shifted_state = [value + 0.5 for value in state]
        shifted = self.two.score_options(shifted_state, encoded["options"])
        self.assertEqual(int(np.argmax(base)), int(np.argmax(shifted)))
        centered = np.asarray(base) - np.mean(base)
        np.testing.assert_allclose(centered, np.asarray(shifted) - np.mean(shifted), atol=1e-9)

    def test_scores_do_not_depend_on_option_order(self):
        row = self.rows[1]
        encoded = features.encode_observation(row["observation"])
        state = list(features.describe_state(row["observation"]).values())
        options = encoded["options"]
        for model, given_state in ((self.one, []), (self.two, state)):
            forward = model.score_options(given_state, options)
            backward = model.score_options(given_state, options[::-1])[::-1]
            np.testing.assert_allclose(forward, backward, atol=1e-9)

    def test_empty_option_list_is_rejected(self):
        with self.assertRaises(ValueError):
            self.one.score_options([], [])


class AgentTests(unittest.TestCase):
    def test_supported_decisions_return_one_valid_index(self):
        one, two = ModelOne(FOLDER / "a_s1.json"), ModelTwo(FOLDER / "a_s2.json")
        for row in sample_rows():
            observation = row["observation"]
            count = len(observation["select"]["option"])
            for model in (one, two):
                action = choose_action(model, observation)
                self.assertEqual(len(action), 1)
                self.assertTrue(all(type(i) is int and 0 <= i < count for i in action))

    def test_unsupported_decisions_use_the_heuristic_with_valid_bounds(self):
        one = ModelOne(FOLDER / "a_s1.json")
        row = sample_rows(1)[0]
        observation = copy.deepcopy(row["observation"])
        observation["select"]["maxCount"] = 2
        observation["select"]["minCount"] = 0
        self.assertFalse(features.supports_observation(observation))
        action = choose_action(one, observation)
        self.assertLessEqual(len(action), 2)
        self.assertEqual(len(set(action)), len(action))


if __name__ == "__main__":
    unittest.main()
