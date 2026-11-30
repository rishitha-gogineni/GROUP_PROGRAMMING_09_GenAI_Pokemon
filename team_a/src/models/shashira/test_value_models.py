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
from . import dqn, train
from .agents import choose_action
from .model_1 import Model as ModelOne
from .model_2 import Model as ModelTwo
from .model_dqn import DQNModel, DuelingDQNModel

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


class TemporalDifferenceTests(unittest.TestCase):
    @staticmethod
    def toy_batch(rng):
        sizes = np.array([3, 5, 2])
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        data = {"x": rng.normal(size=(10, 12)), "states": rng.normal(size=(3, 21)),
                "sizes": sizes, "starts": starts}
        return data, starts + np.array([1, 4, 0])

    def test_td_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        data, rows = self.toy_batch(rng)
        for net in (dqn.DQNNet(rng, 12), dqn.DuelingDQNNet(rng, 12, 21)):
            targets = net.predict(data)[rows] + 0.3 * rng.normal(size=3)
            _, grads = net.td_loss_and_grads(data, rows, targets)
            lookup = {(n, p, k): g[k] for n, gl in grads.items() for p, g in enumerate(gl) for k in ("W", "b")}
            for key, array in train.flatten(net.params()):
                for index in list(np.ndindex(array.shape))[:8]:
                    old = array[index]
                    array[index] = old + 1e-6
                    plus = net.td_loss_and_grads(data, rows, targets)[0]
                    array[index] = old - 1e-6
                    minus = net.td_loss_and_grads(data, rows, targets)[0]
                    array[index] = old
                    self.assertAlmostEqual((plus - minus) / 2e-6, lookup[key][index], places=6)

    def test_only_the_taken_option_receives_a_td_error(self):
        rng = np.random.default_rng(1)
        data, rows = self.toy_batch(rng)
        net = dqn.DQNNet(rng, 12)
        targets = net.predict(data)[rows] + 5.0
        zeroed = copy.deepcopy(data)
        zeroed["x"][[i for i in range(10) if i not in rows]] = 0.0  # untaken options must not matter
        a = net.td_loss_and_grads(data, rows, targets)[0]
        b = net.td_loss_and_grads(zeroed, rows, targets)[0]
        self.assertAlmostEqual(a, b, places=12)

    def test_next_state_max_ignores_other_decisions(self):
        # reduceat over the next-state groups takes each decision's own legal maximum.
        values = np.array([1.0, 5.0, 2.0, -1.0, -3.0])
        starts = np.array([0, 3])
        self.assertEqual(list(np.maximum.reduceat(values, starts)), [5.0, -1.0])

    def test_transitions_chain_decisions_and_end_with_the_outcome(self):
        steps = [{"x": np.zeros((2, 1)), "s": np.zeros(1), "a": 0, "phi": 0.0},
                 {"x": np.ones((3, 1)), "s": np.zeros(1), "a": 1, "phi": 0.25}]
        out = dqn.transitions_from(steps, 1.0)
        self.assertFalse(out[0]["done"])
        self.assertIs(out[0]["nx"], steps[1]["x"])
        self.assertTrue(out[1]["done"])
        self.assertAlmostEqual(out[1]["r"], 1.0 - 0.25)
        self.assertAlmostEqual(out[0]["r"], dqn.GAMMA * 0.25)

    def test_saved_td_artifacts_load_and_play_valid_moves(self):
        one = DQNModel(FOLDER / "a_s1_dqn.json")
        two = DuelingDQNModel(FOLDER / "a_s2_dqn.json")
        for row in sample_rows(20):
            observation = row["observation"]
            count = len(observation["select"]["option"])
            for model in (one, two):
                action = choose_action(model, observation)
                self.assertEqual(len(action), 1)
                self.assertTrue(0 <= action[0] < count)
        for name, model_id in (("a_s1_dqn.json", "A-S1-DQN"), ("a_s2_dqn.json", "A-S2-DQN")):
            parameters = artifact(name)
            self.assertEqual(parameters["model_id"], model_id)
            self.assertIn("DQN: replay buffer, target network", parameters["training"]["method"])


if __name__ == "__main__":
    unittest.main()
