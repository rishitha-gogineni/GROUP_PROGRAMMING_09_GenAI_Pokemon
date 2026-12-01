"""Tests for B-C1 (linear scorer) and B-C2 (MLP) on synthetic vectors (no engine).

Fitting needs numpy; those tests are skipped without it. Loading and scoring
are standard library only, as in the Kaggle agent.
"""

import importlib.util
import math
import random
import tempfile
import unittest
from pathlib import Path

from team_b.src.models.chelsi import model_1, model_2

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def c1_state(group: int, flags=(0, 0, 0, 0)) -> list[float]:
    g = [0.0] * model_1.N_GROUPS
    g[group] = 1.0
    return g + [float(f) for f in flags]


def c1_option(rng: random.Random) -> list[float]:
    opt = [0.0] * model_1.N_OPTION
    opt[rng.randrange(model_1.N_OPTION_TYPES)] = 1.0
    opt[rng.randrange(18, 25)] = 1.0          # card type
    for i in range(49, 59):
        opt[i] = rng.random()
    return opt


class LinearScorerTests(unittest.TestCase):
    def test_row_length_and_bad_input(self):
        rng = random.Random(0)
        self.assertEqual(len(model_1.make_row(c1_state(0), c1_option(rng))), model_1.N_FEATURES)
        with self.assertRaises(ValueError):
            model_1.make_row([1.0], c1_option(rng))

    def test_untrained_model_is_safe(self):
        m = model_1.Model()
        self.assertEqual(m.score_options(c1_state(0), [c1_option(random.Random(1))] * 2), [0.0, 0.0])
        self.assertEqual(m.score_options(c1_state(0), []), [])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_context_interaction_flips_ranking(self):
        """Gain context (group 7): prefer high feature 49. Minimise context (group 4):
        prefer LOW feature 49. Only state x option interactions can learn both."""
        rng = random.Random(0)
        rows, y = [], []
        for _ in range(300):
            for group, sign in ((7, 1.0), (4, -1.0)):
                state = c1_state(group)
                for _ in range(4):
                    opt = c1_option(rng)
                    rows.append(model_1.make_row(state, opt))
                    y.append(sign * 10.0 * opt[49])
        m = model_1.Model(l2=0.01).fit(rows, y)
        lo, hi = c1_option(rng), c1_option(rng)
        lo[49], hi[49] = 0.1, 0.9
        gain = m.score_options(c1_state(7), [lo, hi])
        minimise = m.score_options(c1_state(4), [lo, hi])
        self.assertGreater(gain[1], gain[0])
        self.assertGreater(minimise[0], minimise[1])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_save_load_roundtrip(self):
        rng = random.Random(2)
        rows = [model_1.make_row(c1_state(rng.randrange(8)), c1_option(rng)) for _ in range(200)]
        y = [rng.random() for _ in rows]
        m = model_1.Model(l2=1.0).fit(rows, y)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "B-C1.json"
            m.save(path)
            loaded = model_1.Model.load(path)
        state, opts = c1_state(3), [c1_option(rng) for _ in range(5)]
        for a, b in zip(m.score_options(state, opts), loaded.score_options(state, opts)):
            self.assertAlmostEqual(a, b, places=3)


class MLPTests(unittest.TestCase):
    def test_untrained_model_is_safe(self):
        m = model_2.Model()
        self.assertEqual(m.score_options([0.1], [[1.0], [2.0]]), [0.0, 0.0])
        self.assertEqual(m.score_options([0.1], []), [])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_learns_nonlinear_interaction(self):
        """Best option depends on the sign of a state number (XOR-like rule)."""
        rng = random.Random(0)

        def sample(n):
            rows, y = [], []
            for _ in range(n):
                s = rng.uniform(-1, 1)
                for _ in range(3):
                    o = rng.uniform(-1, 1)
                    rows.append(model_2.make_row([s], [o]))
                    y.append(100.0 * s * o)
            return rows, y

        tr, ytr = sample(600)
        va, yva = sample(100)
        m = model_2.Model(hidden=(16, 8), epochs=80, lr=3e-3, batch_size=64, seed=0).fit(tr, ytr, va, yva)
        self.assertLess(m.history[m.best_epoch - 1]["val_mse"], 0.2 * sum(v * v for v in yva) / len(yva))
        self.assertGreater(*m.score_options([0.8], [[0.9], [-0.9]]))
        self.assertGreater(*m.score_options([-0.8], [[-0.9], [0.9]]))

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "B-C2.json"
            m.save(path)
            loaded = model_2.Model.load(path)
        scores = loaded.score_options([0.5], [[0.2], [-0.4], [0.7]])
        self.assertTrue(all(math.isfinite(s) for s in scores))
        for a, b in zip(m.score_options([0.5], [[0.2], [-0.4], [0.7]]), scores):
            self.assertAlmostEqual(a, b, places=2)


if __name__ == "__main__":
    unittest.main()
