"""Synthetic regression checks for inference, fitting and negative controls."""

import math
import random
import unittest
from dataclasses import replace

from chronofy.temporal._survival.curves import (
    Curve,
    Mixture,
    NoSupport,
    Steps,
    dictionary,
    normalize,
)
from chronofy.temporal._survival.fit import Development, _estimate, fit, pava

from .fixtures import day, fixture_dev


class Properties(unittest.TestCase):
    def test_simplex_and_rejections(self):
        self.assertEqual(normalize([1e308, 1e308]), (0.5, 0.5))
        for bad in ([], [0, 0], [-0.1, 1.1], [1, math.inf], [math.nan], [True]):
            with self.assertRaises(ValueError):
                normalize(bad)
        for bank, w in (((), ()), (dictionary(), (1,))):
            with self.assertRaises(ValueError):
                Mixture(bank, w)
        for args in (("ttl", 0), ("weibull", 2, -1), ("seasonal", 3)):
            with self.assertRaises(ValueError):
                Curve(*args)
        with self.assertRaises(TypeError):
            Mixture((lambda a: 2.0,), (1.0,))

    def test_frozen_steps_reject_increase_and_bad_origin(self):
        for grid, data in [
            ([0, 1, 2], [1, 0.5, 0.8]),
            ([0, 0], [1, 0]),
            ([0], [0.8]),
            ([1], [1]),
            ([0, 1], [1, float("nan")]),
            ([0, 1], [1, -1]),
        ]:
            with self.assertRaises(ValueError):
                Steps("fixture", grid, data)
        vals = [1, 0.25]
        s = Steps("ok", [0, 1], vals)
        vals[0] = 0.0
        self.assertEqual(s.log_s(0.99), 0.0)
        self.assertEqual(s.log_s(1), math.log(0.25))

    def test_range_monotone_random_weights(self):
        rng = random.Random(416)
        bank = dictionary() + (Curve("invariant"),)
        for _ in range(25):
            m = Mixture(bank, [rng.random() for _ in bank])
            self.assertEqual(m.survival(0), 1.0)
            self.assertAlmostEqual(math.fsum(m.weights), 1.0)
            for lo, r in ((0, None), (3, None), (3, 10), (175, 295)):
                last = 1.0
                for t in range(0, 360, 3):
                    y = m.conditional(t, lo, r)
                    self.assertTrue(0 <= y <= min(1.0, last + 1e-13))
                    last = y

    def test_posterior_reweights_and_right_censor(self):
        m = Mixture((Curve("ttl", 2), Curve("ttl", 8)), (1, 1))
        self.assertEqual(m.survival(2), 0.5)
        self.assertEqual(m.conditional(6, 3), 1.0)
        self.assertNotEqual(m.survival(6 - 3), m.conditional(6, 3))
        self.assertEqual(m.conditional(3, 0, 7), 0.0)
        self.assertEqual(m.conditional(7, 0, 7), 0.0)
        self.assertEqual(m.conditional(2, 2, 8), 1.0)
        with self.assertRaises(NoSupport):
            m.conditional(5, 3, 6)
        with self.assertRaises(NoSupport):
            m.conditional(9, 8)
        with self.assertRaises(ValueError):
            m.conditional(9, 8, 8)

    def test_tail_and_short_intervals(self):
        m = Mixture((Curve("weibull", 1),), (1,))
        self.assertEqual(m.survival(1000), 0)
        self.assertAlmostEqual(m.conditional(1001, 1000), math.exp(-1), places=12)
        actual = m.conditional(1000.000001, 1000.0, 1000.000002)
        self.assertAlmostEqual(actual, 0.49999975, places=6)

    def test_age_dependent_weights_counterexample(self):
        short, long = Curve("ttl", 1), Curve("ttl", 10)
        self.assertLess(math.exp(short.log_s(2)), math.exp(long.log_s(3)))
        self.assertEqual(Mixture((Curve("invariant"),), (1,)).survival(100000), 1.0)


class DevelopmentTests(unittest.TestCase):
    def test_hierarchy_backoff_and_order(self):
        dev = fixture_dev()
        m = fit(dev)
        self.assertEqual(m, fit(replace(dev, episodes=dev.episodes[::-1])))
        self.assertEqual(m.choose("unseen", "x", day(1)), m.pooled.curve)
        self.assertEqual(m.choose("long", "unseen", day(1)), dict(m.typed)["long"].curve)
        self.assertGreater(
            m.choose("long", "x", day(1)).survival(60), m.choose("short", "x", day(1)).survival(60)
        )
        for _, est in m.typed + m.local:
            self.assertLessEqual(est.gap, 1.0e-7)
            self.assertTrue(min(est.curve.weights) > 0.0)
        with self.assertRaises(ValueError):
            m.choose("long", "x", day(-1))

    def test_reject_leakage_and_duplicates(self):
        dev = fixture_dev()
        for kw in (
            {"freeze": day(-2)},
            {"excluded_entities": {"e0"}},
            {"excluded_sources": {"x"}},
            {"excluded_kinds": {"short"}},
            {"excluded_episodes": {"fixture-1"}},
            {"episodes": 2 * dev.episodes},
        ):
            with self.assertRaises(ValueError):
                replace(dev, **kw)
        for kw in (
            {"split": "test"},
            {"label_available": day(-201)},
            {"lost_by": day(-200)},
            {"lost_by": None},
        ):
            with self.assertRaises(ValueError):
                replace(dev.episodes[0], **kw)

    def test_shrinkage_has_hand_solved_optimum(self):
        # One failure by day 4, one confirmed at day 60. Components are deterministic.
        rows = fixture_dev().episodes
        prior = Mixture((Curve("ttl", 3), Curve("ttl", 100)), (0.25, 0.75))
        got = _estimate((rows[0], rows[4]), prior, 2.0)
        self.assertAlmostEqual(got.curve.weights[0], (1 + 2 * 0.25) / 4)
        with self.assertRaises(ValueError):
            _estimate((rows[0],), Mixture((Curve("ttl", 30),), (1.0,)), 1.0)
        with self.assertRaises(RuntimeError):
            _estimate((rows[0],), prior, 1.0, max_steps=1)

    def test_pava_ties_and_pooling(self):
        self.assertEqual(
            pava([(1, 1, 1), (1, 0, 1), (2, 0, 1), (3, 1, 1)]), ((1.0, 1 / 3), (3.0, 1.0))
        )
        with self.assertRaises(ValueError):
            Development((), day(0))
