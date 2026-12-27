"""Proof checks on hand-computed and enumerated synthetic values."""

import unittest
from dataclasses import replace
from itertools import product

from chronofy.temporal._survival.sensitivity import bounds

from .test_logic import V, W, chain, event


class SensitivityTests(unittest.TestCase):
    def test_tilting_and_source_single_application(self):
        p = chain()
        self.assertEqual(bounds(p), (p.lower, p.upper))
        previous = bounds(p)
        for g in (1.5, 2, 4, 16):
            low, high = bounds(p, g)
            self.assertLessEqual(low, previous[0])
            self.assertGreaterEqual(high, previous[1])
            self.assertLessEqual(high, W.quality)
            previous = (low, high)
        attested = chain(targets=(0, 2))
        self.assertEqual(bounds(attested, 100), bounds(attested))
        self.assertEqual(bounds(chain(notices=[event("ends", 1, 3)]), 10), (0.0, 0.0))
        with self.assertRaises(ValueError):
            bounds(attested, 0.9)

    def test_enumerated_shared_dependence(self):
        # Quantities p, q from two unconfirmed, unit-quality facts.
        a, b = replace(V, quality=1.0), replace(W, quality=1.0)
        p = chain((a, b), (3, 5))
        lo, hi = bounds(p, 2.0)
        for w1, w2 in product((0.5, 1.0, 2.0), repeat=2):
            x, y = (w * d.score / (1 - d.score + w * d.score) for d, w in zip(p.hops, (w1, w2)))
            for joint in (max(x + y - 1.0, 0.0), x * y, min(x, y)):
                self.assertLessEqual(lo - 1.0e-12, joint)
                self.assertLessEqual(joint, hi + 1.0e-12)
