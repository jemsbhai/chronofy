"""Integration of fitted decay with registered curves and Chronofy filters."""

import unittest
from math import isclose

from chronofy.temporal._survival.curves import Mixture, freeze_chronofy
from chronofy.temporal._survival.fit import fit
from chronofy.temporal._survival.logic import Notice, Stamp, Version

from .fixtures import day, fixture_dev


class BridgeTests(unittest.TestCase):
    def test_registry_signed_grid(self):
        from chronofy.temporal import DecayRegistry, EnsembleDecay

        registry = DecayRegistry()
        registry.register_function("ramp", 1, lambda f, t: max(0.0, 1 - f.age_at(t) / 20))
        ttl = registry.build({"name": "ttl", "version": 1, "params": {"default_ttl": 7}})
        ramp = registry.build({"name": "ramp", "version": 1, "params": {}})
        bank = [ttl, ramp, EnsembleDecay([ttl, ramp], [1.0, 2.0])]
        tables = [
            freeze_chronofy(b, name=name, kind="short", grid=range(160))
            for b, name in zip(bank, ["ttl:1", "ramp:1", "mix:1"])
        ]
        m = Mixture(tables[:2], (1, 2))
        ref = Mixture(tables[-1:], (1.0,))
        for t in range(160):
            self.assertAlmostEqual(m.survival(t), ref.survival(t))
        self.assertEqual(m.survival(20), 0.0)
        # Include a smooth positive tail for intervals past the sampled grid.
        from chronofy.temporal._survival.curves import Curve

        learned = fit(fixture_dev(), (*tables[:2], Curve("power", 20)))
        self.assertTrue(isclose(sum(learned.pooled.curve.weights), 1.0))

    def test_scoring_contract(self):
        from chronofy import DecayFunction, EpistemicFilter, TemporalFact
        from chronofy.temporal import AsOfDecay, TemporalWindow, TTLDecay
        from chronofy.temporal._survival.bridge import AdaptiveDecay

        v = Version(
            "v1",
            "a",
            "p",
            "b",
            "short",
            day(0),
            Stamp("x", "fixture://e", day(1), day(2), day(3)),
            0.6,
        )
        notice = Notice("v1", "ends", day(8), Stamp("x", "fixture://end", day(3), day(3), day(3)))
        f = TemporalFact(
            content="fixture",
            timestamp=day(1),
            publication_timestamp=day(2),
            source="x",
            source_quality=0.6,
            fact_type="short",
        )
        model = fit(fixture_dev())
        for t, k in ((1, 2), (1, 3), (7, 11), (8, 11)):
            backend = AdaptiveDecay(
                model=model, valid_at=day(t), notices=[notice], version_for=lambda fact: v
            )
            ref = AsOfDecay(
                TTLDecay(None),
                valid_at=day(t),
                window_for=lambda fact: TemporalWindow(day(0), day(8), day(3)),
            )
            self.assertIsInstance(backend, DecayFunction)
            self.assertEqual(backend.is_eligible(f, day(k)), ref.is_eligible(f, day(k)))
            self.assertEqual(backend.compute_batch([f], day(k)), [ref.compute(f, day(k))])
            self.assertEqual(
                EpistemicFilter(backend, threshold=0.1).filter([f], day(k)),
                [f] if 3 <= k and t < 8 else [],
            )
        with self.assertRaises(ValueError):
            backend.compute(f.model_copy(update={"publication_timestamp": None}), day(11))
