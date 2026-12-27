"""Fabricated software fixtures only. No benchmark claims."""

import math
import unittest
from dataclasses import replace
from datetime import timedelta, timezone

from chronofy.temporal._survival.calibration import Outcome, calibrate
from chronofy.temporal._survival.curves import Curve, Mixture
from chronofy.temporal._survival.fit import Estimate, Model, fit
from chronofy.temporal._survival.logic import Notice, Query, Stamp, Version, path, score

from .fixtures import day, fixture_dev


def stamp(obs, pub=None, seen=None):
    pub = obs if pub is None else pub
    return Stamp("x", "fixture://s", day(obs), day(pub), day(pub if seen is None else seen))


def event(kind, t, k, uid="v"):
    return Notice(uid, kind, None if t is None else day(t), stamp(k))


def single(c):
    return Model(day(0), Estimate(Mixture((c,), (1,)), 0))


EXP = single(Curve("weibull", 10))
V = Version("v", "a", "p", "b", "short", day(-1), stamp(0), 0.8)
W = Version("w", "b", "r", "c", "long", day(1), stamp(2), 0.7)


def decide(t, k, notices=(), v=V, m=EXP):
    return score(v, notices, Query(day(t), day(k)), m)


def chain(versions=(V, W), targets=(1, 2), cutoff=5, notices=(), model=EXP, func=("p",)):
    return path(versions, [day(t) for t in targets], day(cutoff), notices, model, functional=func)


class SnapshotTests(unittest.TestCase):
    def test_timezone_and_causal_order(self):
        shifted = day(1).astimezone(timezone(timedelta(hours=-5)))
        self.assertEqual(Query(shifted, day(1)).target, day(1))
        for call in [
            lambda: Query(day(1), day(0)),
            lambda: Query(day(1).replace(tzinfo=None), day(2)),
            lambda: stamp(3, 1, 4),
            lambda: stamp(2, 3, 1),
            lambda: replace(V, effective_from=day(1)),
            lambda: event("alive", 5, 4),
            lambda: event("absent", 5, 4),
            lambda: event("withdrawn", 5, 5),
            lambda: replace(V, quality=2),
        ]:
            with self.assertRaises(ValueError):
                call()

    def test_distinct_effective_observation_publication_availability(self):
        v = replace(V, evidence=stamp(2, 4, 7))
        for k in (1, 3, 5, 6):
            self.assertFalse(decide(0, k, v=v).admissible)
        self.assertEqual(decide(-1, 7, v=v).score, 0.8)
        self.assertFalse(decide(-2, 8, v=v).admissible)
        self.assertAlmostEqual(decide(3, 8, v=v).score, 0.8 * math.exp(-0.1))
        self.assertEqual(decide(3, 8, v=v).score, decide(3, 20, v=v).score)

    def test_delayed_exact_end_no_future_leakage(self):
        end = Notice("v", "ends", day(5), stamp(2, 4, 9))
        for i in range(0, 9):
            self.assertEqual(decide(i, 8), decide(i, 8, [end]))
        self.assertTrue(decide(5, 8, [end]).usable)
        self.assertEqual(decide(4, 9, [end]).score, 0.8)
        self.assertFalse(decide(5, 9, [end]).usable)
        self.assertEqual(decide(6, 10, [end]).reason, "retired")
        self.assertEqual(decide(6, 10), decide(6, 10, [replace(end, version_id="other")]))

    def test_explicit_supersession_wins_even_with_invariance(self):
        old = replace(V, invariant=True)
        self.assertEqual(decide(500, 500, v=old).score, 0.8)
        for n in (event("ends", 10, 4), event("absent", 10, 14), event("withdrawn", None, 15)):
            self.assertEqual(decide(10, 16, [n], v=old).score, 0.0)
            self.assertFalse(decide(10, 16, [n], v=old).admissible)
        self.assertFalse(decide(4, 16, [event("withdrawn", None, 15)]).admissible)
        self.assertEqual(
            decide(4, 14, [event("absent", 10, 14)], v=old).reason, "unsupported_invariance"
        )

    def test_bracket_not_exact_supersession_and_renewal(self):
        notices = [event("alive", 2, 3), event("absent", 8, 9)]
        self.assertAlmostEqual(decide(5, 8, notices).score, 0.8 * math.exp(-0.3))
        expected = 0.8 * (math.exp(-0.5) - math.exp(-0.8)) / (math.exp(-0.2) - math.exp(-0.8))
        self.assertAlmostEqual(decide(5, 9, notices).score, expected)
        self.assertEqual(decide(2, 9, notices).score, 0.8)
        self.assertFalse(decide(8, 9, notices).admissible)
        self.assertEqual(decide(4, 9, notices + notices), decide(4, 9, notices[::-1]))
        self.assertEqual(
            decide(5, 9, notices, m=single(Curve("ttl", 18))).reason, "unsupported_interval"
        )

    def test_internal_conflicts_fail_closed(self):
        for pair in (
            [event("alive", 4, 4), event("absent", 4, 5)],
            [event("ends", 4, 4), event("ends", 5, 5)],
            [event("ends", 8, 4), event("absent", 5, 5)],
        ):
            self.assertEqual(decide(2, 8, pair).reason, "inconsistent")
            self.assertFalse(decide(4, 8, pair).usable)
        self.assertFalse(decide(1, 2, v=replace(V, quality=0)).usable)

    def test_models_respect_gate_and_fixed_snapshot_monotonicity(self):
        for model in (EXP, fit(fixture_dev())):
            for events in (
                [event("ends", 8, 10)],
                [event("absent", 8, 10)],
                [event("alive", 3, 3), event("absent", 8, 10)],
            ):
                last = 0.8
                for t in range(11):
                    d = decide(t, 10, events, m=model)
                    self.assertTrue(0 <= d.score <= last + 1e-12)
                    last = d.score
                    if t >= 8:
                        self.assertFalse(d.admissible)
                        self.assertEqual(d.score, 0.0)


class ChainTests(unittest.TestCase):
    def test_separate_targets_and_clock(self):
        end = event("ends", 2, 4)
        self.assertTrue(chain(notices=[end]).usable)
        self.assertFalse(chain(targets=(2, 2), notices=[end]).usable)
        self.assertFalse(chain(targets=(1, 0)).usable)
        self.assertEqual(chain((W, V), (2, 2)).reason, "broken_join")
        with self.assertRaises(ValueError):
            chain(targets=(1,))

    def test_frechet_dependence_and_duplicate(self):
        result = chain(targets=(0, 2))
        self.assertAlmostEqual(result.lower, 0.5)
        self.assertEqual(result.upper, 0.7)
        self.assertLess(result.lower, 0.8 * 0.7)
        self.assertGreater(result.upper, 0.8 * 0.7)
        loop = replace(V, value="a")
        both = chain((loop, loop), (0, 1))
        self.assertAlmostEqual(both.lower, decide(1, 5).score)
        self.assertAlmostEqual(both.upper, both.lower)

    def test_functional_conflict_and_touching_half_open_spells(self):
        a = replace(V, value="a")
        b = replace(V, version_id="b", effective_from=day(3), evidence=stamp(3))
        self.assertEqual(chain((a, b), (4, 5)).reason, "conflict")
        self.assertTrue(chain((a, b), (4, 5), func=()).usable)
        self.assertEqual(chain((a, b), (2, 3), notices=[event("alive", 3, 4)]).reason, "conflict")
        self.assertTrue(chain((a, b), (2, 3), notices=[event("ends", 3, 3)]).usable)
        # A different value alone is not an adjudicated absence.
        plain = chain((a, b), (2, 3))
        linked = chain((a, b), (2, 3), notices=[event("absent", 3, 3)])
        self.assertGreater(plain.upper, linked.upper)

    def test_collision_only_after_visibility(self):
        b = replace(W, version_id="v")
        with self.assertRaises(ValueError):
            chain((V, b))
        self.assertEqual(chain((V, replace(b, evidence=stamp(7)))).reason, "unavailable")


class CalibrationTests(unittest.TestCase):
    def test_mask_after_mapping_and_separate_targets(self):
        for target, good, later, bad in [
            ("fact", decide(1, 5), decide(3, 10), decide(3, 10, [event("ends", 2, 4)])),
            ("joint", chain(), chain(cutoff=10), chain(cutoff=10, notices=[event("ends", 1, 3)])),
        ]:
            o = Outcome("id", "dev_cal", day(5), day(6), good, True)
            m = calibrate([o], target=target, fitted_at=day(0), freeze=day(7))
            self.assertEqual(m.predict(later, day(10)), 1.0)
            self.assertIsNone(m.predict(bad, day(10)))
            with self.assertRaises(ValueError):
                m.predict(good, day(5))
            with self.assertRaises(ValueError):
                m.predict(later, day(11))
            with self.assertRaises(ValueError):
                m.predict(chain(cutoff=10) if target == "fact" else decide(1, 10), day(10))

    def test_holdout_and_clock_checks(self):
        o = Outcome("id", "dev_cal", day(5), day(6), decide(1, 5), True)
        for os in (
            [o, o],
            [replace(o, split="test")],
            [replace(o, known_as_of=day(4))],
            [replace(o, label_available=day(8))],
            [replace(o, correct=None)],
        ):
            with self.assertRaises(ValueError):
                calibrate(os, target="fact", fitted_at=day(0), freeze=day(7))

    def test_two_calibrated_predictions_can_average_badly(self):
        y = (0.0, 1.0)

        def calibrated(values):
            return all(
                sum(t for t, v in zip(y, values) if v == p) / values.count(p) == p
                for p in set(values)
            )

        self.assertTrue(calibrated(y))
        self.assertTrue(calibrated((0.5, 0.5)))
        self.assertFalse(calibrated((0.25, 0.75)))
