"""Independent oracles for constructed arithmetic and data-contract fixtures."""

import math
import unittest
import warnings
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext
from fractions import Fraction

from chronofy.temporal._survival.curves import (
    Curve,
    Mixture,
    NoSupport,
    Steps,
    days,
    identity,
    log_mass,
)
from chronofy.temporal._survival.fit import Development, Estimate, Followup, Model, fit
from chronofy.temporal._survival.logic import Notice, Query, Stamp, Version, score

ORIGIN = datetime(2000, 1, 1, tzinfo=timezone.utc)
TICK = timedelta(microseconds=1)
TICKS = 86_400_000_000


def stamp(when):
    return Stamp("catalog", "fixture://check", when, when, when)


VERSION = Version("v", "book", "on", "shelf", "display", ORIGIN, stamp(ORIGIN))


def model(curve):
    est = Estimate(Mixture([curve], [1]), 1)
    return Model(ORIGIN, est, [["display", est]], [[["display", "catalog"], est]])


def decimal_s(curve, day):
    """Direct survival formula, without binary64 logs or production helpers."""
    age, scale, shape = map(Decimal.from_float, (float(day), curve.scale, curve.shape))
    if curve.family == "power":
        return (1 + age / scale) ** (-shape)
    if curve.family == "weibull":
        return (-((age / scale) ** shape)).exp()
    if curve.family == "linear":
        return max(Decimal(0), 1 - age / scale)
    raise AssertionError(curve)


class Arithmetic(unittest.TestCase):
    def test_equal_rounded_logs_preserve_distinct_stored_values(self):
        x = math.exp(-100)
        u = math.ulp(x)
        tail = [x, x - u, x - 2 * u]
        self.assertEqual(len(set(map(math.log, tail))), 1)
        steps = Steps("tail", [0, 1, 2, 3], [1, *tail])
        ttl = Curve("ttl", 3)
        self.assertEqual(log_mass(steps, 1, 3), math.log(2 * u))
        self.assertEqual(Mixture([steps], [1]).conditional(2, 1, 3), 0.5)
        a, b, c = map(Fraction, tail)
        expected = (b - c + Fraction(u)) / (a - c + Fraction(u))
        self.assertEqual(expected, Fraction(2, 3))
        for bank, weights in [([steps, ttl], [1, u]), ([ttl, steps], [u, 1])]:
            m = Mixture(bank, weights)
            self.assertAlmostEqual(m.conditional(2, 1, 3), float(expected), places=14)
            self.assertAlmostEqual(m.log_mass(1, 3), math.log(3 * u), places=12)

    def test_overflowing_ratio_is_not_zero_survival(self):
        for family in ("power", "weibull"):
            with self.subTest(family=family), localcontext() as ctx:
                ctx.prec = 85
                c = Curve(family, 1e-310, 0.001)
                m = Mixture([c], [1])
                first, second = decimal_s(c, 1), decimal_s(c, 2)
                self.assertAlmostEqual(m.survival(1), float(first), places=14)
                self.assertAlmostEqual(m.conditional(2, 1), float(second / first), places=14)
                self.assertAlmostEqual(log_mass(c, 1, 2), float((first - second).ln()), places=12)

    def test_adjacent_floats_match_direct_decimal_formula(self):
        t = math.nextafter(1, math.inf)
        r = math.nextafter(t, math.inf)
        for c in (Curve("weibull", 1, 2.5), Curve("power", 2, 3), Curve("linear", 2)):
            with self.subTest(curve=c), localcontext() as ctx:
                ctx.prec = 85
                left, target, right = (decimal_s(c, x) for x in (1, t, r))
                expected = (target - right) / (left - right)
                actual = Mixture([c], [1]).conditional(t, 1, r)
                self.assertAlmostEqual(actual, float(expected), places=13)
                self.assertAlmostEqual(log_mass(c, 1, r), float((left - right).ln()), places=12)

    def test_tiny_hazards_keep_relative_interval_sizes(self):
        t, r = 1 + 2**-52, 1 + 2**-51
        shape = 10**15
        curve = Curve("weibull", 1e100, shape)
        # H(R) < 10**(-10**16). At this precision the mass ratio reduces
        # to a ratio of hazard increments, cancelling the common scale.
        with localcontext() as ctx:
            ctx.prec = 85
            h_t, h_r = (Decimal.from_float(x) ** shape for x in (t, r))
            expected = (h_r - h_t) / (h_r - 1)
            self.assertAlmostEqual(
                Mixture([curve], [1]).conditional(t, 1, r), float(expected), places=13
            )

    def test_extreme_finite_increments(self):
        # Absolute exp(-H(L)) vanishes yet the conditional is interior.
        m = Mixture([Curve("weibull", 1)], [1])
        left = 2**52
        self.assertAlmostEqual(m.conditional(left + 1, left, left + 2), 1 / (math.e + 1))
        # scale + left overflows but the power increment is log(2.5/2).
        m = Mixture([Curve("power", 1e308)], [1])
        self.assertAlmostEqual(m.conditional(1.5e308, 1e308), 0.8)
        # The raw power ratio underflows. Multiplication by shape restores it.
        c = Curve("power", 1e308, 1e308)
        self.assertTrue(math.isclose(-c.log_s(1e-30), 1e-30, rel_tol=2e-13))

    def test_unresolved_component_mass_does_not_reweight_other_evidence(self):
        extreme = Curve("weibull", 1e-310, 2)
        other = Curve("ttl", 3)
        with self.assertRaises(NoSupport):
            Mixture([extreme, other], [1, 1]).conditional(2, 1, 3)
        with self.assertRaises(NoSupport):
            Mixture([extreme, other], [math.ulp(0.0), 1e308])
        self.assertEqual(Mixture([extreme, other], [0, 1]).conditional(2, 1, 3), 1)
        self.assertEqual(Mixture([Curve("invariant"), other], [1, 1]).conditional(2, 1, 3), 1)


class Timestamps(unittest.TestCase):
    def test_days_from_integer_microseconds_with_offset(self):
        end = (ORIGIN + timedelta(milliseconds=302400)).astimezone(timezone(timedelta(hours=9)))
        self.assertEqual(days(end, ORIGIN), 0.0035)
        self.assertEqual(days(end, ORIGIN, exact=True), 0.0035)
        with self.assertRaises(ValueError):
            days(ORIGIN, end, exact=True)

    def test_declared_short_decimal_and_integer_ticks(self):
        for tick in (1, 7, 9, 32_801, 302_400_000, 30 * TICKS + 7):
            raw = tick / TICKS
            for duration in (math.nextafter(raw, -math.inf), raw, math.nextafter(raw, math.inf)):
                limit = math.ceil(Fraction(str(duration)) * TICKS)
                for curve in (Curve("ttl", duration), Steps("expiry", [0, duration], [1, 0])):
                    fitted = model(curve)
                    self.assertEqual(fitted.pooled.curve.survival(duration), 0)
                    for k in (limit - 1, limit, limit + 1):
                        at = ORIGIN + k * TICK
                        self.assertEqual(
                            score(VERSION, [], Query(at, at), fitted).score, float(k < limit)
                        )

    def test_timestamp_prediction_matches_explicit_ttl(self):
        from chronofy import TemporalFact
        from chronofy.temporal import TTLDecay
        from chronofy.temporal._snapshot import snapshot
        from chronofy.temporal.adaptive import LearnedDecay

        fact = TemporalFact(content="fixture", timestamp=ORIGIN, source_quality=1.0)
        for duration, center in ((0.0035, 302_400_000), (7 / TICKS, 7)):
            ttl = TTLDecay(duration)
            for c in (Curve("ttl", duration), Steps("expiry", [0, duration], [1, 0])):
                adapter = LearnedDecay.from_json(snapshot(model(c)))
                for offset in (-1000, -1, 0, 1, 1000):
                    if center + offset < 0:
                        continue
                    at = ORIGIN + (center + offset) * TICK
                    self.assertEqual(
                        adapter.predict(VERSION, Query(at, at)).score, ttl.compute(fact, at)
                    )

    def test_unrecoverable_tick_isolated_before_fitting(self):
        base = ORIGIN + timedelta(days=65536)
        left, right = base + 2 * TICK, base + 3 * TICK
        self.assertEqual(days(base, ORIGIN, exact=True), 65536)
        self.assertEqual(days(left, ORIGIN), days(right, ORIGIN))
        with self.assertRaises(NoSupport):
            days(left, ORIGIN, exact=True)
        row = Followup("a", "b", "c", "d", "e", ORIGIN, left, right, right, "dev_fit")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertRaisesRegex(NoSupport, "microsecond"):
                fit(Development((row,), right))

    def test_unrecoverable_tick_does_not_create_a_witness(self):
        left = ORIGIN + timedelta(days=65536, microseconds=2)
        right = left + TICK
        fitted = model(Curve("power", 4))
        alive = Notice("v", "alive", left, stamp(left))
        absent = Notice("v", "absent", right, stamp(right))
        for notices, when, policy in (
            ([alive], right, fitted),
            ([], left, fitted),
        ):
            d = score(VERSION, notices, Query(when, right), policy)
            self.assertEqual((d.reason, d.score), ("unsupported_interval", 0))
        self.assertEqual(score(VERSION, [alive], Query(left, right), fitted).reason, "attested")
        self.assertEqual(score(VERSION, [absent], Query(right, right), fitted).reason, "retired")


class FrozenPolicy(unittest.TestCase):
    def test_detach_all_nested_tables_before_hashing(self):
        pooled, short = (model(c).pooled for c in (Curve("invariant"), Curve("ttl", 1)))
        key = ["a", "one"]
        typed = [["b", short], ["a", pooled]]
        local = [[key, short]]
        m = Model(ORIGIN, pooled, typed, local)
        original_id = m.model_id
        reordered = Model(ORIGIN, pooled, typed[::-1], local)
        self.assertEqual(m, reordered)
        typed[0][1] = pooled
        typed.append(["extra", short])
        key[0] = "extra"
        local[0][1] = pooled
        local.clear()
        self.assertEqual(m.model_id, original_id)
        self.assertEqual(m.choose("b", "one", ORIGIN).survival(2), 0)
        self.assertEqual(m.choose("a", "one", ORIGIN).survival(2), 0)
        self.assertEqual(m.choose("extra", "one", ORIGIN).survival(2), 1)
        with self.assertRaises(AttributeError):
            m.typed.append(("extra", short))
        with self.assertRaises(FrozenInstanceError):
            m.pooled.curve.curves[0].shape = 2
        for changes in (
            {"local": ()},
            {"typed": ()},
            {"freeze": ORIGIN + TICK},
            {"pooled": short},
        ):
            self.assertNotEqual(replace(m, **changes).model_id, original_id)

    def test_malformed_keys_or_values_are_never_hashed(self):
        m = model(Curve("invariant"))
        e = m.pooled
        for kw in (
            {"pooled": []},
            {"typed": [["key", e], ["key", e]]},
            {"typed": [["a"]]},
            {"typed": [["a", {}]]},
            {"typed": {}},
            {"local": [["ab", e]]},
            {"local": m.local * 2},
            {"local": [[["a", "\ufeff\u0085"], e]]},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(m, **kw)
        for kw in ({"curve": []}, {"n": True}, {"iterations": -1}, {"gap": math.nan}):
            with self.assertRaises(ValueError):
                replace(e, **kw)

    def test_development_copies_exclusions_and_episode_containers(self):
        end = ORIGIN + TICK
        row = Followup("a", "b", "c", "d", "e", ORIGIN, end, None, end, "dev_fit")
        rows, excluded = [row], {"held-out"}
        dev = Development(rows, end, excluded, excluded, excluded, excluded)
        rows.clear()
        excluded.add("a")
        self.assertEqual(dev.episodes, (row,))
        for table in (
            dev.excluded_entities,
            dev.excluded_kinds,
            dev.excluded_sources,
            dev.excluded_episodes,
        ):
            self.assertIsInstance(table, frozenset)
            self.assertEqual(table, {"held-out"})
        with self.assertRaises(ValueError):
            replace(dev, excluded_sources="d")
        with self.assertRaises(ValueError):
            replace(dev, excluded_entities=["\ufeff"])

    def test_identifier_policy(self):
        for value in ("", "\ufeff", "\u0085", "\u00a0 \u2003\t\ufeff\u0085", None, True, []):
            with self.assertRaises(ValueError):
                identity(value)
        self.assertEqual(identity("\ufeffa\u0085"), "\ufeffa\u0085")
