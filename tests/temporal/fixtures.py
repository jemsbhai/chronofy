"""Library shelf software fixtures for fit, prediction, calibration and withdrawal."""

import json
from datetime import datetime, timedelta, timezone

from chronofy.temporal.adaptive import (
    Development,
    Followup,
    LearnedDecay,
    Stamp,
    Version,
)


def day(n: int) -> datetime:
    return datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=n)


def cohort() -> Development:
    """Three earlier shelf assignments with two losses and one right-censored spell."""
    episodes = tuple(
        Followup(
            f"episode-{i}",
            f"item-{i}",
            "display",
            source,
            f"fixture://{i}",
            day(-50),
            day(left - 50),
            day(right - 50) if right else None,
            day(-1),
            "dev_fit",
        )
        for i, (source, left, right) in enumerate(
            [("catalog", 1, 4), ("desk", 14, 30), ("catalog", 30, None)]
        )
    )
    return Development(episodes, day(0), excluded_entities=frozenset({"atlas"}))


def evidence() -> tuple[Version, Version]:
    witness = Stamp("catalog", "fixture://room", day(1), day(2), day(3))
    return (
        Version("a1", "atlas", "on", "shelf", "display", day(1), witness, 0.8),
        Version("s1", "shelf", "in", "gallery", "location", day(1), witness, 0.9),
    )


def fixture_dev() -> Development:
    # One distinct, explicitly fabricated episode per record.
    rows = (
        ("short", "x", 0, 4),
        ("short", "x", 2, 8),
        ("short", "y", 3, None),
        ("short", "y", 6, 9),
        ("long", "x", 60, None),
        ("long", "y", 100, 129),
        ("long", "x", 150, None),
        ("long", "x", 70, 125),
    )
    return Development(
        tuple(
            Followup(
                f"fixture-{i}",
                f"e{i}",
                k,
                s,
                f"fixture://{i}",
                day(-200),
                day(lo - 200),
                None if r is None else day(r - 200),
                day(-1),
                "dev_fit",
            )
            for i, (k, s, lo, r) in enumerate(rows)
        ),
        day(0),
    )


def curve(family, scale, shape=1):
    return dict(family=family, scale=scale, shape=shape)


def frozen(bank, weights):
    e = dict(weights=weights, n=1, iterations=0, gap=0.0)
    data = dict(
        schema="chronofy.survival",
        version=1,
        freeze="2024-01-01T00:00:00.000000Z",
        bank=bank,
        pooled=e,
        typed=[dict(kind="display", estimate=e)],
        local=[dict(kind="display", source="catalog", estimate=e)],
    )
    return LearnedDecay.from_json(json.dumps(data))
