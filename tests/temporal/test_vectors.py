"""The same declarative examples run under both runtimes."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from chronofy import TemporalFact
from chronofy.temporal import DecayRegistry

ROWS = json.loads((Path(__file__).parents[2] / "npm/test/vectors.json").read_text())


@pytest.mark.parametrize("row", ROWS, ids=[row["spec"]["name"] for row in ROWS])
def test_shared_reference_vectors(row):
    registry = DecayRegistry()
    curve = registry.from_json(registry.canonical_json(row["spec"]))
    cutoff = datetime(2024, 1, 1, tzinfo=timezone.utc)
    facts = [
        TemporalFact(
            content="Schedule",
            timestamp=cutoff - timedelta(milliseconds=ms),
            fact_type=row["type"],
            source_quality=row["q"],
        )
        for ms in row["ages_ms"]
    ]
    batch = curve.compute_batch(facts, cutoff)
    assert batch == [curve.compute(fact, cutoff) for fact in facts]
    assert batch == pytest.approx(row["expected"], abs=1e-12, rel=0)
