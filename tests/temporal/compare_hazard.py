"""Compare both hazard APIs to a Decimal oracle on fixed synthetic catalog examples."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext
from itertools import combinations_with_replacement
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chronofy.temporal.hazard import ContextualHazard

ROOT = Path(__file__).resolve().parents[2]
AS_OF = datetime(2025, 1, 2, 12, tzinfo=timezone.utc)
OBSERVED = AS_OF - timedelta(hours=1)
AVAILABLE = AS_OF - timedelta(milliseconds=1)
ENDS = tuple(hours * 3_600_000 for hours in (1, 6, 12, 24, 48))
PAIRS = tuple(combinations_with_replacement((0, *ENDS), 2))
TOLERANCE = 1e-12

# Manually counted admitted endpoints among 1, 6, 12, 24 and 48 hours.
# Observed at K-3h, the display reaches its 15h TTL at K+12h. A withdrawal
# disclosed after K cannot change any score made with knowledge frozen at K.
ADMITTED = {
    "quality_only": 5,
    "typed_ttl": 2,
    "valid_to_24h": 3,
    "valid_to_24h_plus_ms": 4,
    "withdrawn_at_k": 0,
    "withdrawn_after_k": 5,
    "combined": 2,
}

# Hand-set standardized logistic coefficients. No data are fitted.
# Each row contains an intercept followed by the four feature weights.
COEFFICIENTS = (
    (-2.0, 0.5, 0.25, 0.75, -0.5),
    (-1.5, -0.25, 0.625, 0.5, -0.375),
    (0.0, 0.375, -0.5, -0.25, 0.125),
    (-0.75, 0.5, 0.25, -0.375, 0.25),
    (-0.5, 0.125, 0.375, 0.25, 0.5),
)


@dataclass(frozen=True)
class Shelf:
    version_id: str
    recent_edits: int
    prior_replacements: int
    review_open: bool
    schedule_offset: float

    def values(self) -> dict[str, int | bool | float]:
        # Deliberately different from coefficient order. Bind values by field name.
        return {
            "schedule_offset": self.schedule_offset,
            "review_open": self.review_open,
            "prior_replacements": self.prior_replacements,
            "recent_edits": self.recent_edits,
        }


SHELVES = (
    Shelf("shelf_a", 3, 1, False, 2.0),
    Shelf("shelf_b", 3, 1, True, 2.0),
    Shelf("shelf_c", 0, 0, False, -4.0),
    Shelf("shelf_d", 7, 4, True, 11.0),
    Shelf("shelf_e", 2, 2, False, 0.5),
    Shelf("shelf_f", 5, 0, True, -1.25),
)


def declaration() -> dict[str, Any]:
    """Export the fixed parameters as a versioned, data-only model."""
    fields = (
        ("recent_edits", "count", "edits", 3, 2),
        ("prior_replacements", "count", "events", 1, 3),
        ("review_open", "flag", "indicator", 0, 1),
        ("schedule_offset", "real", "hours", 2, 6),
    )
    return {
        "schema": "chronofy.hazard",
        "version": 1,
        "model_id": "shelf_v1",
        "event": "replacement",
        "frozen_at": "2025-01-01T00:00:00.000Z",
        "feature_schema": {
            "name": "shelf",
            "version": 1,
            "fields": [
                dict(name=name, kind=kind, unit=unit, center=center, scale=scale)
                for name, kind, unit, center, scale in fields
            ],
        },
        "intervals": [
            dict(end_ms=end, intercept=row[0], weights=list(row[1:]))
            for end, row in zip(ENDS, COEFFICIENTS, strict=True)
        ],
    }


def reference(shelf: Shelf) -> dict[str, list[float]]:
    """Use named inputs directly, then divide high-precision survival probabilities."""
    with localcontext() as ctx:
        ctx.prec = 80
        edits = Decimal(shelf.recent_edits - 3) / 2
        prior = Decimal(shelf.prior_replacements - 1) / 3
        review = Decimal(int(shelf.review_open))
        schedule = (Decimal.from_float(shelf.schedule_offset) - 2) / 6
        hazards = []
        survival = {0: Decimal(1)}
        previous = Decimal(1)
        for end, row in zip(ENDS, COEFFICIENTS, strict=True):
            bias, a, b, c, d = map(Decimal.from_float, row)
            odds = (bias + a * edits + b * prior + c * review + d * schedule).exp()
            hazards.append(float(odds / (1 + odds)))
            previous /= 1 + odds
            survival[end] = previous
        return {
            "hazards": hazards,
            "survival": [float(survival[end]) for end in ENDS],
            "conditional": [float(survival[b] / survival[a]) for a, b in PAIRS],
            **{
                name: [
                    float(5 * survival[end] / 8) if i < admitted else 0.0
                    for i, end in enumerate(ENDS)
                ]
                for name, admitted in ADMITTED.items()
            },
        }


def python_prediction(model: ContextualHazard, shelf: Shelf) -> dict[str, list[float]]:
    from chronofy import TemporalFact
    from chronofy.temporal import TemporalWindow, TTLDecay
    from chronofy.temporal.hazard import FeatureSnapshot, Observation

    snapshot = FeatureSnapshot(
        feature_schema=model.feature_schema,
        version_id=shelf.version_id,
        as_of=AS_OF,
        values={
            name: Observation(
                value=value,
                observed_at=OBSERVED,
                available_at=AVAILABLE,
                source="catalog",
                reference=f"fixture://{shelf.version_id}/{name}",
            )
            for name, value in shelf.values().items()
        },
    )
    result = model.predict(snapshot)
    if tuple(result.ends_ms) != ENDS:
        raise ValueError(f"Unexpected Python endpoints for {shelf.version_id}")
    observed = AS_OF - timedelta(hours=3)
    fact = TemporalFact(
        content="The shelf is on display.",
        timestamp=observed,
        publication_timestamp=AS_OF - timedelta(hours=2),
        fact_type="display",
        source_quality=0.625,
        metadata={"version_id": shelf.version_id},
    )
    expiry = TTLDecay(default_ttl=None, ttl={"display": 15}, time_unit="hours")
    end = AS_OF + timedelta(hours=24)
    tick = timedelta(milliseconds=1)

    def window(
        valid_to: datetime | None = None, withdrawal: datetime | None = None
    ) -> TemporalWindow:
        return TemporalWindow(observed, valid_to, AS_OF, withdrawn_at=withdrawal)

    gates: dict[str, tuple[TemporalWindow, TTLDecay | None]] = {
        "quality_only": (window(), None),
        "typed_ttl": (window(), expiry),
        "valid_to_24h": (window(end), None),
        "valid_to_24h_plus_ms": (window(end + tick), None),
        "withdrawn_at_k": (window(withdrawal=AS_OF), None),
        "withdrawn_after_k": (window(withdrawal=AS_OF + tick), None),
        "combined": (window(end, AS_OF + tick), expiry),
    }
    return {
        "hazards": list(result.hazards),
        "survival": list(result.survival),
        "conditional": [result.conditional(a, b) for a, b in PAIRS],
        **{
            name: list(model.score(snapshot, fact, gate, ttl))
            for name, (gate, ttl) in gates.items()
        },
    }


def node_predictions(text: str) -> dict[str, Any]:
    payload = {
        "model": text,
        "observed_at": OBSERVED.isoformat(timespec="milliseconds"),
        "available_at": AVAILABLE.isoformat(timespec="milliseconds"),
        "as_of": AS_OF.isoformat(timespec="milliseconds"),
        "shelves": [dict(version_id=s.version_id, values=s.values()) for s in SHELVES],
        "pairs": PAIRS,
    }
    raw = subprocess.run(
        ["node", "npm/test/compare_hazard.cjs"],
        cwd=ROOT,
        input=json.dumps(payload, allow_nan=False),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    result: dict[str, Any] = json.loads(raw.stdout)
    return result


def main() -> None:
    from chronofy.temporal.hazard import ContextualHazard

    spec = declaration()
    model = ContextualHazard.from_json(json.dumps(spec, allow_nan=False))
    text = model.to_json()
    node = node_predictions(text)
    restored = ContextualHazard.from_json(node["model"])
    for wire in (text, node["model"], restored.to_json()):
        if json.loads(wire) != spec:
            raise ValueError("The synthetic logistic declaration changed during interchange")

    errors: dict[str, list[float]] = {"Python": [], "Node": [], "cross-runtime": []}
    for shelf, js in zip(SHELVES, node["predictions"], strict=True):
        if js["version_id"] != shelf.version_id or js["ends_ms"] != list(ENDS):
            raise ValueError(f"Unexpected Node version or endpoints for {shelf.version_id}")
        py = python_prediction(restored, shelf)
        for metric, expected in reference(shelf).items():
            for i, (target, p, n) in enumerate(zip(expected, py[metric], js[metric], strict=True)):
                label = f"{shelf.version_id} {metric}[{i}]"
                for value in (p, n):
                    if type(value) not in (int, float) or not 0 <= value <= 1:
                        raise ValueError(f"Invalid probability for {label} at {value!r}")
                if metric in ADMITTED and target == 0 and (p != 0 or n != 0):
                    raise ValueError(f"A closed gate leaked a positive score for {label}")
                for name, x, y in (
                    ("Python", p, target),
                    ("Node", n, target),
                    ("cross-runtime", p, n),
                ):
                    if not math.isclose(x, y, abs_tol=TOLERANCE, rel_tol=0):
                        raise ValueError(f"{name} mismatch for {label} with {x} versus {y}")
                    errors[name].append(abs(x - y))
    count = len(SHELVES)
    print(
        f"{count} synthetic versions, {count * len(ENDS)} hazards, {count * len(ENDS)} "
        f"survivals, {count * len(PAIRS)} conditional probabilities and "
        f"{count * len(ENDS) * len(ADMITTED)} gated scores per runtime. "
        f"Maximum absolute errors against Decimal were {max(errors['Python']):.3g} in "
        f"Python and {max(errors['Node']):.3g} in Node. Maximum cross-runtime difference "
        f"was {max(errors['cross-runtime']):.3g} (tolerance {TOLERANCE:g})."
    )


if __name__ == "__main__":
    main()
