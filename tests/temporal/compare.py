"""Compare implementations on deterministic software fixtures, without a dataset."""

from __future__ import annotations

import json
import math
import random
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from chronofy import TemporalFact
from chronofy.temporal import AsOfDecay, DecayRegistry, TemporalWindow

ROOT = Path(__file__).resolve().parents[2]
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
DAY = 86_400_000


def stamp(ms: int) -> datetime:
    return START + timedelta(milliseconds=ms)


def cases() -> list[dict[str, Any]]:
    """Score shared hand-checked vectors, then stress units, gates and mixtures."""
    rows: list[dict[str, Any]] = json.loads((ROOT / "npm/test/vectors.json").read_text())
    rng = random.Random(8732)
    units = {"seconds": 1000, "hours": 3_600_000, "days": DAY}
    names = ["ttl", "exponential", "linear", "half_life", "power_law", "weibull"]
    params = ["ttl", "beta", "rate", "half_life", "exponent", "scale"]
    for unit, span in units.items():
        for i in range(36):
            parts: list[dict[str, Any]] = [
                {
                    "name": name,
                    "version": 1,
                    "params": {"time_unit": unit, key: {"event": rng.uniform(0.01, 10)}},
                }
                for name, key in zip(names, params, strict=True)
            ]
            parts[0]["params"]["default_ttl"] = 1
            weights = [rng.uniform(0.01, 20) for _ in parts]
            spec = {
                "name": "ensemble",
                "version": 1,
                "params": {
                    "components": parts,
                    "weights": weights,
                    "weights_by_type": {"event": list(reversed(weights))},
                },
            }
            rows.append(
                {
                    "type": "event" if i % 2 == 0 else "other",
                    "q": rng.uniform(0.01, 1.0),
                    "spec": spec,
                    "ages_ms": [-1, 0, 1, span - 1, span, span + 1, 10 * span],
                }
            )
    for target in (-1, 0, DAY - 1, DAY):
        rows.append(
            {
                "type": "event",
                "q": 0.8,
                "spec": {"name": "ttl", "version": 1, "params": {"default_ttl": None}},
                "target": target,
                "ages_ms": [-1, 0, 1, 2, 3, DAY - 1, DAY, DAY + 1],
            }
        )
    return rows


def score(row: dict[str, Any]) -> list[float]:
    registry = DecayRegistry()
    curve = registry.load_config(registry.migrate_config(registry.canonical_json(row["spec"])))
    gated = "target" in row
    fact = TemporalFact(
        content="Exhibit",
        fact_type=row["type"],
        source_quality=row["q"],
        timestamp=START,
        publication_timestamp=stamp(2) if gated else None,
    )
    if gated:
        window = TemporalWindow(START, stamp(DAY), stamp(3), stamp(DAY))
        curve = AsOfDecay(curve, valid_at=stamp(row["target"]), window_for=lambda _: window)
    return [curve.compute(fact, stamp(age)) for age in row["ages_ms"]]


def main() -> None:
    rows = cases()
    raw = subprocess.run(
        ["node", "npm/test/compare.cjs"],
        cwd=ROOT,
        input=json.dumps(rows, allow_nan=False),
        stdout=subprocess.PIPE,
        check=True,
        text=True,
    )
    outputs = json.loads(raw.stdout)
    errors = []
    for i, (row, scores) in enumerate(zip(rows, outputs, strict=True)):
        for j, (a, b) in enumerate(zip(score(row), scores, strict=True)):
            if not math.isclose(a, b, abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"row {i}, value {j} differs: Python {a}, Node {b}")
            errors.append(abs(a - b))
    print(f"{len(errors)} software checks, largest absolute difference {max(errors):.3g}")


if __name__ == "__main__":
    main()
