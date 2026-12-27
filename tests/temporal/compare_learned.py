"""Replay Python-fitted lifetime distributions through the compiled Node API."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from chronofy.temporal.adaptive import Curve, LearnedDecay, NoSupport, Steps

from .fixtures import cohort, day

ROOT = Path(__file__).resolve().parents[2]


def queries() -> list[dict[str, Any]]:
    return [
        dict(
            kind=kind,
            source=source,
            known_as_of=day(60),
            age_days=age,
            left_days=left,
            right_days=right,
        )
        for kind, source in [
            ("display", "catalog"),
            ("display", "desk"),
            ("display", "other"),
            ("new", "other"),
        ]
        for left, right in [
            (0, None),
            (2, None),
            (7, None),
            (41, None),
            (0, 1),
            (1, 4),
            (14, 30),
            (25, 47),
        ]
        for age in (
            0,
            0.001,
            0.5,
            1,
            2,
            2.9999,
            3,
            3.5,
            4,
            7,
            14.5,
            19.1,
            20,
            25,
            30,
            39,
            40,
            42,
            90,
        )
    ]


def main() -> None:
    models = [
        LearnedDecay.fit(cohort()),
        LearnedDecay.fit(cohort(), [Curve("ttl", t) for t in (3, 20, 40)]),
        LearnedDecay.fit(
            cohort(),
            [
                Steps("shelf", (0, 5, 25), (1, 0.7, 0.2)),
                Curve("invariant"),
                Curve("linear", 24),
                Curve("weibull", 30),
                Curve("power", 5, 2),
            ],
        ),
    ]
    rows = queries()
    payload = dict(models=[m.to_json() for m in models], queries=rows)
    output = subprocess.run(
        ["node", "npm/test/compare_learned.cjs"],
        cwd=ROOT,
        input=json.dumps(payload, default=lambda x: x.isoformat(), allow_nan=False),
        stdout=subprocess.PIPE,
        check=True,
        text=True,
    )
    errors: list[float] = []
    unsupported = 0
    for model, values in zip(models, json.loads(output.stdout), strict=True):
        for query, node in zip(rows, values, strict=True):
            try:
                value = model.conditional(**query)
            except NoSupport:
                if node != "NoSupport":
                    raise ValueError(
                        f"Expected unsupported interval at {query}, got {node}"
                    ) from None
                unsupported += 1
                continue
            if type(node) not in (int, float) or not math.isclose(
                value, node, abs_tol=1e-12, rel_tol=0
            ):
                raise ValueError(f"{query} gave Python {value} and Node {node}")
            errors.append(abs(value - node))
    if not unsupported:
        raise RuntimeError("Fixture did not exercise unsupported intervals")
    print(
        f"{len(errors)} conditional scores, {unsupported} unsupported intervals, "
        f"largest absolute difference {max(errors):.3g}"
    )


if __name__ == "__main__":
    main()
