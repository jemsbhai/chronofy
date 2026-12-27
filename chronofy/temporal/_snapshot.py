"""Strict data-only interchange for fitted, three-level lifetime mixtures."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

from ._checks import is_exact, number, type_name
from ._survival.curves import Curve, Mixture, Steps
from ._survival.fit import Estimate, Model
from .registry import _pairs

_MAX = 4 * 1024 * 1024
_MAX_CURVES = 4096
CurveType = Curve | Steps


def encode(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def read(text: str, schema: str, fields: str) -> dict[str, Any]:
    """Bound JSON before dispatch. Never import, evaluate, or unpickle artifacts."""
    if not is_exact(text, str) or len(text) > _MAX:
        raise ValueError("expected bounded JSON text")
    try:
        data = json.loads(text, object_pairs_hook=_pairs)
    except RecursionError as exc:
        raise ValueError("artifact too deep") from exc
    left = 262144

    def check(item: Any, depth: int) -> None:
        nonlocal left
        left -= 1
        if depth > 32 or left < 0:
            raise ValueError("artifact too complex")
        if isinstance(item, dict):
            for value in item.values():
                check(value, depth + 1)
        elif isinstance(item, list):
            for value in item:
                check(value, depth + 1)
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite number")

    check(data, 0)
    exact(data, "schema version " + fields)
    if data["schema"] != schema or not is_exact(data["version"], int) or data["version"] != 1:
        raise ValueError("unexpected schema or version")
    if len(encode(data)) > _MAX:
        raise ValueError("canonical artifact too large")
    return dict(data)


def exact(data: Any, fields: str) -> None:
    if not is_exact(data, dict) or set(data) != set(fields.split()):
        raise ValueError("expected exactly " + fields)


def array(data: Any) -> list[Any]:
    if not isinstance(data, list) or not data:
        raise ValueError("expected nonempty array")
    return data


def stamp(t: datetime) -> str:
    if t.utcoffset() is None:
        raise ValueError("expected aware timestamp")
    return t.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def clock(text: str) -> datetime:
    if not isinstance(text, str) or not text.endswith("Z"):
        raise ValueError("expected UTC timestamp")
    t = datetime.fromisoformat(text[:-1] + "+00:00")
    if stamp(t) != text:
        raise ValueError("expected UTC with six fractional digits")
    return t


def _curve(row: Any) -> CurveType:
    if isinstance(row, dict) and row.get("family") == "steps":
        exact(row, "family name grid values")
        return Steps(
            type_name(row["name"]),
            tuple(number(x, "grid") for x in array(row["grid"])),
            tuple(number(x, "value") for x in array(row["values"])),
        )
    exact(row, "family scale shape")
    return Curve(
        type_name(row["family"]), number(row["scale"], "scale"), number(row["shape"], "shape")
    )


def _estimate(row: Any, bank: tuple[CurveType, ...]) -> Estimate:
    exact(row, "weights n iterations gap")
    n, iterations = row["n"], row["iterations"]
    if not is_exact(n, int) or not 0 < n < 2**53:
        raise ValueError("invalid observation count")
    if not is_exact(iterations, int) or not 0 <= iterations < 2**53:
        raise ValueError("invalid iteration count")
    gap = number(row["gap"], "gap")
    if gap > 1e-7:
        raise ValueError("unconverged estimate")
    weights = tuple(number(w, "weight") for w in array(row["weights"]))
    if (
        len(weights) != len(bank)
        or min(weights) <= 0
        or max(weights) > 1
        or abs(math.fsum(weights) - 1) > 1e-12
    ):
        raise ValueError("expected one positive weight per curve summing to one")
    return Estimate(Mixture(bank, weights), n, iterations, gap)


def restore(text: str) -> tuple[Model, str]:
    doc = read(text, "chronofy.survival", "freeze bank pooled typed local")
    freeze = clock(doc["freeze"])
    if len(array(doc["bank"])) > _MAX_CURVES:
        raise ValueError("too many curves")
    bank = tuple(_curve(c) for c in doc["bank"])
    pooled = _estimate(doc["pooled"], bank)
    typed: dict[str, Estimate] = {}
    local: dict[tuple[str, str], Estimate] = {}
    for row in array(doc["typed"]):
        exact(row, "kind estimate")
        kind = type_name(row["kind"])
        if kind in typed:
            raise ValueError("duplicate kind")
        typed[kind] = _estimate(row["estimate"], bank)
    counts = {k: t.n for k, t in typed.items()}
    if sum(counts.values()) != pooled.n:
        raise ValueError("typed counts differ from pooled count")
    for row in array(doc["local"]):
        exact(row, "kind source estimate")
        key = type_name(row["kind"]), type_name(row["source"])
        if key in local or key[0] not in typed:
            raise ValueError("duplicate source or missing parent")
        local[key] = _estimate(row["estimate"], bank)
        counts[key[0]] -= local[key].n
    if any(counts.values()):
        raise ValueError("source counts differ from parent counts")
    return Model(freeze, pooled, tuple(typed.items()), tuple(local.items())), encode(doc)


def snapshot(model: Model) -> str:
    """Export a model with a common component bank."""

    def curve(c: CurveType) -> dict[str, Any]:
        if isinstance(c, Steps):
            return {"family": "steps", "name": c.name, "grid": c.grid, "values": c.values}
        return {"family": c.family, "scale": float(c.scale), "shape": float(c.shape)}

    def estimate(e: Estimate) -> dict[str, Any]:
        if e.curve.curves != model.pooled.curve.curves:
            raise ValueError("all estimates must share the same bank")
        return {"n": e.n, "iterations": e.iterations, "gap": e.gap, "weights": e.curve.weights}

    return encode(
        {
            "schema": "chronofy.survival",
            "version": 1,
            "freeze": stamp(model.freeze),
            "bank": [curve(c) for c in model.pooled.curve.curves],
            "pooled": estimate(model.pooled),
            "typed": [{"kind": k, "estimate": estimate(e)} for k, e in sorted(model.typed)],
            "local": [
                {"kind": k, "source": s, "estimate": estimate(e)}
                for (k, s), e in sorted(model.local)
            ],
        }
    )
