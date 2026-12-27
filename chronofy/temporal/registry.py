"""Small, explicit registry of trusted local implementations and plain JSON data."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any, TypedDict

from chronofy import (
    DecayFunction,
    ExponentialDecay,
    HalfLifeDecay,
    LinearDecay,
    PluginValidationError,
    PowerLawDecay,
    TemporalFact,
    WeibullDecay,
    validate_decay_function,
)

from ._checks import ScalarDecay, evaluate, is_exact, quality, require_soft, times, type_name
from .curves import EnsembleDecay, TTLDecay


class DecaySpec(TypedDict):
    """Public declaration for a versioned local or built-in backend."""

    name: str
    version: int
    params: dict[str, Any]


Factory = Callable[[dict[str, Any]], DecayFunction]
Function = Callable[[TemporalFact, datetime], float]
Key = tuple[str, int]
_BUILTINS: dict[str, type[DecayFunction]] = {
    "exponential": ExponentialDecay,
    "half_life": HalfLifeDecay,
    "linear": LinearDecay,
    "power_law": PowerLawDecay,
    "weibull": WeibullDecay,
    "ttl": TTLDecay,
}
_MAX_LENGTH = 65_536


def _key(name: str, version: int) -> Key:
    if not is_exact(name, str) or not re.fullmatch("[a-z][a-z0-9_]{0,63}", name):
        raise ValueError("invalid decay name")
    if not is_exact(version, int) or not 1 <= version < 2**31:
        raise ValueError("version must be a positive 31-bit integer")
    return name, version


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name!r}")
        result[name] = value
    return result


def _data(spec: object) -> dict[str, Any]:
    """Copy only inert JSON types, bounding traversal before any factory runs."""
    remaining = 4096

    def walk(item: Any, depth: int) -> Any:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 32:
            raise ValueError("decay configuration too complex")
        if is_exact(item, dict):
            for key in item:
                if not is_exact(key, str):
                    raise ValueError("expected string keys")
                type_name(key)
            return {k: walk(item[k], depth + 1) for k in sorted(item)}
        if is_exact(item, list):
            return [walk(value, depth + 1) for value in item]
        if item is None or type(item) in (bool, str):
            return item
        if type(item) in (int, float):
            try:
                if math.isfinite(item):
                    return item
            except OverflowError:
                pass
        raise ValueError("expected plain JSON data with finite numbers")

    result = walk(spec, 0)
    if not isinstance(result, dict) or len(_encode(result)) > _MAX_LENGTH:
        raise ValueError("expected a bounded JSON object")
    return result


def _encode(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)


class _LocalFunction(ScalarDecay):
    def __init__(self, fn: Function) -> None:
        self._fn = fn

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        return self._fn(fact.model_copy(update={"source_quality": 1.0}), query_time)


class _Checked(ScalarDecay):
    """Guard every scalar result even if a plugin passed the probe suite."""

    def __init__(self, backend: DecayFunction) -> None:
        self._backend = backend
        self._builtin = type(backend) in _BUILTINS.values()

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        # Built-in implementations already apply q once. Subclasses
        # and callbacks still get an isolated copy with unit quality.
        if self._builtin:
            return evaluate(self._backend, fact, query_time)
        observed, cutoff = times(fact, query_time)
        q = quality(fact)
        if not q or observed > cutoff:
            return 0.0
        unit = fact.model_copy(update={"source_quality": 1.0})
        return q * evaluate(self._backend, unit, cutoff)

    def get_beta(self, fact_type: str) -> float | None:
        return self._backend.get_beta(fact_type)


class _Probe(DecayFunction):
    """Keep a plugin from changing the shared validator fixtures."""

    def __init__(self, backend: DecayFunction) -> None:
        self._backend = backend

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        return self._backend.compute(fact.model_copy(deep=True), query_time)

    def compute_batch(self, facts: list[TemporalFact], query_time: datetime) -> list[float]:
        return self._backend.compute_batch([f.model_copy(deep=True) for f in facts], query_time)


def _checked(backend: DecayFunction) -> DecayFunction:
    if not isinstance(backend, DecayFunction):
        raise PluginValidationError("expected a DecayFunction")
    require_soft(backend)
    validate_decay_function(_Probe(backend))
    checked = _Checked(backend)
    validate_decay_function(checked)
    return checked


class DecayRegistry:
    """Per-instance registry. Only local registration can introduce code.

    A spec has exactly name, version and params. A factory receives a fresh
    plain dictionary and must validate its own parameter schema. Only register
    trusted implementations. Validation is a smoke test, not a sandbox.
    """

    def __init__(self) -> None:
        self._entries: dict[Key, Factory] = {}
        self._factories: set[Key] = set()

    def keys(self) -> tuple[Key, ...]:
        """Return a deterministic snapshot, including the reserved built-ins."""
        builtins = {(name, 1) for name in _BUILTINS} | {("ensemble", 1)}
        return tuple(sorted(builtins.union(self._entries)))

    def _available(self, name: str, version: int) -> Key:
        key = _key(name, version)
        if name == "ensemble" or name in _BUILTINS or key in self._entries:
            raise ValueError(f"reserved or duplicate decay {key}")
        return key

    def register(self, name: str, version: int, backend: DecayFunction) -> None:
        """Register a validated, stateless instance accepting an empty params object."""
        key = self._available(name, version)
        checked = _checked(backend)

        def instance(params: dict[str, Any]) -> DecayFunction:
            if params:
                raise ValueError("registered instances do not accept parameters")
            return checked

        self._entries[key] = instance

    def register_function(self, name: str, version: int, fn: Function) -> None:
        """Register a local (unit_quality_fact, cutoff) -> [0, 1] function."""
        if not callable(fn):
            raise TypeError("fn must be callable")
        self.register(name, version, _LocalFunction(fn))

    def register_factory(self, name: str, version: int, factory: Factory) -> None:
        """Validate each constructed plugin when concrete parameters are supplied."""
        key = self._available(name, version)
        if not callable(factory):
            raise TypeError("factory must be callable")
        self._entries[key] = lambda params: _checked(factory(params))
        self._factories.add(key)

    @staticmethod
    def canonical_json(spec: DecaySpec | dict[str, Any]) -> str:
        """Encode a plain data snapshot without resolving names or invoking factories."""
        return _encode(_data(spec))

    @staticmethod
    def _read(text: str) -> dict[str, Any]:
        if not is_exact(text, str) or len(text) > _MAX_LENGTH:
            raise ValueError("expected a bounded JSON string")
        try:
            return _data(json.loads(text, object_pairs_hook=_pairs))
        except RecursionError as exc:
            raise ValueError("decay configuration too deeply nested") from exc

    def from_json(self, text: str) -> DecayFunction:
        """Legacy bare declarations, including nested ones, remain supported."""
        return self.build(self._read(text))

    def dump_config(self, spec: DecaySpec | dict[str, Any]) -> str:
        """Validate structural fields and registered keys without calling custom factories."""
        envelope = _data({"schema": "chronofy.decay", "version": 1, "curve": spec})
        self._build(envelope["curve"], validate_only=True)
        return _encode(envelope)

    @staticmethod
    def _unwrap(value: dict[str, Any]) -> dict[str, Any]:
        if (
            value.keys() != {"schema", "version", "curve"}
            or value["schema"] != "chronofy.decay"
            or not is_exact(value["version"], int)
            or value["version"] != 1
            or not isinstance(value["curve"], dict)
        ):
            raise ValueError("expected chronofy.decay envelope version 1")
        curve: dict[str, Any] = value["curve"]
        return curve

    def migrate_config(self, text: str) -> str:
        """Convert a bare declaration or revalidate a v1 envelope, preserving curve versions."""
        value = self._read(text)
        return self.dump_config(self._unwrap(value) if "schema" in value else value)

    def load_config(self, text: str) -> DecayFunction:
        """Resolve a versioned envelope using this registry only."""
        return self.build(self._unwrap(self._read(text)))

    def build(self, spec: DecaySpec | dict[str, Any]) -> DecayFunction:
        """Preflight the complete tree before dispatching a local factory."""
        data = _data(spec)
        if self._factories:
            self._build(data, validate_only=True)
        return self._build(data)

    def _build(self, spec: dict[str, Any], *, validate_only: bool = False) -> DecayFunction:
        if not isinstance(spec, dict) or set(spec) != {"name", "version", "params"}:
            raise ValueError("expected exactly name, version and params")
        name, version = key = _key(spec["name"], spec["version"])
        params = spec["params"]
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        if key in self._entries:
            if validate_only and key in self._factories:
                # No callback execution on dump/migration. A placeholder lets
                # the normal ensemble constructor check dimensions and weights.
                return TTLDecay(None)
            return self._entries[key](params)
        if version != 1 or (name not in _BUILTINS and name != "ensemble"):
            raise ValueError(f"unknown decay {key}")
        if name == "ensemble":
            if not {"components", "weights"} <= params.keys() or params.keys() - {
                "components",
                "weights",
                "weights_by_type",
            }:
                raise ValueError("invalid ensemble fields")
            if not isinstance(params["components"], list):
                raise ValueError("components must be an array of specs")
            return EnsembleDecay(
                [self._build(child, validate_only=validate_only) for child in params["components"]],
                params["weights"],
                params.get("weights_by_type"),
            )
        try:
            curve = _BUILTINS[name](**params)
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"invalid parameters for {key}") from exc
        return curve if isinstance(curve, TTLDecay) else _Checked(curve)
