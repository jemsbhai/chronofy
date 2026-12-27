"""Optional, fixed-landmark discrete hazards for a specific version and event.

A model predicts unit survival. Only score() combines it with current
availability, known valid-time bounds, TTL and the version's reliability.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any, Literal, TypeVar

from chronofy import TemporalFact

from ._checks import is_exact, quality
from .curves import TTLDecay
from .gate import AsOfDecay, TemporalWindow, _utc
from .registry import _pairs

_Raw = float | int | bool
_T = TypeVar("_T")
_MAX_END = 315_360_000_000
_LIMIT = 10**12
_BYTES = 1 << 20


def _name(value: str) -> None:
    if (
        not is_exact(value, str)
        or not re.fullmatch("[a-z][a-z0-9_]{0,63}", value)
        or value in ("prototype", "constructor")
    ):
        raise ValueError("expected a portable lowercase identifier")


def _label(value: str) -> None:
    if (
        not is_exact(value, str)
        or not re.fullmatch("[ -~]{1,256}", value)
        or value != value.strip(" ")
    ):
        raise ValueError("expected 1..256 printable ASCII characters without outer spaces")


def _num(value: float) -> float:
    if type(value) not in (int, float) or not -_LIMIT <= value <= _LIMIT:
        raise ValueError("expected a finite number of magnitude at most 1e12")
    return float(value)


def _positive(value: int, limit: int) -> None:
    if not is_exact(value, int) or not 1 <= value <= limit:
        raise ValueError(f"expected an integer from 1 through {limit}")


def _time(value: datetime) -> datetime:
    if type(value) is not datetime:
        raise ValueError("expected an aware datetime")
    utc = _utc(value, "hazard instant")
    if utc.microsecond % 1000:
        raise ValueError("timestamps must have millisecond precision")
    return utc


def _stamp(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _clock(text: str) -> datetime:
    if not is_exact(text, str) or len(text) != 24 or not text.endswith("Z"):
        raise ValueError("expected UTC with three fractional digits")
    t = datetime.fromisoformat(text[:-1] + "+00:00")
    if _stamp(t) != text:
        raise ValueError("expected UTC with three fractional digits")
    return t


def _vector(values: tuple[_T, ...], limit: int) -> tuple[_T, ...]:
    if type(values) not in (tuple, list) or not 1 <= len(values) <= limit:
        raise ValueError(f"expected a vector of length 1..{limit}")
    return tuple(values)


def _grid(values: tuple[int, ...]) -> tuple[int, ...]:
    ends = _vector(values, 256)
    previous = 0
    for end in ends:
        _positive(end, _MAX_END)
        if end <= previous:
            raise ValueError("end_ms must strictly increase")
        previous = end
    return ends


@dataclass(frozen=True, slots=True)
class Feature:
    name: str
    kind: Literal["count", "real", "flag"]
    unit: str
    center: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        _name(self.name)
        _name(self.unit)
        if not is_exact(self.kind, str) or self.kind not in ("count", "flag", "real"):
            raise ValueError("unknown feature kind")
        object.__setattr__(self, "center", _num(self.center))
        object.__setattr__(self, "scale", _num(self.scale))
        if self.scale < 1e-12:
            raise ValueError("scale must be at least 1e-12")

    def check(self, x: _Raw) -> None:
        if self.kind == "flag":
            if not is_exact(x, bool):
                raise ValueError("expected a boolean flag")
        elif self.kind == "count":
            if not is_exact(x, int) or not 0 <= x <= _LIMIT:
                raise ValueError("expected a nonnegative integer count up to 1e12")
        else:
            _num(x)


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    name: str
    version: int
    fields: tuple[Feature, ...]

    def __post_init__(self) -> None:
        _name(self.name)
        _positive(self.version, 2**31 - 1)
        fields = _vector(self.fields, 64)
        if any(type(f) is not Feature for f in fields) or len({f.name for f in fields}) != len(
            fields
        ):
            raise ValueError("expected unique, typed features")
        object.__setattr__(self, "fields", fields)


@dataclass(frozen=True, slots=True)
class Observation:
    """For aggregates, use the latest observation and availability of all dependencies."""

    value: _Raw
    observed_at: datetime
    available_at: datetime
    source: str
    reference: str

    def __post_init__(self) -> None:
        _label(self.source)
        _label(self.reference)
        if not is_exact(self.value, bool):
            _num(self.value)
        object.__setattr__(self, "observed_at", _time(self.observed_at))
        object.__setattr__(self, "available_at", _time(self.available_at))
        if self.observed_at > self.available_at:
            raise ValueError("observation follows availability")


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    feature_schema: FeatureSchema
    version_id: str
    as_of: datetime
    values: Mapping[str, Observation]

    def __post_init__(self) -> None:
        _label(self.version_id)
        object.__setattr__(self, "as_of", _time(self.as_of))
        if type(self.feature_schema) is not FeatureSchema:
            raise ValueError("expected FeatureSchema")
        fields = self.feature_schema.fields
        if (
            type(self.values) not in (dict, MappingProxyType)
            or len(self.values) != len(fields)
            or any(not is_exact(key, str) for key in self.values)
        ):
            raise ValueError("expected one named observation per feature")
        values = dict(self.values)
        for f in fields:
            obs = values.get(f.name)
            if type(obs) is not Observation or obs.available_at > self.as_of:
                raise ValueError(f"missing or unavailable feature {f.name}")
            f.check(obs.value)
        object.__setattr__(self, "values", MappingProxyType(values))


@dataclass(frozen=True, slots=True)
class LogisticInterval:
    end_ms: int
    intercept: float
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        _positive(self.end_ms, _MAX_END)
        object.__setattr__(self, "intercept", _num(self.intercept))
        object.__setattr__(self, "weights", tuple(map(_num, _vector(self.weights, 64))))


class NoSupport(ValueError):  # noqa: N818 - shared with the JavaScript API
    """The conditioning endpoint has no represented surviving mass."""


def _probability(p: float) -> float:
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("hazards must be finite probabilities")
    return float(p)


@dataclass(frozen=True, slots=True)
class _Risk:
    # Never recover a logistic complement from its rounded display probability.
    hazard: float
    log_survival: float

    @classmethod
    def from_probability(cls, value: float) -> _Risk:
        p = _probability(value)
        return cls(p, math.log1p(-p) if p < 1 else -math.inf)


def _products(logs: tuple[float, ...]) -> tuple[float, ...]:
    # Compensated prefix sums preserve many small hazards in linear time.
    result: list[float] = []
    total = correction = 0.0
    for term in logs:
        if term == -math.inf:
            break
        updated = total + term
        if total <= term:  # both terms are nonpositive
            correction += total - updated + term
        else:
            correction += term - updated + total
        total = updated
        result.append(math.exp(total + correction))
    return tuple(result) + (0.0,) * (len(logs) - len(result))


@dataclass(frozen=True, slots=True, init=False)
class Forecast:
    """Soft probabilities at offsets from one fixed feature snapshot."""

    ends_ms: tuple[int, ...]
    hazards: tuple[float, ...]
    survival: tuple[float, ...] = field(init=False)
    _logs: tuple[float, ...] = field(init=False, repr=False)

    def __init__(self, ends_ms: tuple[int, ...], hazards: tuple[float, ...]) -> None:
        # Manual construction has only the specified hazards as input.
        self._initialize(ends_ms, tuple(map(_Risk.from_probability, _vector(hazards, 256))))

    @classmethod
    def _from_risks(cls, ends_ms: tuple[int, ...], risks: tuple[_Risk, ...]) -> Forecast:
        forecast = cls.__new__(cls)
        forecast._initialize(ends_ms, risks)
        return forecast

    def _initialize(self, ends_ms: tuple[int, ...], risks: tuple[_Risk, ...]) -> None:
        object.__setattr__(self, "ends_ms", _grid(ends_ms))
        if len(risks) != len(self.ends_ms):
            raise ValueError("expected one hazard per endpoint")
        object.__setattr__(self, "hazards", tuple(r.hazard for r in risks))
        object.__setattr__(self, "_logs", tuple(r.log_survival for r in risks))
        object.__setattr__(self, "survival", _products(self._logs))

    def conditional(self, start_ms: int, end_ms: int) -> float:
        """Return survival over the selected intervals, conditional on reaching start."""
        if not is_exact(start_ms, int) or not is_exact(end_ms, int) or end_ms < start_ms:
            raise ValueError("expected ordered integer endpoints")
        grid = (0, *self.ends_ms)
        start, end = grid.index(start_ms), grid.index(end_ms)
        if start and not self.survival[start - 1]:
            raise NoSupport("zero survival at the conditioning endpoint")
        if start == end:
            return 1.0
        # Avoid dividing rounded or subnormal cumulative probabilities.
        return _products(self._logs[start:end])[-1]


class _Predictor:
    __slots__ = ()
    model_id: str
    event: str
    feature_schema: FeatureSchema
    frozen_at: datetime
    ends_ms: tuple[int, ...]

    def _validate(self) -> None:
        _name(self.model_id)
        _name(self.event)
        if type(self.feature_schema) is not FeatureSchema:
            raise ValueError("expected FeatureSchema")
        object.__setattr__(self, "frozen_at", _time(self.frozen_at))
        object.__setattr__(self, "ends_ms", _grid(self.ends_ms))

    def _values(self, snapshot: FeatureSnapshot) -> tuple[_Raw, ...]:
        if type(snapshot) is not FeatureSnapshot or self.feature_schema != snapshot.feature_schema:
            raise ValueError("feature schema mismatch")
        if snapshot.as_of < self.frozen_at:
            raise ValueError("snapshot predates model freeze")
        try:
            snapshot.as_of + timedelta(milliseconds=self.ends_ms[-1])
        except OverflowError as exc:
            raise ValueError("forecast exceeds the supported date range") from exc
        return tuple(snapshot.values[f.name].value for f in self.feature_schema.fields)

    def _risks(self, raw: tuple[_Raw, ...], n: int) -> tuple[_Risk, ...]:
        raise NotImplementedError

    def predict(self, snapshot: FeatureSnapshot) -> Forecast:
        raw = self._values(snapshot)
        return Forecast._from_risks(self.ends_ms, self._risks(raw, len(self.ends_ms)))

    def score(
        self,
        snapshot: FeatureSnapshot,
        fact: TemporalFact,
        window: TemporalWindow,
        ttl: TTLDecay | None = None,
    ) -> tuple[float, ...]:
        """Require an eligible landmark and stop at the first excluded horizon.

        Knowledge stays at as_of. Expiry is measured from observation, never
        restarted at the landmark. Skip callbacks outside the admitted prefix.
        """
        raw = self._values(snapshot)
        if type(fact) is not TemporalFact or type(window) is not TemporalWindow:
            raise TypeError("expected a TemporalFact and TemporalWindow")
        if ttl is not None and type(ttl) is not TTLDecay:
            raise TypeError("expected TTLDecay")
        if (
            not is_exact(fact.metadata, dict)
            or not is_exact(fact.metadata.get("version_id"), str)
            or (fact.metadata["version_id"] != snapshot.version_id)
        ):
            raise ValueError("fact version mismatch")
        q = quality(fact)
        _time(fact.timestamp)
        for t in (
            fact.publication_timestamp,
            window.valid_from,
            window.valid_to,
            window.known_from,
            window.known_until,
            window.withdrawn_at,
        ):
            if t is not None:
                _time(t)
        k = snapshot.as_of
        expiry = TTLDecay(None) if ttl is None else ttl
        gate = AsOfDecay(expiry, valid_at=k, window_for=lambda _: window)
        n = 0
        if q and gate.is_eligible(fact, k) and expiry.compute(fact, k) > 0:
            for ms in self.ends_ms:
                target = k + timedelta(milliseconds=ms)
                if window.valid_to is not None and target >= window.valid_to:
                    break
                if expiry.compute(fact, target) == 0:
                    break
                n += 1
        tail = (0.0,) * (len(self.ends_ms) - n)
        if not n:
            return tail
        logs = tuple(r.log_survival for r in self._risks(raw, n))
        return tuple(q * p for p in _products(logs)) + tail


def _exact(obj: Any, keys: str) -> None:
    if not is_exact(obj, dict) or set(obj) != set(keys.split()):
        raise ValueError("expected exactly " + keys)


def _rows(rows: Any, keys: str, limit: int) -> list[dict[str, Any]]:
    if not is_exact(rows, list) or not 1 <= len(rows) <= limit:
        raise ValueError("invalid model array")
    for row in rows:
        _exact(row, keys)
    return list(rows)


def _split(x: float) -> tuple[float, float]:
    # Dekker split for binary64. Schema bounds keep the scaled operands finite.
    scaled = 134217729.0 * x  # 2**27 + 1
    high = scaled - (scaled - x)
    return high, x - high


def _logit(row: LogisticInterval, x: tuple[float, ...]) -> float:
    terms = [row.intercept]
    for w, v in zip(row.weights, x, strict=True):
        product = w * v
        wh, wl = _split(w)
        vh, vl = _split(v)
        # Sum both parts. Summing rounded products alone can lose a whole logit.
        residual = ((wh * vh - product) + wl * vh + wh * vl) + wl * vl
        terms.extend((product, residual))
    return math.fsum(terms)


@dataclass(frozen=True, slots=True)
class ContextualHazard(_Predictor):
    """Frozen, portable per-interval logistic coefficients. No runtime dispatch by name."""

    model_id: str
    event: str
    frozen_at: datetime
    feature_schema: FeatureSchema
    intervals: tuple[LogisticInterval, ...]
    ends_ms: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        rows = _vector(self.intervals, 256)
        if any(type(r) is not LogisticInterval for r in rows):
            raise ValueError("invalid logistic interval")
        object.__setattr__(self, "intervals", rows)
        object.__setattr__(self, "ends_ms", tuple(r.end_ms for r in rows))
        self._validate()
        if any(len(r.weights) != len(self.feature_schema.fields) for r in rows):
            raise ValueError("expected one weight per feature")

    def _risks(self, raw: tuple[_Raw, ...], n: int) -> tuple[_Risk, ...]:
        x = tuple(
            (float(v) - f.center) / f.scale
            for f, v in zip(self.feature_schema.fields, raw, strict=True)
        )
        result = []
        for row in self.intervals[:n]:
            z = _logit(row, x)
            e = math.exp(-abs(z))
            small = e / (1 + e)
            # log(1 - sigmoid(z)) = -softplus(z), including a tiny positive tail.
            result.append(_Risk(1 - small if z >= 0 else small, -max(z, 0.0) - math.log1p(e)))
        return tuple(result)

    def to_json(self) -> str:
        doc = dict(
            schema="chronofy.hazard",
            version=1,
            model_id=self.model_id,
            event=self.event,
            frozen_at=_stamp(self.frozen_at),
            feature_schema=asdict(self.feature_schema),
            intervals=[asdict(r) for r in self.intervals],
        )
        text = json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if len(text) > _BYTES:
            raise ValueError("model exceeds the JSON size limit")
        return text

    @staticmethod
    def from_json(text: str) -> ContextualHazard:
        # Only the exact, shallow grammar below can be constructed. All array
        # and field counts are bounded before building the immutable objects.
        if not is_exact(text, str) or len(text) > _BYTES or not text.isascii():
            raise ValueError("expected at most 1 MiB ASCII JSON")
        try:
            doc = json.loads(text, object_pairs_hook=_pairs)
        except RecursionError as exc:
            raise ValueError("model nesting too deep") from exc
        _exact(doc, "schema version model_id event frozen_at feature_schema intervals")
        if (
            doc["schema"] != "chronofy.hazard"
            or not is_exact(doc["version"], int)
            or doc["version"] != 1
        ):
            raise ValueError("unexpected model format or version")
        fs = doc["feature_schema"]
        _exact(fs, "name version fields")
        fields = _rows(fs["fields"], "name kind unit center scale", 64)
        schema = FeatureSchema(fs["name"], fs["version"], tuple(Feature(**f) for f in fields))
        rows = _rows(doc["intervals"], "end_ms intercept weights", 256)
        return ContextualHazard(
            doc["model_id"],
            doc["event"],
            _clock(doc["frozen_at"]),
            schema,
            tuple(LogisticInterval(**row) for row in rows),
        )


@dataclass(frozen=True, slots=True)
class LocalHazard(_Predictor):
    """Trusted local function of an ordered raw feature tuple and interval endpoint."""

    model_id: str
    event: str
    frozen_at: datetime
    feature_schema: FeatureSchema
    ends_ms: tuple[int, ...]
    callback: Callable[[tuple[_Raw, ...], int], float]

    def __post_init__(self) -> None:
        self._validate()
        if not callable(self.callback):
            raise TypeError("expected a trusted local callback")

    def _risks(self, raw: tuple[_Raw, ...], n: int) -> tuple[_Risk, ...]:
        return tuple(_Risk.from_probability(self.callback(raw, end)) for end in self.ends_ms[:n])


@dataclass(frozen=True, slots=True)
class HazardEnsemble(_Predictor):
    """Blend conditional hazards on one shared grid before computing survival."""

    model_id: str
    components: tuple[ContextualHazard | LocalHazard, ...]
    weights: tuple[float, ...]
    event: str = field(init=False)
    frozen_at: datetime = field(init=False)
    feature_schema: FeatureSchema = field(init=False)
    ends_ms: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        models = _vector(self.components, 64)
        if any(type(m) not in (ContextualHazard, LocalHazard) for m in models):
            raise TypeError("expected only unit hazard predictors")
        first = models[0]
        for key in ("event", "feature_schema", "ends_ms"):
            value = getattr(first, key)
            if any(getattr(m, key) != value for m in models):
                raise ValueError(f"incompatible {key}")
            object.__setattr__(self, key, value)
        object.__setattr__(self, "frozen_at", max(m.frozen_at for m in models))
        object.__setattr__(self, "components", models)
        self._validate()
        weights = tuple(map(_num, _vector(self.weights, 64)))
        total = math.fsum(weights)
        if len(weights) != len(models) or min(weights) < 0 or total <= 0:
            raise ValueError("expected nonnegative weights with positive total")
        normalized = tuple(w / total for w in weights)
        if any(w and not u for w, u in zip(weights, normalized, strict=True)):
            raise ValueError("positive weight underflow")
        object.__setattr__(self, "weights", normalized)

    def _risks(self, raw: tuple[_Raw, ...], n: int) -> tuple[_Risk, ...]:
        active = [
            (w, m._risks(raw, n)) for w, m in zip(self.weights, self.components, strict=True) if w
        ]
        if len(active) == 1:
            return active[0][1]

        def mean(values: list[float]) -> float:
            value = math.fsum(w * v for (w, _), v in zip(active, values, strict=True))
            return min(max(values), max(min(values), value))

        result = []
        for i in range(n):
            p = mean([arm[i].hazard for _, arm in active])
            if p <= 0.5:
                result.append(_Risk.from_probability(p))
            else:
                # The normalized weight of a dominant arm may round to one.
                # Average the small side directly, including latent logistic tails.
                s = mean([math.exp(arm[i].log_survival) for _, arm in active])
                result.append(_Risk(1 - s, math.log(s) if s else -math.inf))
        return tuple(result)
