"""Stable API for learning and scoring observed continuous fact versions.

The survival model uses target-time age and explicit evidence. It is an outer
policy, never a component of a cutoff-age freshness ensemble.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal

from chronofy import TemporalFact

from . import _snapshot as wire
from ._checks import number
from ._survival.bridge import AdaptiveDecay
from ._survival.calibration import (
    DIRECT,
    CalibrationPolicy,
    Calibrator,
    Outcome,
    calibrate,
)
from ._survival.curves import Curve, NoSupport, Steps, freeze_chronofy
from ._survival.fit import Development, Followup, Model, fit
from ._survival.logic import (
    Decision,
    Notice,
    Path,
    Query,
    Stamp,
    Version,
    path,
    score,
)
from ._survival.sensitivity import bounds

__all__ = [
    "AdaptiveDecay",
    "ConfidenceMap",
    "CalibrationPolicy",
    "Curve",
    "Decision",
    "Development",
    "Followup",
    "LearnedDecay",
    "NoSupport",
    "Notice",
    "Outcome",
    "Path",
    "Query",
    "Stamp",
    "Steps",
    "Version",
    "bounds",
    "freeze_chronofy",
]


@dataclass(frozen=True)
class LearnedDecay:
    """Fit on development episodes, or restore an immutable inference snapshot."""

    _model: Model
    _json: str

    @classmethod
    def fit(
        cls,
        development: Development,
        bank: Iterable[Curve | Steps] | None = None,
        *,
        type_strength: float = 12.0,
        source_strength: float = 24.0,
    ) -> LearnedDecay:
        """Fit pooled, per-kind and per-(kind,source) mixtures by censored likelihood."""
        if not isinstance(development, Development):
            raise TypeError("expected a frozen Development cohort")
        curves = None if bank is None else tuple(bank)
        if curves is not None and not 1 <= len(curves) <= 4096:
            raise ValueError("use between 1 and 4096 components")
        learned = fit(
            development, curves, type_strength=type_strength, source_strength=source_strength
        )
        # Use exactly the same inference path before and after persistence.
        return cls.from_json(wire.snapshot(learned))

    @classmethod
    def from_json(cls, text: str) -> LearnedDecay:
        model, canonical = wire.restore(text)
        return cls(model, canonical)

    def to_json(self) -> str:
        return self._json

    @property
    def model_id(self) -> str:
        """Fitted policy identity for calibration compatibility, not an authenticity check."""
        if not self._model.model_id:
            raise ValueError("use fit or from_json")
        return self._model.model_id

    @property
    def freeze(self) -> datetime:
        return self._model.freeze

    def conditional(
        self,
        *,
        kind: str,
        source: str,
        known_as_of: datetime,
        age_days: float,
        left_days: float = 0.0,
        right_days: float | None = None,
    ) -> float:
        """Low-level unit survival only. No evidence gate or source reliability here."""
        distribution = self._model.choose(kind, source, known_as_of)
        return float(distribution.conditional(age_days, left_days, right_days))

    def predict(self, version: Version, query: Query, notices: Iterable[Notice] = ()) -> Decision:
        """Apply the version gate and return a score with its admission reason."""
        return score(version, notices, query, self._model)

    def predict_batch(
        self, versions: Iterable[Version], query: Query, notices: Iterable[Notice] = ()
    ) -> list[Decision]:
        """Index notices once. Reject two different spells with the same version ID."""
        index: dict[str, list[Notice]] = {}
        for notice in notices:
            index.setdefault(notice.version_id, []).append(notice)
        seen: dict[str, Version] = {}
        decisions = []
        for version in versions:
            if seen.setdefault(version.version_id, version) != version:
                raise ValueError("version identifier collision")
            decisions.append(self.predict(version, query, index.get(version.version_id, [])))
        return decisions

    def predict_path(
        self,
        versions: Iterable[Version],
        targets: Iterable[datetime],
        known_as_of: datetime,
        notices: Iterable[Notice] = (),
        *,
        functional: Iterable[str],
    ) -> Path:
        """Check a forward chain and bound the conjunction without assuming independence."""
        result: Path = path(
            versions, targets, known_as_of, notices, self._model, functional=functional
        )
        return result

    def bind(
        self,
        *,
        valid_at: datetime,
        version_for: Callable[[TemporalFact], Version],
        notices: Iterable[Notice] = (),
    ) -> AdaptiveDecay:
        """Adapt to Chronofy filters. Validate version IDs and the original source clocks."""
        if not callable(version_for):
            raise TypeError("expected a local version lookup")

        def lookup(fact: TemporalFact) -> Version:
            version = version_for(fact.model_copy(deep=True))
            if (
                not isinstance(version, Version)
                or fact.metadata.get("version_id") != version.version_id
            ):
                raise ValueError("metadata.version_id must match the version ledger")
            return version

        return AdaptiveDecay(
            model=self._model, valid_at=valid_at, version_for=lookup, notices=tuple(notices)
        )

    def calibrate(
        self,
        outcomes: Iterable[Outcome],
        *,
        target: Literal["fact", "joint"],
        freeze: datetime,
        excluded_cases: Iterable[str] = (),
        excluded_groups: Iterable[str] = (),
        policy: CalibrationPolicy = DIRECT,
    ) -> ConfidenceMap:
        """Fit a separate later development map for the selected proposal policy."""
        fitted = calibrate(
            outcomes,
            target=target,
            fitted_at=self.freeze,
            freeze=freeze,
            excluded_cases=excluded_cases,
            excluded_groups=excluded_groups,
            policy=policy,
            model_id=self.model_id,
        )
        return ConfidenceMap(fitted)


@dataclass(frozen=True)
class ConfidenceMap:
    """Post-selection isotonic calibration bound to one frozen model and endpoint."""

    _cal: Calibrator

    def predict(
        self,
        proposal: Decision | Path,
        known_as_of: datetime,
        *,
        policy: CalibrationPolicy = DIRECT,
    ) -> float | None:
        """Serve an inclusive snapshot. Use evaluate for held-out reporting."""
        value = self._cal.serve(proposal, known_as_of, policy=policy)
        return None if value is None else float(value)

    def evaluate(
        self,
        proposal: Decision | Path,
        known_as_of: datetime,
        *,
        case: str,
        group: str,
        policy: CalibrationPolicy = DIRECT,
    ) -> float | None:
        """Require a later, disjoint case and connected group before returning confidence."""
        value = self._cal.evaluate(proposal, known_as_of, case=case, group=group, policy=policy)
        return None if value is None else float(value)

    def to_json(self) -> str:
        text = wire.encode(
            {
                "schema": "chronofy.calibration",
                "version": 1,
                "model_id": self._cal.model_id,
                "target": self._cal.target,
                "freeze": wire.stamp(self._cal.freeze),
                "blocks": self._cal.blocks,
                "policy": asdict(self._cal.policy),
                "cases": sorted(self._cal.cases),
                "groups": sorted(self._cal.groups),
            }
        )

        # Reject over-budget exports. Truncating digests would break exclusions.
        try:
            wire.read(
                text, "chronofy.calibration", "model_id target freeze blocks policy cases groups"
            )
        except ValueError as error:
            raise ValueError(
                "Calibration exceeds v1 export limits. Keep the complete map in memory "
                "or use a smaller predeclared calibration cohort."
            ) from error
        return text

    @classmethod
    def from_json(cls, text: str, *, model: LearnedDecay) -> ConfidenceMap:
        data = wire.read(
            text, "chronofy.calibration", "model_id target freeze blocks policy cases groups"
        )
        freeze = wire.clock(data["freeze"])
        if data["model_id"] != model.model_id or freeze <= model.freeze:
            raise ValueError("wrong model or calibration cutoff")
        if data["target"] not in ("fact", "joint"):
            raise ValueError("unknown endpoint")
        points: list[tuple[float, float]] = []
        for pair in wire.array(data["blocks"]):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("expected pairs")
            x, y = (number(v, "isotonic block") for v in pair)
            if x > 1 or y > 1 or (points and (x <= points[-1][0] or y < points[-1][1])):
                raise ValueError("invalid isotonic map")
            points.append((x, y))
        policy = data["policy"]
        wire.exact(policy, "retriever selection feature")

        def digests(key: str) -> frozenset[str]:
            ids = wire.array(data[key])
            if any(not isinstance(x, str) or not re.fullmatch("[a-f0-9]{64}", x) for x in ids):
                raise ValueError("expected case or group digests")
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate digests")
            return frozenset(ids)

        cases, groups = digests("cases"), digests("groups")
        if max(len(groups), len(points)) > len(cases):
            raise ValueError("impossible calibration cohort")
        return cls(
            Calibrator(
                model.freeze,
                freeze,
                data["target"],
                tuple(points),
                model.model_id,
                CalibrationPolicy(**policy),
                cases,
                groups,
            )
        )
