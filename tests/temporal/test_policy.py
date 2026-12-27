"""Thresholds, calibration scope and path bounds."""

from dataclasses import replace

import pytest

from chronofy.temporal import passes_threshold
from chronofy.temporal.adaptive import (
    CalibrationPolicy,
    ConfidenceMap,
    LearnedDecay,
    Outcome,
    Query,
    bounds,
)

from .fixtures import cohort, day, evidence


def test_near_threshold_ties_exclude_zeros_and_never_touch_dates():
    assert passes_threshold(0.49999999999999994, 0.5)
    assert not passes_threshold(0.499999999998, 0.5)
    assert not passes_threshold(0.0, 0.0)
    assert passes_threshold(1.0, 1.0)
    for invalid in (float("inf"), float("nan"), True, -1, 1.01):
        with pytest.raises(ValueError):
            passes_threshold(invalid, 0.5)
        with pytest.raises(ValueError):
            passes_threshold(0.5, invalid)


def test_scope_and_disjoint_evaluation_after_serialization():
    model = LearnedDecay.fit(cohort())
    scope = CalibrationPolicy("lexical-v1", "top-3", "isotonic-input-v1")

    def decision(k):
        return model.predict(evidence()[0], Query(day(3), day(k)))

    row = Outcome("cal", "dev_cal", day(7), day(7), decision(7), True, "g1", scope)
    with pytest.raises(ValueError):
        model.calibrate([row], target="fact", freeze=day(7), policy=scope, excluded_groups=["g1"])
    with pytest.raises(ValueError):
        model.calibrate([row], target="fact", freeze=day(7))
    fitted = model.calibrate([row], target="fact", freeze=day(7), policy=scope)
    clone = LearnedDecay.from_json(model.to_json())
    cal = ConfidenceMap.from_json(fitted.to_json(), model=clone)
    assert cal.predict(decision(7), day(7), policy=scope) == 1.0
    assert cal.evaluate(decision(8), day(8), case="other", group="g2", policy=scope) == 1.0
    for case, group, k in [("cal", "g2", 8), ("other", "g1", 8), ("other", "g2", 7)]:
        with pytest.raises(ValueError):
            cal.evaluate(decision(k), day(k), case=case, group=group, policy=scope)
    for name in ("retriever", "selection", "feature"):
        other = replace(scope, **{name: "unrelated"})
        with pytest.raises(ValueError):
            cal.predict(decision(8), day(8), policy=other)


@pytest.mark.parametrize("option", ["excluded_cases", "excluded_groups"])
@pytest.mark.parametrize(
    "invalid",
    [
        "reserved",
        "",
        b"reserved",
        b"",
        bytearray(),
        None,
        123,
        [""],
        ["\ufeff\u0085"],
        ["other", None],
        [1],
        [b"id"],
        [["id"]],
    ],
)
def test_invalid_calibration_exclusions_fail_before_reading_outcomes(option, invalid):
    model = LearnedDecay.fit(cohort())
    outcomes = (pytest.fail("Read an outcome before validating exclusions") for _ in range(1))
    with pytest.raises(ValueError):
        model.calibrate(outcomes, target="fact", freeze=day(7), **{option: invalid})


@pytest.mark.parametrize(
    "option,reserved", [("excluded_cases", "check-0"), ("excluded_groups", "stand-0")]
)
def test_calibration_excludes_whole_ids_and_accepts_disjoint_iterables(option, reserved):
    model = LearnedDecay.fit(cohort())
    proposal = model.predict(evidence()[0], Query(day(3), day(7)))
    row = Outcome("check-0", "dev_cal", day(7), day(7), proposal, True, "stand-0")

    def fit(ids):
        return model.calibrate([row], target="fact", freeze=day(7), **{option: ids})

    for ids in (reserved, {reserved}, (item for item in ("other", reserved))):
        with pytest.raises(ValueError):
            fit(ids)
    expected = model.calibrate([row], target="fact", freeze=day(7))
    for ids in ((), {"other"}, (item for item in ("other", "another"))):
        assert fit(ids) == expected


def test_tiny_event_and_exact_one_keep_lower_bound():
    v, w = evidence()
    m = LearnedDecay.fit(cohort())
    tiny = replace(v, quality=1e-20)
    for hops in ([tiny], [tiny, replace(w, quality=1.0)]):
        result = m.predict_path(hops, [day(1)] * len(hops), day(6), functional={"on", "in"})
        assert bounds(result) == bounds(result, 2) == (1e-20, 1e-20)
