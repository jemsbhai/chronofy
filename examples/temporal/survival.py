"""Fit a small synthetic catalog history, calibrate, check a path and replay a withdrawal."""

from datetime import datetime, timedelta, timezone

from chronofy.temporal.adaptive import (
    ConfidenceMap,
    Development,
    Followup,
    LearnedDecay,
    Notice,
    Outcome,
    Query,
    Stamp,
    Version,
    bounds,
)


def day(n: int) -> datetime:
    return datetime(2026, 5, 1, tzinfo=timezone.utc) + timedelta(days=n)


def fit_catalog() -> LearnedDecay:
    # Confirmed on the left day, first missing by the right day when observed.
    checks = [("catalog", 1, 4), ("desk", 14, 30), ("catalog", 30, None)]
    history = tuple(
        Followup(
            episode=f"placement-{i}",
            entity=f"item-{i}",
            kind="display",
            source=source,
            reference=f"fixture://history/{i}",
            origin=day(-50),
            last_alive=day(left - 50),
            lost_by=None if right is None else day(right - 50),
            label_available=day(-1),
            split="dev_fit",
        )
        for i, (source, left, right) in enumerate(checks)
    )
    data = Development(history, day(0), excluded_entities=frozenset({"atlas", "shelf"}))
    return LearnedDecay.fit(data)


def main() -> None:
    model = LearnedDecay.from_json(fit_catalog().to_json())
    # Synthetic, independent cases illustrate the API. Two labels cannot validate calibration.
    labels = []
    for i, correct in enumerate((False, True)):
        stamp = Stamp("catalog", f"fixture://check/{i}", day(1), day(2), day(3))
        item = Version(f"c{i}", f"book-{i}", "on", f"stand-{i}", "display", day(1), stamp)
        proposal = model.predict(item, Query(day(8 - i), day(10)))
        labels.append(
            Outcome(
                f"check-{i}", "dev_cal", day(10), day(11), proposal, correct, group=f"stand-{i}"
            )
        )
    calibration = model.calibrate(
        labels, target="fact", freeze=day(12), excluded_groups={"atlas-placement"}
    )
    mapping = ConfidenceMap.from_json(calibration.to_json(), model=model)

    witness = Stamp("catalog", "fixture://room", day(1), day(2), day(3))
    atlas = Version("a1", "atlas", "on", "shelf", "display", day(1), witness, 0.8)
    shelf = Version("s1", "shelf", "in", "gallery", "location", day(1), witness, 0.9)
    withdrawal = Notice(
        "a1", "withdrawn", None, Stamp("desk", "fixture://withdrawal", day(12), day(13), day(15))
    )
    notices = [withdrawal]
    for cutoff in (day(14), day(15)):
        query = Query(day(6), cutoff)
        atlas_result, shelf_result = model.predict_batch([atlas, shelf], query, notices)
        path = model.predict_path(
            [atlas, shelf], [day(6), day(6)], cutoff, notices, functional={"on", "in"}
        )
        confidence = mapping.evaluate(
            atlas_result, cutoff, case=f"lookup-{cutoff.day}", group="atlas-placement"
        )
        assert shelf_result.usable
        if cutoff == day(14):
            assert atlas_result.usable and path.usable and confidence is not None
            low, high = bounds(path)
            assert 0 <= low <= high <= min(atlas_result.score, shelf_result.score)
            print(f"Before withdrawal | path bounds [{low:.3f}, {high:.3f}]")
        else:
            assert atlas_result.reason == "withdrawn" and not path.usable
            assert confidence is None
            print("At withdrawal | no supported path or confidence")


if __name__ == "__main__":
    main()
