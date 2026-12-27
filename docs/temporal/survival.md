# Learning how long a version lasts

Use `chronofy.temporal.adaptive` for a record known to have been in force
at observation, with an uncertain end. For a known schedule use a
[version window](README.md#version-windows). For a forecast beyond the
knowledge cutoff, see [contextual hazards](hazards.md).

## Quick start

The catalog confirmed an edition on the third day after observation. It
was gone by the ninth day. We can train on that interval without guessing
an exact removal date. The one-component bank here makes the arithmetic
easy to check. Run [survival.py](../../examples/temporal/survival.py) for a
multi-component fit, calibration, path checks and a withdrawal.

```python
from datetime import datetime, timedelta, timezone
from math import isclose

from chronofy.temporal.adaptive import Curve, Development, Followup, LearnedDecay

origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
day = timedelta(days=1)
episode = Followup(
    "shelf-1", "edition-a", "display", "desk", "fixture://checks/1",
    origin, origin + 3 * day, origin + 9 * day, origin + 10 * day, "dev_fit",
)
cohort = Development((episode,), freeze=origin + 12 * day)
model = LearnedDecay.fit(cohort, bank=[Curve("linear", scale=12)])
saved = model.to_json()
restored = LearnedDecay.from_json(saved)
p = restored.conditional(
    kind="display", source="desk", known_as_of=origin + 13 * day,
    age_days=6, left_days=3, right_days=9,
)
assert isclose(p, 0.5)
```

For linear survival over 12 days, survival at days 3, 6 and 9 is 0.75,
0.5 and 0.25 respectively. Conditioning on a loss between days 3 and 9
gives `(0.5 - 0.25) / (0.75 - 0.25) = 0.5`. This calculation has unit
source quality and no version lookup.

## Fit inputs

- `Followup(episode, entity, kind, source, reference, origin, last_alive, lost_by, label_available, split)`
  describes one continuous placement. Use timezone-aware instants.
  `origin <= last_alive <= label_available` must hold. A verified absence
  requires `last_alive < lost_by <= label_available`. If the end remains
  unknown, set `lost_by=None` and supply a confirmation after origin.
  Use `split="dev_fit"` and a unique episode ID.
- `Development(episodes, freeze, ...)` freezes a nonempty cohort.
  All labels must be available by the freeze. Declare held-out IDs with
  `excluded_entities`, `excluded_sources`, `excluded_kinds` and
  `excluded_episodes`. The caller must identify duplicates and related
  cases across splits.
- `LearnedDecay.fit(development, bank=None, *, type_strength=12, source_strength=24)`
  learns weights from the probability of loss in each observed interval
  or survival through each last confirmation. It pools the records,
  then shrinks type weights toward the pool and type/source weights
  toward the type. Both strengths must be positive. Missing support
  or a failed numerical fit raises an error. Inspection schedules biased
  toward likely losses can distort the estimates.

The default bank has 30 components. Supply 1–4,096 entries to override
it. `Curve(family, scale=1, shape=1)` uses a positive scale in elapsed days
of 86,400 seconds. Choices are `ttl`, `linear`, `weibull`, `power` and
`invariant`. Only Weibull and power use a positive shape other than one.
Use default parameters for an invariant curve. A linear component reaches
zero at its scale. This differs from the rate argument of `LinearDecay`.

`Steps(name, grid, values)` describes a right-continuous survival table.
Begin at age zero and value one. Use a strictly increasing grid and
nonincreasing probabilities. The final value persists beyond the grid.
`freeze_chronofy(backend, *, name, kind, grid)` samples a trusted age-only
curve at unit quality and returns checked steps. Export contains the table
alone. Use a separate eligibility check for hard validity conditions.

## Predictions and version history

Keep an immutable version ID for each continuous spell. A later recurrence
is a new version even if the wording matches. Supply all notices, retaining
when the system actually learned each one.

| Input | Meaning |
| --- | --- |
| `Stamp(source, reference, observed, published, available)` | Require observation ≤ publication ≤ availability. A stamp is visible beginning at availability. |
| `Version(version_id, subject, predicate, value, kind, effective_from, evidence, quality=1, invariant=False, value_kind="entity")` | The original stamp attests the record from effective start through observation. Quality is in [0, 1]. A literal value can end a path. |
| `Notice(version_id, kind, effective, evidence)` | `alive` confirms continuity. `absent` sets an upper bound. `ends` specifies an exact exclusive end. `withdrawn` takes `effective=None` and retracts the entire assertion when visible. |
| `Query(target, known_as_of)` | The target must be at or before the knowledge cutoff. The fitted model must be available by that cutoff. |

`model.predict(version, query, notices=())` checks visible evidence,
including retractions. For a target after the last confirmation, it
conditions survival on the available observations. Age runs from initial
observation to the target. An unseen source falls back to its type and
an unseen type to the pooled mixture. The returned `Decision` includes
`admissible`, `reason`, `score` and `usable`. Quality enters once.
Check `usable` before ranking. `unsupported_interval` can be admissible
with a zero score. Do not convert that failure into a positive match.

- `predict_batch(versions, query, notices=())` preserves input order.
  Two different records sharing a version ID raise an error.
- `conditional(*, kind, source, known_as_of, age_days, left_days=0, right_days=None)`
  exposes unit survival through the given age conditional on a lifetime
  in `(left_days, right_days]`. With an open right end only continuation
  is known. Witnesses imply one at or before the left end and zero at
  or beyond a finite right end. An unresolved interior may raise
  `NoSupport`. Supply elapsed days directly, avoiding intermediate rounding.
- `bind(*, valid_at, version_for, notices=())` returns an `AdaptiveDecay`
  for existing Chronofy filters. The lookup receives a copy of the fact
  and must match `metadata["version_id"]`, type, source, quality and
  observation and publication times. The adapter already gates evidence.
  Keep it outside curve ensembles.

## Path uncertainty and calibration

`predict_path(versions, targets, known_as_of, notices=(), *, functional)`
checks a supplied forward chain with one target per hop. An intermediate
value must be an entity matching the next subject. Declare predicates
allowing only one simultaneous value in `functional`. Forced overlaps
of conflicting values reject a path. Repeated versions contribute their
latest target once.

For a usable path, `bounds(path)` returns Fréchet limits for the conjunction
of its distinct marginal scores, without assuming independent hops.
`bounds(path, gamma=2)` varies survival odds by a factor of two at fixed
quality. These ranges describe dependence and sensitivity. They do not
provide empirical coverage guarantees.

Fit confidence on a **separate, later** set of labeled proposals before
abstention. Supply an `Outcome(case, split, known_as_of, label_available,
proposal, correct, group=None, policy=...)` per eligible proposal. Require
`split="dev_cal"`, unique cases, boolean labels and
`model.freeze < known_as_of <= label_available <= calibration freeze`.
Group related cases together. Omitting a group uses the case ID.

1. Fit with `model.calibrate(outcomes, target="fact", freeze=...)` for
   a monotone map of individual scores. Fit a separate `target="joint"`
   map for path midpoints. Set `excluded_cases` and `excluded_groups`
   to collections of reserved IDs, such as `excluded_groups={"stand-0"}`.
   Each ID must be a nonblank string. A bare string or bytes value raises
   `ValueError` before the first outcome is read. An empty collection
   reserves no IDs. The default policy assumes direct proposals.
   For a retrieval pipeline pass the same explicit
   `CalibrationPolicy(retriever, selection, feature)` revisions as
   `policy` on every outcome, fit and prediction.
2. Use `mapping.predict(proposal, known_as_of)` for serving at or after
   the calibration freeze. For a held-out check, call
   `mapping.evaluate(proposal, known_as_of, case=..., group=...)`
   with a strictly later cutoff and disjoint case and group IDs.
   Unusable proposals return `None`. A changed model, endpoint, clock
   or policy fails validation.
3. Save with `mapping.to_json()`. Restore with
   `ConfidenceMap.from_json(text, model=model)`. Preserve the model's
   original JSON, policy revisions and input provenance. If the model or
   selection policy changes, calibrate again with appropriate labels.

The `chronofy.survival` and `chronofy.calibration` v1 formats accept up to
4,194,304 characters, 262,144 values and depth 32 in Python. They use UTC
with six fractional digits. The model ID detects mismatches and does not
authenticate a file. Treat case and group digests as sensitive. The
[TypeScript companion](https://github.com/jemsbhai/chronofy/blob/python-v0.2.0/npm/README.md) supports frozen conditional
survival with millisecond-aligned instants. Model fitting, notice and path
checks, and calibration run in Python.
