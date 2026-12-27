# Choosing a temporal policy

A museum has moved its exhibit to a different room. A visitor asks which
room held it last Tuesday. Today's assignment may be both fresher and
more similar to the question. Check the historical assignment **before**
ranking records.

| If you know… | Use | Result |
| --- | --- | --- |
| The lifetime of an observation | [`TTLDecay`](#expiry-and-mixtures) | Source weight up to a deadline |
| Several plausible age curves | [`EnsembleDecay`](#expiry-and-mixtures) | A weighted score by type |
| Which versions applied and when they were visible | [`TemporalWindow` and `AsOfDecay`](#version-windows) | Eligibility and a gated score |
| When versions were last confirmed and first absent | [`LearnedDecay`](survival.md) | Evidence-conditioned survival, path bounds and optional calibration |
| History available now and a frozen replacement model | [`ContextualHazard`](hazards.md) | Event risk and survival at future horizons |

## Runnable examples

The Python base package includes all five choices. Under Python 3.10–3.12,
create a virtual environment and install the package from the repository
root. For a built distribution, install its wheel in place of `.` and
run the same scripts. They use only synthetic inputs, with no network
calls or model downloads.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/temporal/curves.py
python examples/temporal/versions.py
python examples/temporal/survival.py
python examples/temporal/hazards.py
```

| Script | What to check |
| --- | --- |
| [curves.py](../../examples/temporal/curves.py) | The two-day scores are 0.70 and 0.60 after a configuration round trip. |
| [versions.py](../../examples/temporal/versions.py) | May 6 supports the atrium. On May 7 the system abstains on the same question. |
| [survival.py](../../examples/temporal/survival.py) | A withdrawal removes support for a two-hop path. |
| [hazards.py](../../examples/temporal/hazards.py) | Two-hour survival is 0.125. The second score is zero at expiry. |

See also [migration from 0.1.x](migration.md), the [main API reference](../../README.md#api-reference)
and the [JavaScript and TypeScript guide](https://github.com/jemsbhai/chronofy/blob/python-v0.2.0/npm/README.md). The examples
illustrate calculations and do not measure performance on real data.

## Version windows

Let **T** be the instant the question asks about and **K** the last instant
whose information the system may use. Each version needs a stable identifier
and a record of when it could be used.

```python
from datetime import datetime, timedelta, timezone
from chronofy import AsOfDecay, TTLDecay, TemporalFact, TemporalWindow

start = datetime(2026, 5, 1, tzinfo=timezone.utc)
day = timedelta(days=1)
fact = TemporalFact(
    content="The exhibit occupies the atrium.",
    timestamp=start,
    publication_timestamp=start + day,
    source_quality=0.8,
    metadata={"version_id": "A"},
)
windows = {
    "A": TemporalWindow(
        valid_from=start, valid_to=start + 3 * day, known_from=start + day,
        withdrawn_at=start + 6 * day,
    )
}
gate = AsOfDecay(
    TTLDecay(default_ttl=7),
    valid_at=start + day,
    window_for=lambda item: windows[item.metadata["version_id"]],
)
assert not gate.is_eligible(fact, start)
assert gate.compute(fact, start + 5 * day) == 0.8
assert gate.compute(fact, start + 6 * day) == 0.0
```

Here the original schedule announced a planned move. The assertion was
retracted later. The two events have different effects on the history.

| Field or argument | Check |
| --- | --- |
| `TemporalWindow(valid_from, valid_to, known_from, known_until=None, withdrawn_at=None)` | Supply both starts. Use `None` for each open end. A finite end must follow its start. |
| `AsOfDecay(backend, *, valid_at=T, window_for=lookup)` | The local read-only lookup receives one fact and returns that version's window. Bind the complete scoring curve here. |
| `valid_from`, `valid_to` | T must lie in the start-inclusive, end-exclusive window. An earlier T can still qualify after a move. |
| `known_from`, `known_until` | K must lie in this separate start-inclusive, end-exclusive window. |
| `withdrawn_at` | At and after this knowledge time every T is excluded. |
| `fact.timestamp`, `fact.publication_timestamp` | Observation and any supplied publication must be at or before K. Missing publication imposes no additional bound. |
| `gate.is_eligible(fact, K)` | Tests those rules only. A separate TTL or score cutoff can still exclude the fact. |
| `gate.compute(fact, K)` | Returns zero when blocked. Otherwise scores observation age at K, even for a historical T. |

Use timezone-aware instants. Chronofy compares them in UTC. T may be
later than K for an already announced schedule. Store revisions of windows
as they were known. If an end was only learned later, closing that window
for every historical query leaks information. Keep the previous view for
older cutoffs and open a new knowledge interval at the correction time.

**Filter before ranking.** Restrict the candidate set before fitting any
ranking statistics, combining with similarity or choosing the top results.
Use `is_eligible` plus a positive-score check if expired facts must disappear.
A zero score can enter a tie or pass an inclusive threshold of zero. A missing
window should raise or lead to abstention. A gate alone cannot resolve two
overlapping claims. Keep version IDs for citations and verify every step of a
reasoning trace at the same K. [versions.py](../../examples/temporal/versions.py)
connects the gate to `EpistemicFilter`, `TemporalScorer` and `STLVerifier`.

## Expiry and mixtures

The following APIs are available in both `chronofy` and `chronofy.temporal`.
Each decay backend supports `compute(fact, query_time)` and ordered
`compute_batch(facts, query_time)`.

- `TTLDecay(default_ttl, ttl=None, time_unit="days")` requires an explicit
  fallback. `ttl` maps fact types to overriding durations. A version with
  source quality q and observation age a scores q while `0 <= a < lifetime`.
  A zero lifetime expires immediately. `None` keeps weight after observation.
  Numeric lifetimes must be finite and nonnegative. Units are `days`,
  `hours` and `seconds`. A day means 86,400 elapsed seconds. Python expires
  at the first representable microsecond at or beyond the decimal duration.
- `EnsembleDecay(components, weights, weights_by_type=None)` uses the
  fallback vector unless the fact type has an override. Supply one finite
  nonnegative weight per component, with at least one positive weight per
  vector. `weights_for(fact_type)` returns the normalized tuple. A zero
  weight skips its component. Active components receive unit source
  quality. The output is q times the weighted mean of their multipliers.
  A TTL component expiring removes only its own contribution. For a mandatory
  deadline, enforce a separate time rule outside the mixture.
- TTL and ensemble backends return `None` from `get_beta(fact_type)`.
  `EnsembleMethod` continues to combine parameter estimates. A combination
  of curves can produce a different score from a curve with a combined rate.
  Nonincreasing components with fixed weights preserve monotonicity.
- `passes_threshold(score, threshold)` checks finite values in [0, 1].
  Zero always fails. A positive score passes when rounding each input with
  `floor(x * 1e12 + 0.5)` puts the score at or above the threshold. Use
  this explicit rule for shared Python and TypeScript decisions. Time
  comparisons remain exact, and existing filters keep their own semantics.

New age curves exclude observations after the query time. Both times
may be naive or both aware for ungated scoring. Mixing the two raises an
error. For a versioned system use aware clocks throughout. Put policies
that implement `is_eligible` at the outside of a calculation. They cannot
be components of another curve or gate.

## Registry and JSON

`DecayRegistry()` has its own local namespace. A `DecaySpec` contains
exactly `name`, `version` and `params`. Use integer versions 1–2147483647
and names matching `[a-z][a-z0-9_]{0,63}`. Use nonblank type names.
Reserved built-in names cannot be overridden at any version.

```python
from chronofy import DecayRegistry, DecaySpec

registry = DecayRegistry()
spec: DecaySpec = {
    "name": "ttl",
    "version": 1,
    "params": {"default_ttl": 7, "ttl": {"queue": 0, "archive": None}},
}
saved = registry.dump_config(spec)
restored = registry.load_config(saved)
assert registry.migrate_config(registry.canonical_json(spec)) == saved
```

Every built-in below has version 1. Age curves accept `time_unit`.
The fallback parameter applies when the fact type lacks a configured
value. For exponential decay, existing defaults include `general`. Set
that type in `beta` to override it explicitly.

| Name | Parameters |
| --- | --- |
| `ttl` | Required `default_ttl`, optional `ttl` |
| `exponential` | `beta`, `default_beta` |
| `half_life` | `half_life`, `default_half_life` |
| `linear` | `rate`, `default_rate` |
| `power_law` | `exponent`, `default_exponent` |
| `weibull` | `scale`, `shape`, `default_scale`, `default_shape` |
| `ensemble` | Nested declarations in `components`, `weights` and optional `weights_by_type`. Set units on each child. |

### Trusted implementations

- `register(name, version, backend)` registers a stateless `DecayFunction`
  instance. Its direct API should include source quality, as usual.
- `register_function(name, version, fn)` receives a function taking
  `(unit_quality_fact, cutoff)`. Return a finite multiplier in [0, 1].
  Instance and function registrations both require empty `params`.
- `register_factory(name, version, factory)` supplies the local factory
  with a fresh dictionary. Validate the entire parameter schema before
  returning a `DecayFunction`. A registered name can invoke local code.
  Never interpret parameters as code, commands or import paths.
- `keys()` lists all registered name/version pairs in sorted order.
  Duplicate registrations raise an error. Instances are probed when
  registered, and factories when built. Probes include naive timestamps.
  Runtime calls to registered custom curves use isolated unit-quality
  copies and restore source quality once.

[The complete example](../../examples/temporal/curves.py) registers all
three kinds. Validation checks shape and score bounds. It cannot make
untrusted application code safe.

### Loading and saving

| Method | Input and effect |
| --- | --- |
| `build(spec)`, `from_json(text)` | Resolve a bare declaration from data or original JSON text. |
| `canonical_json(spec)` | Encode a deterministic data snapshot without name resolution. |
| `dump_config(spec)` | Validate names and structure, then save the `chronofy.decay` v1 envelope with keys `schema`, `version`, `curve`. |
| `migrate_config(text)` | Validate a bare declaration or v1 envelope, preserving component versions. |
| `load_config(text)` | Resolve the envelope against this registry. |

Loading original text lets the reader reject duplicate keys and fractional
version tokens. The Python reader limits documents to 65,536 characters,
4,096 values and depth 32. Saving and migration never dispatch local
factories. A factory's own parameter checks run when the curve is built.
Recreate the trusted registrations before loading custom keys. Archive their
implementation versions separately. No callback, lookup or executable
object travels in the JSON.
