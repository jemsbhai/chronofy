"""Sensitivity of competing paths to informative inspection or publication."""

from __future__ import annotations

from math import fsum

from .curves import number
from .logic import Path


def bounds(proposal: Path, gamma: float = 1.0) -> tuple[float, float]:
    """Distort survival odds, keeping quality fixed, then bound the conjunction."""
    g = number(gamma)
    if g < 1:
        raise ValueError("Odds multiplier must be at least one")
    if not proposal.usable:
        return (0.0, 0.0)
    if g == 1:
        return (proposal.lower, proposal.upper)
    lows, highs = [], []
    for d in proposal.distinct:
        q = d.quality
        p = min(1.0, d.score / q)
        lows.append(q * (p / (p + g * (1.0 - p))))
        highs.append(q * (p / (p + (1.0 - p) / g)))
    upper = min(highs)
    return (min(upper, max(0.0, fsum([1 - len(lows), *lows]))), upper)
