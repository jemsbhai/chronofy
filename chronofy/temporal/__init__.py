"""Temporal gates, decay mixtures and local registration."""

from ._checks import passes_threshold
from .curves import EnsembleDecay, TTLDecay
from .gate import AsOfDecay, TemporalWindow
from .registry import DecayRegistry, DecaySpec

__all__ = [
    "passes_threshold",
    "AsOfDecay",
    "DecayRegistry",
    "DecaySpec",
    "EnsembleDecay",
    "TTLDecay",
    "TemporalWindow",
]
