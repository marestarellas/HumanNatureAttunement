"""
Tracks for fire named by what a viewer sees: glow, gusts, flicker.

Each function takes a driver and returns a list of ``Track`` objects for
``Score.extend``. Labels are renderer-independent (``fire.glow``,
``wind.gust``, ``fire.flicker``), so a Blender or engine adapter can map the
same score to its own fire parameters.

Drivers are expected in [-1, 1] (``Sine``) or with zero mean and unit SD
(``PowerLawNoise``, ``WindTurbulence``). ``Pacer`` runs in [0, 1], so use
``Affine(Pacer(...), scale=2, offset=-1)`` to centre it.
"""
from __future__ import annotations

from typing import List, Optional

from ..drivers import Driver
from ..score import Track

__all__ = ["breathing_glow", "gusts", "flicker_complexity", "puff_rate"]


def breathing_glow(driver: Driver, mean: float = 1.0, depth: float = 0.3,
                   lo: float = 0.05, hi: Optional[float] = None) -> List[Track]:
    """Heat release rises and falls with the driver (size, brightness and room light)."""
    return [Track("fire.intensity", driver, base=mean, depth=depth, lo=lo, hi=hi,
                  label="fire.glow")]


def gusts(driver: Driver, lean_mean: float = 0.0, lean_depth: float = 0.25,
          turbulence_mean: float = 1.0, turbulence_depth: float = 0.3) -> List[Track]:
    """Wind bends the flame and speeds up its flicker.

    Use ``WindTurbulence`` for gusts with a Kaimal spectrum.
    """
    return [
        Track("fire.lean", driver, base=lean_mean, depth=lean_depth, lo=-0.9, hi=0.9,
              label="wind.gust"),
        Track("fire.turbulence", driver, base=turbulence_mean, depth=turbulence_depth,
              lo=0.1, label="wind.gust.turbulence"),
    ]


def flicker_complexity(driver: Driver, mean: float = 1.0, depth: float = 0.25,
                       lo: float = 0.1) -> List[Track]:
    """Intensity with the temporal structure of the driver, for example 1/f^beta noise."""
    return [Track("fire.intensity", driver, base=mean, depth=depth, lo=lo,
                  label="fire.flicker")]


def puff_rate(driver: Driver, mean_hz: float = 2.0, depth_hz: float = 0.3,
              lo: float = 0.2) -> List[Track]:
    """Puffing frequency, the flame's own oscillation, moved by the driver."""
    return [Track("fire.puff_hz", driver, base=mean_hz, depth=depth_hz, lo=lo,
                  label="fire.puff")]
