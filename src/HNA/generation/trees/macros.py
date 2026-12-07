"""
Tracks for trees in wind named by what a viewer sees.

Each function takes a driver and returns a list of ``Track`` objects for
``Score.extend``. Labels are renderer-independent (``wind.gust``,
``wind.rhythm``, ``wind.complexity``), so an engine adapter can map the
same score to its own wind parameters.

Wind speed sets how much the trees move. Leaf flutter grows with speed and
the buffeting of branches grows with the square of speed, so the motion
energy of a clip follows the wind speed. The natural gusts of the scene
(``wind.turbulence``) add their own fluctuation on top. For a driver to set
the temporal structure of the motion, the macros below lower the natural
turbulence, so the driver carries most of the change.

Drivers are expected in [-1, 1] (``Sine``) or with zero mean and unit SD
(``PowerLawNoise``, ``WindTurbulence``). ``Pacer`` runs in [0, 1], so use
``Affine(Pacer(...), scale=2, offset=-1)`` to centre it.
"""
from __future__ import annotations

from typing import List

from ..drivers import Constant, Driver
from ..score import Track

__all__ = ["wind_gusts", "breathing_sway", "gust_complexity", "sunlight"]


def wind_gusts(driver: Driver, mean_ms: float = 6.0, depth_ms: float = 3.0,
               turbulence: float = 0.12) -> List[Track]:
    """Gusts: the wind speed follows the driver (for example ``WindTurbulence``)."""
    return [Track("wind.speed_ms", driver, base=mean_ms, depth=depth_ms, lo=0.0,
                  label="wind.gust"),
            Track("wind.turbulence", Constant(turbulence), base=0.0, depth=1.0,
                  label="wind.turbulence")]


def breathing_sway(driver: Driver, mean_ms: float = 4.0, depth_ms: float = 3.0,
                   turbulence: float = 0.08) -> List[Track]:
    """Wind that rises and falls at a slow rhythm, such as 0.1 Hz (6 per minute).

    The trees move more when the wind rises and settle when it falls, so
    motion energy follows the driver. Use ``Sine`` or a centred ``Pacer``.
    """
    return [Track("wind.speed_ms", driver, base=mean_ms, depth=depth_ms, lo=0.0,
                  label="wind.rhythm"),
            Track("wind.turbulence", Constant(turbulence), base=0.0, depth=1.0,
                  label="wind.turbulence")]


def gust_complexity(driver: Driver, mean_ms: float = 4.5, depth_ms: float = 2.0,
                    turbulence: float = 0.05) -> List[Track]:
    """Wind speed with the temporal structure of the driver, for 1/f studies.

    Pass ``PowerLawNoise(beta=...)``. The natural turbulence is kept low,
    so the exponent of the motion follows the driver's exponent.
    """
    return [Track("wind.speed_ms", driver, base=mean_ms, depth=depth_ms, lo=0.3,
                  label="wind.complexity"),
            Track("wind.turbulence", Constant(turbulence), base=0.0, depth=1.0,
                  label="wind.turbulence")]


def sunlight(driver: Driver, mean: float = 1.0, depth: float = 0.4,
             lo: float = 0.0) -> List[Track]:
    """Direct sunlight on leaves, bark and ground, as passing clouds change it."""
    return [Track("sun.intensity", driver, base=mean, depth=depth, lo=lo,
                  label="light.sun")]
