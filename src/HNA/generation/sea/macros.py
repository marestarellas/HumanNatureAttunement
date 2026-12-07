"""
Tracks for the sea named by what a viewer sees: light, wind gusts, wave groups.

Each function takes a driver and returns a list of ``Track`` objects for
``Score.extend``. The tracks carry a renderer-independent ``label``
(``light.intensity``, ``wind.gust``, ``waves.group``) so other renderers
can map the same score to their own parameters.

Drivers are expected in [-1, 1] (``Sine``) or with zero mean and unit SD
(``PowerLawNoise``, ``WindTurbulence``); ``Pacer`` runs in [0, 1], so use
``Affine(Pacer(...), scale=2, offset=-1)`` to centre it.
"""
from __future__ import annotations

from typing import List, Optional

from ..drivers import Driver
from ..score import Track

__all__ = ["light", "sun", "sun_elevation", "wind_gusts", "wave_groups", "camera_sway"]


def light(driver: Driver, mean: float = 1.0, depth: float = 0.3,
          lo: float = 0.05, hi: Optional[float] = None) -> List[Track]:
    """Overall illumination (sky and sun together), as cloud cover changes it.

    Acts as ``image.gain`` in linear light, so the same track applies to
    rendered and filmed scenes.
    """
    return [Track("image.gain", driver, base=mean, depth=depth, lo=lo, hi=hi,
                  label="light.intensity")]


def sun(driver: Driver, mean: float = 1.0, depth: float = 0.5,
        lo: float = 0.0, hi: Optional[float] = None) -> List[Track]:
    """Direct sunlight only (glints, sunlit wave faces, foam), sky light unchanged."""
    return [Track("sun.intensity", driver, base=mean, depth=depth, lo=lo, hi=hi,
                  label="light.sun")]


def sun_elevation(driver: Driver, mean_deg: float = 25.0, depth_deg: float = 5.0) -> List[Track]:
    """Sun height, which moves the glitter path and the shading."""
    return [Track("sun.elevation_deg", driver, base=mean_deg, depth=depth_deg,
                  lo=1.0, hi=89.0, label="light.elevation")]


def wind_gusts(driver: Driver, chop_index: int = 1, chop_mean_m: float = 0.5,
               chop_depth_m: float = 0.3, foam_mean: float = 0.3,
               foam_depth: float = 0.25) -> List[Track]:
    """Gusts raise the short wind-driven waves and the foam together.

    The sea needs a wind-sea component at ``chop_index`` (a short-period
    ``WaveComponent``, for example 0.4 to 0.6 Hz). The long swell keeps its
    height, as it does at sea, where swell comes from distant storms.
    """
    return [
        Track(f"components[{chop_index}].amplitude_m", driver, base=chop_mean_m,
              depth=chop_depth_m, lo=0.0, label="wind.gust"),
        Track("water.foam_coverage", driver, base=foam_mean, depth=foam_depth,
              lo=0.0, hi=1.0, label="wind.gust.foam"),
    ]


def wave_groups(driver: Driver, component_index: int = 0, mean_m: float = 0.8,
                depth_m: float = 0.5) -> List[Track]:
    """Sets of larger waves arriving at the driver's rhythm."""
    return [Track(f"components[{component_index}].amplitude_m", driver, base=mean_m,
                  depth=depth_m, lo=0.0, label="waves.group")]


def camera_sway(driver: Driver, mean_deg: float = -8.0, depth_deg: float = 1.0) -> List[Track]:
    """Camera pitch, as on a boat or a hand-held shot."""
    return [Track("camera.pitch_deg", driver, base=mean_deg, depth=depth_deg,
                  label="camera.sway")]
