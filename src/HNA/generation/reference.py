"""Filmed reference values for the rendered scenes.

``FILMED`` holds, per family of natural scene, the median and quartiles of
fingerprint measures over openly licensed filmed clips (Internet Archive,
Creative Commons or public domain). Each clip was cut to an excerpt without
scene changes, resized to 320 px and written as all-intra H.264, and its
values are medians over 60 s segments. Shares are fractions of the power
above 0.02 Hz of the named signal (``frame_diff`` is motion energy,
``luminance`` the mean light of the frame).

    from HNA.generation.reference import compare_to_filmed

    table = compare_to_filmed("fire.mp4", "fire")     # one row per measure

A row gives the value of the clip, the filmed median and quartiles, and
``inside``, true when the value lies between the quartiles. ``distance`` is
the gap to the median in units of the interquartile range, on a log scale for
shares.

The filmed clips come from the Internet Archive. 15 of the 24 sources keep
peaks of their video codec, which raise the filmed shares at 4 to 13 Hz.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

__all__ = ["FILMED", "N_CLIPS", "FAMILY_OF_SCENE", "compare_to_filmed", "distance_to_filmed"]

N_CLIPS = {'sea': 10, 'fire': 5, 'foliage': 5, 'flowing_water': 4, 'rain_snow': 6}

#: rendered scene -> family of filmed clips it is compared with
FAMILY_OF_SCENE = {"sea": "sea", "fire": "fire", "trees": "foliage"}

FILMED: Dict[str, Dict[str, Dict[str, float]]] = {'sea': {'frame_diff.power_breathing': {'median': 0.29596, 'q1': 0.11049, 'q3': 0.37626},
         'frame_diff.power_cardiac': {'median': 0.01125, 'q1': 0.00711, 'q3': 0.02985},
         'frame_diff.power_delta': {'median': 0.02709, 'q1': 0.01598, 'q3': 0.05255},
         'frame_diff.power_theta': {'median': 0.026, 'q1': 0.00825, 'q3': 0.07209},
         'frame_diff.power_alpha': {'median': 0.02042, 'q1': 0.00792, 'q3': 0.13939},
         'luminance.power_breathing': {'median': 0.3127, 'q1': 0.13157, 'q3': 0.49243},
         'luminance.power_cardiac': {'median': 0.00907, 'q1': 0.00228, 'q3': 0.04263},
         'luminance.power_delta': {'median': 0.00914, 'q1': 0.0014, 'q3': 0.02446},
         'luminance.power_theta': {'median': 0.00083, 'q1': 0.00023, 'q3': 0.00678},
         'luminance.power_alpha': {'median': 0.00023, 'q1': 2e-05, 'q3': 0.00843},
         'frame_diff.beta': {'median': 1.02936, 'q1': 0.86174, 'q3': 1.93821},
         'luminance.beta': {'median': 2.91114, 'q1': 2.1606, 'q3': 3.13889},
         'frame_diff.dfa_alpha': {'median': 1.31567, 'q1': 1.01053, 'q3': 1.49402},
         'luminance.dfa_alpha': {'median': 1.72453, 'q1': 1.43129, 'q3': 1.82573}},
 'fire': {'frame_diff.power_breathing': {'median': 0.13476, 'q1': 0.09711, 'q3': 0.17829},
          'frame_diff.power_cardiac': {'median': 0.15393, 'q1': 0.12848, 'q3': 0.2345},
          'frame_diff.power_delta': {'median': 0.25948, 'q1': 0.25149, 'q3': 0.38862},
          'frame_diff.power_theta': {'median': 0.08583, 'q1': 0.06626, 'q3': 0.11541},
          'frame_diff.power_alpha': {'median': 0.04489, 'q1': 0.04388, 'q3': 0.12144},
          'luminance.power_breathing': {'median': 0.25575, 'q1': 0.14554, 'q3': 0.37071},
          'luminance.power_cardiac': {'median': 0.1254, 'q1': 0.07413, 'q3': 0.23785},
          'luminance.power_delta': {'median': 0.21514, 'q1': 0.06727, 'q3': 0.24629},
          'luminance.power_theta': {'median': 0.0162, 'q1': 0.0082, 'q3': 0.02834},
          'luminance.power_alpha': {'median': 0.00781, 'q1': 0.00455, 'q3': 0.02414},
          'frame_diff.beta': {'median': 0.78523, 'q1': 0.639, 'q3': 0.98051},
          'luminance.beta': {'median': 1.5465, 'q1': 1.1419, 'q3': 1.98588},
          'frame_diff.dfa_alpha': {'median': 0.76691, 'q1': 0.73921, 'q3': 0.82498},
          'luminance.dfa_alpha': {'median': 0.89937, 'q1': 0.64557, 'q3': 1.05109}},
 'foliage': {'frame_diff.power_breathing': {'median': 0.12979, 'q1': 0.04057, 'q3': 0.22033},
             'frame_diff.power_cardiac': {'median': 0.10303, 'q1': 0.06844, 'q3': 0.1448},
             'frame_diff.power_delta': {'median': 0.1138, 'q1': 0.10489, 'q3': 0.16794},
             'frame_diff.power_theta': {'median': 0.02982, 'q1': 0.0242, 'q3': 0.05965},
             'frame_diff.power_alpha': {'median': 0.05498, 'q1': 0.01482, 'q3': 0.15164},
             'luminance.power_breathing': {'median': 0.23471, 'q1': 0.21761, 'q3': 0.30911},
             'luminance.power_cardiac': {'median': 0.02123, 'q1': 0.00949, 'q3': 0.12641},
             'luminance.power_delta': {'median': 0.01685, 'q1': 0.00802, 'q3': 0.09079},
             'luminance.power_theta': {'median': 0.00272, 'q1': 0.00103, 'q3': 0.00295},
             'luminance.power_alpha': {'median': 0.00159, 'q1': 0.00153, 'q3': 0.00163},
             'frame_diff.beta': {'median': 1.31047, 'q1': 1.04411, 'q3': 1.31765},
             'luminance.beta': {'median': 2.50306, 'q1': 2.15856, 'q3': 2.58147},
             'frame_diff.dfa_alpha': {'median': 0.95176, 'q1': 0.93708, 'q3': 1.07824},
             'luminance.dfa_alpha': {'median': 1.15559, 'q1': 1.08195, 'q3': 1.34581}},
 'flowing_water': {'frame_diff.power_breathing': {'median': 0.17092, 'q1': 0.12024, 'q3': 0.18937},
                   'frame_diff.power_cardiac': {'median': 0.10731, 'q1': 0.01843, 'q3': 0.21179},
                   'frame_diff.power_delta': {'median': 0.26225, 'q1': 0.10703, 'q3': 0.38742},
                   'frame_diff.power_theta': {'median': 0.14729, 'q1': 0.09069, 'q3': 0.20505},
                   'frame_diff.power_alpha': {'median': 0.07548, 'q1': 0.0389, 'q3': 0.09955},
                   'luminance.power_breathing': {'median': 0.13479, 'q1': 0.07836, 'q3': 0.20478},
                   'luminance.power_cardiac': {'median': 0.00849, 'q1': 0.00271, 'q3': 0.05356},
                   'luminance.power_delta': {'median': 0.01703, 'q1': 0.00211, 'q3': 0.10117},
                   'luminance.power_theta': {'median': 0.0288, 'q1': 0.00019, 'q3': 0.0684},
                   'luminance.power_alpha': {'median': 0.00101, 'q1': 0.00051, 'q3': 0.0271},
                   'frame_diff.beta': {'median': 0.75179, 'q1': 0.48685, 'q3': 1.23325},
                   'luminance.beta': {'median': 2.12147, 'q1': 1.50783, 'q3': 2.59042},
                   'frame_diff.dfa_alpha': {'median': 1.01305, 'q1': 0.65674, 'q3': 1.36445},
                   'luminance.dfa_alpha': {'median': 1.46924, 'q1': 1.14649, 'q3': 1.73419}},
 'rain_snow': {'frame_diff.power_breathing': {'median': 0.43777, 'q1': 0.16966, 'q3': 0.4626},
               'frame_diff.power_cardiac': {'median': 0.08069, 'q1': 0.06542, 'q3': 0.10812},
               'frame_diff.power_delta': {'median': 0.11115, 'q1': 0.05917, 'q3': 0.20791},
               'frame_diff.power_theta': {'median': 0.02918, 'q1': 0.01286, 'q3': 0.10692},
               'frame_diff.power_alpha': {'median': 0.0698, 'q1': 0.041, 'q3': 0.09861},
               'luminance.power_breathing': {'median': 0.22508, 'q1': 0.18294, 'q3': 0.37588},
               'luminance.power_cardiac': {'median': 0.01739, 'q1': 0.00833, 'q3': 0.03676},
               'luminance.power_delta': {'median': 0.02305, 'q1': 0.00679, 'q3': 0.05562},
               'luminance.power_theta': {'median': 0.00817, 'q1': 0.00068, 'q3': 0.03532},
               'luminance.power_alpha': {'median': 0.25078, 'q1': 0.12654, 'q3': 0.37502},
               'frame_diff.beta': {'median': 1.66893, 'q1': 0.88435, 'q3': 2.15008},
               'luminance.beta': {'median': 1.91389, 'q1': 1.59559, 'q3': 2.2912},
               'frame_diff.dfa_alpha': {'median': 1.11005, 'q1': 0.90788, 'q3': 1.20499},
               'luminance.dfa_alpha': {'median': 1.51657, 'q1': 1.37554, 'q3': 1.70378}}}

DEFAULT_METRICS = ("frame_diff.power_breathing", "frame_diff.power_cardiac", "frame_diff.power_delta",
                   "frame_diff.power_theta", "frame_diff.power_alpha", "frame_diff.beta",
                   "luminance.power_breathing", "luminance.power_delta", "luminance.power_theta",
                   "luminance.power_alpha", "luminance.beta")


def compare_to_filmed(clip, family: str, metrics: Optional[Sequence[str]] = None, **fingerprint_params):
    """Fingerprint measures of ``clip`` beside the filmed values of ``family``.

    ``clip`` is a video path or a fingerprint dict
    (``HNA.modalities.video.fingerprint``). Returns a DataFrame with the
    columns ``metric``, ``value``, ``median``, ``q1``, ``q3``, ``inside``
    and ``distance``.
    """
    import pandas as pd
    if family not in FILMED:
        raise KeyError(f"unknown family {family!r}, known: {sorted(FILMED)}")
    if isinstance(clip, dict):
        fp = clip
    else:
        from ..modalities.video import fingerprint
        fingerprint_params.setdefault("target_long", 160)
        fp = fingerprint(str(clip), **fingerprint_params)
    ref = FILMED[family]
    rows = []
    for m in (metrics or DEFAULT_METRICS):
        r, v = ref[m], float(fp.get(m, np.nan))
        if ".power_" in m:
            f = lambda x: np.log10(max(float(x), 1e-6))
        else:
            f = float
        iqr = max(f(r["q3"]) - f(r["q1"]), 1e-9)
        rows.append(dict(metric=m, value=v, median=r["median"], q1=r["q1"], q3=r["q3"],
                         inside=bool(r["q1"] <= v <= r["q3"]),
                         distance=(f(v) - f(r["median"])) / iqr if np.isfinite(v) else np.nan))
    return pd.DataFrame(rows)


def distance_to_filmed(clip, family: str, metrics: Optional[Sequence[str]] = None, **fingerprint_params) -> float:
    """Mean absolute ``distance`` over the measures (0 at the filmed medians)."""
    t = compare_to_filmed(clip, family, metrics, **fingerprint_params)
    return float(np.nanmean(np.abs(t["distance"])))
