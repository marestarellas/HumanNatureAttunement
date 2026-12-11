"""Every modality as Signals.

The toolbox handles two kinds of signal, and both end as ``HNA.core.Signal``
objects that features and coupling methods accept alike.

- ``HNA.signals.env``: what the environment does. ``describe(path)`` turns a
  sound or video file into named Signals (envelope bands for sound, light,
  motion and texture for video), and ``from_score`` gives the ground-truth
  Signals of a generated stimulus.
- ``HNA.signals.physio``: what the body does. Cleaning and derived signals for
  EEG, ECG and respiration, and ``from_table`` for recordings kept as tables.

``HNA.signals.rhythm`` reads the rhythms of those Signals: ``rhythms`` for
one, ``rhythm_table`` for every measure of a file, ``region_agreement`` for
the whole frame of a video against its parts.

A new modality is one function that returns ``{name: Signal}``, registered
with ``register_describer`` for environmental files.
"""
from . import env, physio
from .env import (describe, register_describer, from_score, profile, fingerprint,
                  fingerprint_regions, register_fingerprint, describe_folder)
from .rhythm import VIDEO_FAMILIES, family_of, rhythms, rhythm_table, region_agreement

__all__ = ["env", "physio", "describe", "register_describer", "from_score", "profile",
           "fingerprint", "fingerprint_regions", "register_fingerprint", "describe_folder",
           "VIDEO_FAMILIES", "family_of", "rhythms", "rhythm_table", "region_agreement"]
