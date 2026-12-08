"""From a protocol to a table of results.

- ``protocol``: the session file read by ``scripts/presentation/tagging_session.py``,
  as ``Protocol`` and ``Block`` objects with checks and the expected result of
  each block (tagged frequencies, intermodulation terms, stimulus exponents).
- ``trials``: a recording (``.npz`` or ``.xdf``) as an EEG ``Signal`` plus one
  ``Trial`` per presented trial, each with its time span, its condition and
  what the stimulus contained.
- ``analysis``: measures of each trial against what its stimulus contained
  (signal-to-noise ratio at each expected frequency, spectral exponent).

The clock reconstruction lives in ``HNA.acquisition.sync``.
"""
from .protocol import Block, Protocol
from .trials import Trial, Session, load_session
from .analysis import tag_table, trial_table

__all__ = ["Block", "Protocol", "Trial", "Session", "load_session", "tag_table", "trial_table"]
