"""From a protocol to a table of results.

- ``protocol``: the session file read by ``HNA.experiment.runner``,
  as ``Protocol`` and ``Block`` objects with checks and the expected result of
  each block (tagged frequencies, intermodulation terms, stimulus exponents).
- ``trials``: a recording (``.npz`` or ``.xdf``) as an EEG ``Signal`` plus one
  ``Trial`` per presented trial, each with its time span, its condition and
  what the stimulus contained.
- ``analysis``: measures of each trial against what its stimulus contained
  (signal-to-noise ratio at each expected frequency, spectral exponent).


The spectral-exponent tracking task (Waschke et al. 2021, with rendered
scenes) has modules of its own, described in ``docs/onef_experiment.md``.

- ``onef``: design, series, sound carriers, and what each trial presents.
- ``onef_stimuli``: the rendered clips and their whole-frame measures.
- ``onef_runner``: the session in PsychoPy, with the adaptive target.
- ``onef_analysis``: single-trial EEG exponents, tracking, attention.
- ``onef_sim``: a simulated recording with a known link to the stimulus.

The clock reconstruction lives in ``HNA.acquisition.sync``.
"""
from .protocol import Block, Protocol
from .trials import Trial, Session, load_session
from .analysis import tag_table, trial_table

__all__ = ["Block", "Protocol", "Trial", "Session", "load_session", "tag_table", "trial_table"]
