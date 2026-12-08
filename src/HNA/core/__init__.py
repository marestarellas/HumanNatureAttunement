"""Shared contracts of the toolbox.

- ``Signal``: samples, sampling rate, start time, channel names, modality and
  events in one object. Every describer returns Signals, and every registered
  feature and coupling method accepts them.
- ``windowing``: one sliding-window loop for any function of one or two signals.
- ``spectral``: the Welch spectrum, the 1/f exponent, and the two peak
  measures (searched peak for stimulus read-back, exact bin for tagging).
"""
from .signal import Signal, align, as_pair
from .windowing import window_starts, sliding
from .spectral import psd, band_power, spectral_exponent, peak_snr, tag_snr

__all__ = ["Signal", "align", "as_pair", "window_starts", "sliding",
           "psd", "band_power", "spectral_exponent", "peak_snr", "tag_snr"]
