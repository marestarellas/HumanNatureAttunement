"""Physiological signals.

The cleaning functions are those of ``HNA.modalities`` under one roof.
``from_table`` turns the columns of a recording table into a Signal, one
channel or several.
"""
from __future__ import annotations

from typing import Sequence, Union

from ..core.signal import Signal
from ..modalities.eeg import filter_eeg  # noqa: F401
from ..modalities.ecg import (  # noqa: F401
    preprocess_ecg_segment, compute_rolling_hrv_features, instantaneous_hr_signal,
    interpolate_hrv_to_regular_grid,
)
from ..modalities.respiration import bandpass_respiration, clean_respiration  # noqa: F401

__all__ = ["from_table", "filter_eeg", "preprocess_ecg_segment", "compute_rolling_hrv_features",
           "instantaneous_hr_signal", "interpolate_hrv_to_regular_grid",
           "bandpass_respiration", "clean_respiration"]


def from_table(df, columns: Union[str, Sequence[str]], fs: float, modality: str,
               t0: float = 0.0, units: str = "") -> Signal:
    """Columns of a table as a Signal (a list of columns gives one channel each)."""
    return Signal.from_dataframe(df, columns, fs, modality=modality, t0=t0, units=units)
