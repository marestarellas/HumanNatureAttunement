"""One sliding-window loop for any function of one or several signals."""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

__all__ = ["window_starts", "sliding"]


def window_starts(n: int, fs: float, win_sec: float, step_sec: float) -> Tuple[np.ndarray, int]:
    """Start indices and length in samples of the windows that fit in ``n`` samples."""
    w = int(round(win_sec * fs))
    h = max(1, int(round(step_sec * fs)))
    if w < 2:
        raise ValueError("the window holds fewer than 2 samples")
    if w > n:
        raise ValueError(f"the window ({win_sec:g} s) is longer than the signal ({n / fs:g} s)")
    return np.arange(0, n - w + 1, h), w


def sliding(fn: Callable, *arrays: np.ndarray, fs: float, win_sec: float, step_sec: float,
            skip_nan: bool = False) -> Tuple[np.ndarray, List]:
    """Apply ``fn(*segments)`` to each window.

    Returns the window centres in seconds from the first sample and the list
    of results. With ``skip_nan``, a window that holds a NaN gives ``None``.
    """
    n = min(len(a) for a in arrays)
    starts, w = window_starts(n, fs, win_sec, step_sec)
    out = []
    for s in starts:
        segs = [np.asarray(a[s:s + w]) for a in arrays]
        if skip_nan and any(np.isnan(g).any() for g in segs):
            out.append(None)
        else:
            out.append(fn(*segs))
    return (starts + w / 2) / fs, out
