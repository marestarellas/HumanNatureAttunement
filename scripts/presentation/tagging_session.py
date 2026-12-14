#!/usr/bin/env python3
"""Launcher for ``HNA.experiment.runner`` from a source checkout.

Adds ``src`` to the path, so the PsychoPy standalone Python runs it without
installing the toolbox. Arguments and behaviour are those of the module.
"""
import sys
from pathlib import Path

if sys.platform == "win32":
    # Per-monitor DPI awareness: the window gets the panel's own pixels, so Windows
    # display scaling does not resample it and flips stay locked to the refresh.
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from HNA.experiment.runner import main  # noqa: E402

if __name__ == "__main__":
    main()
