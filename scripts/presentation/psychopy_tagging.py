#!/usr/bin/env python3
"""Launcher for ``HNA.experiment.paradigm_draw`` from a source checkout.

Adds ``src`` to the path, so the PsychoPy standalone Python runs it without
installing the toolbox. Arguments and behaviour are those of the module.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from HNA.experiment.paradigm_draw import main  # noqa: E402

if __name__ == "__main__":
    main()
