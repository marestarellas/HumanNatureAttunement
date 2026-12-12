#!/usr/bin/env python3
"""Write a simulated recording of the spectral-exponent tracking task.

    python simulate_onef.py onef/sub-01.json data/sim_sub-01.npz --model exponent --slope 0.05

The file has the form of a recording by ``record_lsl.py``, so
``onef_report.py`` reads it. ``--model`` sets how the simulated EEG depends on
the stimulus (``HNA.experiment.onef_sim``): ``exponent`` (the EEG exponent
follows the stimulus exponent with ``--slope``), ``broad`` or ``band`` (a
linear response added to the background) or ``none``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from HNA.experiment import onef, onef_sim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="exponent", choices=("exponent", "broad", "band", "none"))
    ap.add_argument("--slope", type=float, default=0.05)
    ap.add_argument("--tracking-uv", type=float, default=4.0)
    ap.add_argument("--attention", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    proto = json.loads(a.protocol.read_text())
    bank = onef.load_bank(a.protocol.resolve().parent / proto["bank"])
    print(onef_sim.simulate_recording(proto, bank, a.out, model=a.model, slope=a.slope,
                                      tracking_uv=a.tracking_uv, attention=a.attention, seed=a.seed))


if __name__ == "__main__":
    main()
