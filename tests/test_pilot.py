"""Fast checks of the pilot package and config (no recordings needed)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import HNA
import hna_pilot
from hna_pilot.conditions import CONDITION_COLORS, CONDITION_ORDER, extract_condition_data
from hna_pilot.triggers import annotate_conditions, find_last_high_indices

ROOT = Path(__file__).resolve().parents[1]
PINNED_TOOLBOX = "v0.5.0"


def test_toolbox_is_the_pinned_release():
    assert HNA.__version__ == PINNED_TOOLBOX.lstrip("v")
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f"HumanNatureAttunement.git@{PINNED_TOOLBOX}" in text


def test_versions_are_set():
    assert hna_pilot.__version__[0].isdigit()


def test_palette_covers_every_condition():
    assert set(CONDITION_ORDER) == set(CONDITION_COLORS)


def test_trigger_runs_and_annotation():
    fs = 256
    n = fs * 400
    trig = np.zeros(n)
    # 2 AUDIO_SYNC presses then 10 protocol triggers, 30 s apart, 0.5 s high
    starts = [fs * 5, fs * 7] + [fs * (20 + 30 * k) for k in range(10)]
    for s in starts:
        trig[s:s + fs // 2] = 3000
    df = pd.DataFrame({"condition_triggers": trig, "x": np.arange(n)})
    idx = find_last_high_indices(df, threshold=2000)
    assert len(idx) == 12
    out = annotate_conditions(df, idx, ["VIZ", "AUD", "MULTI"], sampling_rate=fs)
    labels = [v for v in out["condition_names"] if v != 0]
    assert labels[:2] == ["AUDIO_SYNC", "AUDIO_SYNC"]
    assert labels[2:] == ["RS1_start", "RS1_stop", "VIZ_start", "VIZ_stop", "AUD_start",
                          "AUD_stop", "MULTI_start", "MULTI_stop", "RS2_start", "RS2_stop"]
    seg = extract_condition_data(out, "AUD")
    assert len(seg) == 30 * fs + 1


def test_config_ready_subjects_are_complete():
    cfg = json.loads((ROOT / "config" / "subjects.json").read_text(encoding="utf-8"))["subjects"]
    ready = {k: v for k, v in cfg.items() if v.get("status") == "ready"}
    assert ready, "no subject marked ready"
    for sid, meta in ready.items():
        assert sorted(meta["condition_order"]) == ["AUD", "MULTI", "VIZ"], sid
        assert "audio_sync" in meta, sid


def test_reproduction_runner_lists_its_steps():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "reproduce_pilot.py"),
                          "--out", str(ROOT / "_unused"), "--list"],
                         capture_output=True, text=True, check=True).stdout
    assert out.count("\n") >= 40
    assert not (ROOT / "_unused").exists()
