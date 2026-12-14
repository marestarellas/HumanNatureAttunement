"""Tests for the frequency ladder (HNA.experiment.ladder*)."""
import numpy as np
import pytest

from HNA.experiment import ladder as L


def test_design_counts_and_balance():
    fast, slow = L.design("05", 60)
    trials = [(b, r) for b in fast["blocks"] for r in range(b["repeats"])]
    assert len(trials) == 2 * L.REPEATS * (len(L.FAST_LIGHT_HZ) + len(L.FAST_MOTION_HZ))
    forms = {(c["prop"], c["source"]) for b in fast["blocks"] for c in b["cond"]}
    assert forms == {("light", "disk"), ("light", "scene"), ("motion", "texture"), ("motion", "scene")}
    for b in fast["blocks"]:
        f = b["tags"]["freqs_hz"][0]
        assert all(c["freq_hz"] == f for c in b["cond"]) and b["prompt"] is False
        if b["paradigm"]["kind"] == "clip":
            assert len(set(c["scene"] for c in b["cond"])) == L.REPEATS        # three different scenes
    scenes = [c["scene"] for b in fast["blocks"] for c in b["cond"] if c["scene"]]
    counts = np.bincount([list(L.FAST_SCENES).index(s) for s in scenes])
    assert counts.max() - counts.min() <= 3
    assert 25 < L.minutes(fast) < 28 and 20 < L.minutes(slow) < 22   # 16 one-minute and 8 half-minute slow trials
    assert {(b["cond"]["prop"], b["cond"]["source"], b["cond"]["freq_hz"]) for b in slow["blocks"]} == \
        {(p, s, f) for p, s in (("light", "disk"), ("motion", "texture"), ("light", "scene"), ("motion", "scene"))
         for f in L.SLOW_HZ}
    assert not any(b["cond"]["paced"] for b in slow["blocks"])
    assert L.design("05", 60) == (fast, slow)


def test_gamma_and_paced_options():
    fast, slow = L.design("05", 120, paced=True)
    assert any(b["tags"]["freqs_hz"] == [40.0] for b in fast["blocks"])
    assert all(b["paradigm"].get("hold", 2) == 2 for b in fast["blocks"] if b["paradigm"]["kind"] == "clip")
    paced = [b for b in slow["blocks"] if b["cond"]["paced"]]
    assert {b["cond"]["freq_hz"] for b in paced} == set(L.PACED_HZ) and len(paced) == 4 * len(L.PACED_HZ)
    assert all("Breathe in" in b["text"] for b in paced)
    assert not any(b["tags"]["freqs_hz"] == [40.0] for b in L.design("05", 60)[0]["blocks"])
    with pytest.raises(ValueError):
        L.design("05", 50)


def test_disk_and_scene_share_one_light_modulation():
    from HNA.experiment.paradigm_draw import target_value
    fast, _ = L.design("05", 60)
    disk = next(b for b in fast["blocks"] if b["label"] == "light_disk_7.5Hz")["paradigm"]["target"]
    ov = next(b for b in fast["blocks"] if b["label"] == "light_scene_7.5Hz")["paradigm"]["overlay"]
    t = np.arange(120) / 60
    d = np.array([target_value(disk, x) for x in t]) / L.DISK_MAX
    g = 1 - ov["depth"] * (0.5 - 0.5 * np.sin(2 * np.pi * ov["freq_hz"] * t + ov["phase_rad"]))
    assert np.allclose(d, g)
    t30 = np.arange(4) / 60                                          # 30 Hz at 60 Hz still alternates
    v = [target_value(dict(disk, freq_hz=30.0), x) for x in t30]
    assert max(v) - min(v) == pytest.approx(L.DISK_MAX * L.LIGHT_DEPTH)


def test_drift_speed_follows_the_law():
    t = np.arange(0, 2, 1e-4)
    x = L.drift_position(t, 0.1, 5.0, 0.8, np.pi / 2)
    v = np.gradient(x, t)
    assert np.allclose(v[5:-5], 0.1 * (1 + 0.8 * np.sin(2 * np.pi * 5 * t[5:-5] + np.pi / 2)), atol=1e-6)
    assert x[0] == pytest.approx(0.0)


def test_runner_knows_the_new_kinds():
    from HNA.experiment.protocol import Protocol, TAGS_OF
    fast, slow = L.design("05", 60)
    for b in fast["blocks"] + slow["blocks"]:
        P = b["paradigm"]
        if P["kind"] in TAGS_OF:
            want = TAGS_OF[P["kind"]](P)
            assert want in ([], b["tags"]["freqs_hz"])


def test_analysis_recovers_simulated_amplitudes(tmp_path):
    pytest.importorskip("pandas")
    from HNA.experiment import ladder_analysis as A, ladder_sim as S, load_session
    fast, slow = L.design("06", 60)
    fast = dict(fast, blocks=[b for b in fast["blocks"] if b["tags"]["freqs_hz"][0] in (6.0, 15.0)])
    S.simulate_recording(fast, tmp_path / "f.npz", seed=3, max_s=6.0,
                         amplitude=lambda c: 2.0 if c["source"] in ("disk", "texture") else 1.0)
    df = A.fast_table(load_session(tmp_path / "f.npz"))
    tag = df[df["line"] == "tag"]
    assert len(tag) == 4 * 2 * L.REPEATS and (tag["snr_db"] > 6).mean() > 0.9
    sm = A.fast_summary(df)
    assert sm["scene_minus_control"].mean() == pytest.approx(-6.0, abs=2.0)    # half the amplitude
    slow = dict(slow, blocks=[b for b in slow["blocks"] if b["cond"]["freq_hz"] == 0.5])
    S.simulate_recording(slow, tmp_path / "s.npz", seed=4, max_s=30.0, amplitude=lambda c: 0.0,
                         alpha_mod=lambda c: 0.4 if c["prop"] == "light" else 0.0)
    st = A.slow_table(load_session(tmp_path / "s.npz"))
    occ = st[st["region"] == "occipital"].set_index(["prop", "source"])
    assert occ.loc[("light", "disk"), "alpha_mod"] > 0.25 and occ.loc[("motion", "texture"), "alpha_mod"] < 0.15
    assert min(occ.loc[("light", "disk"), "alpha_lag_deg"], 360 - occ.loc[("light", "disk"), "alpha_lag_deg"]) < 30
