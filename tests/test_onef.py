"""Tests for the spectral-exponent tracking task (HNA.experiment.onef*)."""
import numpy as np
import pytest

from HNA.experiment import onef

pytest.importorskip("scipy")


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    path = tmp_path_factory.mktemp("onef") / "bank.npz"
    onef.make_bank(path, seed=1)
    b = onef.load_bank(path)
    rng = np.random.default_rng(0)
    n = int(onef.SERIES_S * onef.FPS_V)
    for name in ["plain_fire", "plain_water"] + [f"water_motion_b{x}" for x in onef.BETAS]:   # stand-ins for clips
        b[f"clip_{name}_brightness"] = 0.4 + 0.03 * rng.standard_normal(n)
        b[f"clip_{name}_frame_change"] = 0.02 + 0.002 * rng.standard_normal(n)
    return b


def test_series_span_and_exponent():
    for beta in (0, 1, 2):
        x = onef.powerlaw_series(1800, 60.0, beta, seed=beta)
        assert x.min() == 0.0 and x.max() == 1.0
        assert onef.series_exponent(x, 60.0) == pytest.approx(beta, abs=0.35)


def test_design_is_balanced(bank):
    p = onef.design("07", 6, 6, bank=bank)
    trials = onef.all_trials(p)
    assert len(p["blocks"]) == 12 and len(trials) == 432
    att = [b["attend"] for b in p["blocks"]]
    assert all(a != b for a, b in zip(att, att[1:]))                       # attention alternates
    for b in p["blocks"]:
        bv = [t["beta_v"] for t in b["trials"]]
        ba = [t["beta_a"] for t in b["trials"]]
        assert sorted(set(bv)) == [0, 1, 2, 3] and max(np.bincount(ba)) - min(np.bincount(ba)) == 0
        assert abs(np.corrcoef(bv, ba)[0, 1]) < 0.05
        want = {"disk"} if b["kind"] == "noise" else {"scene_light", "water_motion"}
        assert {t["cond_v"] for t in b["trials"]} == want
    for t in trials:
        assert 4.0 <= t["dur_s"] <= 4.5 and 2.0 <= t["iti_s"] <= 3.25
        assert 1.58 <= t["target"]["onset_s"] <= t["dur_s"] - 0.58 and t["target"]["modality"] == t["attend"]
        assert t["exp_a"] is not None and t["exp_v"] is not None
    assert onef.design("07", 6, 6) == onef.design("07", 6, 6)                # reproducible from the participant
    assert onef.design("08", 6, 6)["blocks"][0]["trials"] != p["blocks"][0]["trials"]


def test_target_replaces_the_series(bank):
    tr = next(t for t in onef.all_trials(onef.design("01", 2, 0)) if t["attend"] == "visual")
    plain, with_t = onef.trial_visual(bank, tr), onef.trial_visual(bank, tr, depth=0.8)
    i0 = int(round(tr["target"]["onset_s"] * onef.FPS_V))
    n = int(onef.TARGET_S * onef.FPS_V)
    assert np.array_equal(plain[:i0], with_t[:i0]) and np.array_equal(plain[i0 + n:], with_t[i0 + n:])
    seg = with_t[i0:i0 + n]
    assert 0.5 <= seg.min() and seg.max() <= 1.0
    f = np.fft.rfftfreq(n, 1 / onef.FPS_V)
    peak = f[np.argmax(np.abs(np.fft.rfft(seg - seg.mean())))]
    assert abs(peak - tr["target"]["freq_hz"]) <= 2.5                         # 0.4 s resolves 2.5 Hz
    assert np.array_equal(onef.trial_visual(bank, tr, depth=0.8), with_t)
    a0, a1 = onef.trial_audio(bank, tr), onef.trial_audio(bank, tr, depth=0.8)
    assert a0.dtype == np.float32 and a0.size == int(round(tr["dur_s"] * onef.FS_A))
    assert np.array_equal(a0, a1) and np.abs(a0).max() <= 1.0                 # the sound of a light trial has no target


def test_scene_gain_delivers_the_series(bank):
    p = onef.design("02", 0, 2, bank=bank)
    for tr in onef.all_trials(p)[:20]:
        g = onef.trial_visual(bank, tr)
        assert g.min() >= 0.0 and g.max() <= 1.0
        got = onef.trial_measure(bank, tr, measure="brightness")
        want = onef.clip_reference(bank, onef.clip_name(tr)) * onef.trial_series(bank, tr)
        free = g < 1.0
        assert free.mean() > 0.9 and np.allclose(got[free], want[free])
    kinds = {t["cond_v"]: onef.trial_series(bank, t) for t in onef.all_trials(p)}
    assert np.ptp(kinds["water_motion"]) == 0.0 and np.ptp(kinds["scene_light"]) > 0.02


def test_staircase_holds_seventy_percent():
    obs = onef.SimObserver(seed=3, false_alarm=0.0)
    st = onef.Staircase()
    hits = []
    for _ in range(600):
        hit = obs.respond("visual", st.depth, 2.0) is not None
        hits.append(hit)
        st.update(hit)
    assert np.mean(hits[200:]) == pytest.approx(0.70, abs=0.05)


def test_score_trial():
    from HNA.experiment.onef_runner import score_trial
    assert score_trial([2.5], 2.0) == dict(hit=True, false_alarm=False, correct=True, rt_s=0.5)
    assert score_trial([1.0, 2.5], 2.0)["correct"] is False
    assert score_trial([], 2.0)["hit"] is False and score_trial([3.9], 2.0)["hit"] is False


@pytest.mark.parametrize("slope", [0.2, 0.0])
def test_analysis_recovers_a_known_slope(bank, tmp_path, slope):
    pytest.importorskip("statsmodels")
    from HNA.experiment import load_session, onef_analysis as A, onef_sim
    proto = onef.design("03", 4, 0, bank=bank)
    info = onef_sim.simulate_recording(proto, bank, tmp_path / "sim.npz", model="exponent", slope=slope, seed=5)
    sess = load_session(tmp_path / "sim.npz")
    assert info["n_trials"] == 144 and len(sess.trials) == 144 and sess.lost_samples == 0
    df = A.trial_table(sess, method="robust")
    assert df["trial"].nunique() == 144 and df["keep"].mean() > 0.95
    t = A.tracking(df).set_index(["channel", "term"])
    own = [t.loc[("occipital", "exp_v"), "t"], t.loc[("central", "exp_a"), "t"]]
    cross = [t.loc[("occipital", "exp_a"), "t"], t.loc[("central", "exp_v"), "t"]]
    if slope:
        assert min(own) > 4.0 and max(np.abs(cross)) < 3.0
        r = A.roi_table(df)
        occ = r[r["channel"] == "occipital"]
        assert np.polyfit(occ["exp_v"], occ["eeg_exp"], 1)[0] == pytest.approx(slope * 1.07, abs=0.07)
    else:
        assert max(np.abs(own + cross)) < 3.0
    att = A.attention(df).set_index("region")
    assert att.loc["occipital", "difference"] < 0 < att.loc["central", "difference"]
    beh = A.behaviour(sess)
    assert set(beh["attend"]) == {"visual", "auditory"} and beh["correct"].between(0.5, 0.9).all()
