"""Device-clock fit and stimulus alignment on a simulated packet stream."""
import numpy as np
import pytest

from HNA.acquisition import sync

FS = 250.0


def simulate(seed=0, dur=60.0, ppm=80.0, radio_min=0.009, drop=(), start_mid_chunk=0, wrap=False,
             f=10.0, latency=0.120, display=0.014, refresh=59.94):
    """EEG and counter streams as gteclsl publishes them, plus a flip log and a tagged response."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / FS / (1 + ppm * 1e-6)
    T0 = 1000.0
    n_pk = int(dur / dt) // 4
    acq_end = T0 + (4 * np.arange(n_pk) + 3) * dt                      # last sample of each packet
    # bursty delivery: packets leave on connection events about 30 ms apart
    events = T0 + np.cumsum(rng.uniform(0.021, 0.039, int(dur / 0.02)))
    arrive = events[np.searchsorted(events, acq_end + radio_min)]
    arrive = arrive + np.arange(n_pk) * 1e-9                           # keep push order
    for k in range(1, n_pk):                                           # packets of one burst, 0.1 ms apart
        if arrive[k] <= arrive[k - 1] + 1e-4:
            arrive[k] = arrive[k - 1] + 1e-4
    t_true = T0 + np.arange(4 * n_pk) * dt
    flips = T0 + 5.0 + np.arange(int(40 * refresh)) / refresh
    flips_logged = flips + rng.normal(0, 0.0003, flips.size)
    frames = np.arange(flips.size)
    x = rng.normal(0, 5.0, (4 * n_pk, 8))
    on = (t_true >= flips[0] + display + latency) & (t_true <= flips[-1] + display + latency)
    x[on, 6] += 3.0 * np.sin(2 * np.pi * f * (t_true[on] - flips[0] - display - latency))
    c0 = (1 << 24) - 500 if wrap else 4242
    counter = (c0 + np.arange(n_pk)) % (1 << 24)
    keep = np.ones(n_pk, bool)
    keep[list(drop)] = False
    eeg_t = (arrive[keep, None] - (3 - np.arange(4)) / FS).ravel()     # LSL back-dates the chunk
    eeg_x = x.reshape(n_pk, 4, 8)[keep].reshape(-1, 8)
    aux_t = arrive[keep] + 3e-5
    eeg = dict(t=eeg_t[start_mid_chunk:], data=eeg_x[start_mid_chunk:], srate=FS, labels=list("ABCDEFGH"))
    aux = dict(t=aux_t[3:], data=np.c_[counter[keep], np.full(keep.sum(), 255.0)][3:])
    return dict(eeg=eeg, aux=aux, t_true=t_true, dt=dt, radio_min=radio_min, flips=flips_logged, frames=frames,
                refresh=refresh, f=f, latency=latency, display=display, keep=keep)


def test_device_clock_recovers_rate_and_times():
    s = simulate()
    out = sync.rebuild_eeg(s["eeg"], s["aux"])
    assert out["lost_samples"] == 0
    assert abs(out["clock"]["ppm"] - 80.0) < 15.0
    # rebuilt times equal the true acquisition times plus the fastest radio delay, within 1.5 ms
    n = out["t"].size
    err = out["t"] - s["t_true"][-n:]
    assert abs(np.median(err) - s["radio_min"]) < 1.5e-3
    assert err.std() < 2e-4


def test_lost_packets_leave_gaps_at_the_right_place():
    drop = [800, 801, 802, 3000]
    s = simulate(drop=drop)
    out = sync.rebuild_eeg(s["eeg"], s["aux"])
    assert out["lost_samples"] == 16
    assert np.isnan(out["data"][:, 0]).sum() == 16
    n = out["t"].size
    assert abs(np.median(out["t"] - s["t_true"][-n:]) - s["radio_min"]) < 1.5e-3
    # without the counter the same recording slips by the lost samples
    blind = sync.rebuild_eeg(s["eeg"], None)
    assert blind["lost_samples"] == 0


@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_recording_that_starts_inside_a_packet(start):
    s = simulate(start_mid_chunk=start, dur=30.0)
    out = sync.rebuild_eeg(s["eeg"], s["aux"])
    n = out["t"].size
    assert abs(np.median(out["t"] - s["t_true"][-n:]) - s["radio_min"]) < 1.5e-3


def test_counter_wrap():
    s = simulate(wrap=True, dur=30.0)
    out = sync.rebuild_eeg(s["eeg"], s["aux"])
    assert out["lost_samples"] == 0
    assert out["data"].shape[0] > 7000


def test_phase_lag_gives_the_delay():
    s = simulate()
    out = sync.rebuild_eeg(s["eeg"], s["aux"])
    w = (out["t"] >= s["flips"][0] + 1.0) & (out["t"] <= s["flips"][-1])
    ts = sync.stimulus_time(s["flips"], s["frames"], s["refresh"], out["t"][w])
    r = sync.tag_response(out["data"][w, 6], ts, s["f"])
    expected = (s["latency"] + s["display"] + s["radio_min"]) % (1 / s["f"])
    assert abs(r["lag_s"] - expected) < 1.5e-3
    assert abs(r["amplitude"] - 3.0) < 0.3
    assert sync.tag_snr(out["data"][w, 6], out["srate"], s["f"])["snr_db"] > 15


def test_stimulus_time_follows_a_dropped_frame():
    R = 60.0
    flips = np.arange(600) / R
    flips[300:] += 1 / R                         # one dropped frame: every later frame is one period late
    t = np.array([4.0, 6.0])
    ts = sync.stimulus_time(flips, np.arange(600), R, t)
    assert abs(ts[0] - 4.0) < 1e-6
    assert abs(ts[1] - (6.0 - 1 / R)) < 1e-6
    assert sync.frame_report(flips, R)["dropped"] == 1


def test_photodiode_lag():
    rng = np.random.default_rng(1)
    R, fs = 60.0, 250.0
    flips = 10.0 + np.arange(480) / R
    patch = np.repeat(rng.integers(0, 2, 160), 3).astype(float)
    t = np.arange(0, 25.0, 1 / fs)
    true = 0.0235
    i = np.searchsorted(flips, t - true, side="right") - 1
    pd = np.where((i >= 0) & (t - true < flips[-1] + 1 / R), patch[np.clip(i, 0, 479)], 0.0) * 20000
    pd = pd + rng.normal(0, 30, t.size)
    out = sync.photodiode_lag(pd, t, np.r_[flips, flips[-1] + 1 / R], np.r_[patch, 0.0])
    assert abs(out["lag_s"] - true) < 2.5e-3
