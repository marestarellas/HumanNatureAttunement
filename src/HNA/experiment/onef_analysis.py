"""Analysis of the spectral-exponent tracking task (``HNA.experiment.onef``).

``trial_table``   one row per trial and channel: the EEG spectral exponent of
                  the span from 0.6 s after onset to the target, alpha and
                  low-frequency power, and everything the trial presented
``tracking``      slope of the EEG exponent on the exponents of light and
                  sound, per channel and region
``attention``     EEG exponent under attention to light against attention to
                  sound, per region, with blocks as the unit
``compare_predictors``  which EEG measure tells the stimulus exponent best
``behaviour``     accuracy, response time and target depth
``group_tracking``  the same slopes over several participants, as a mixed model

The steps follow Waschke et al. (2021): spectra by the Welch method at 0.5 Hz
resolution on the mirror-padded span, exponent fitted over 3 to 45 Hz, trials
with a fit below R2 = 0.2 left out, continuous variables z-scored, and the
slope of one modality estimated with the other modality, attention and trial
number in the model.

Regions on the Core-8: Fz and Cz for sound, PO7, Oz and PO8 for light.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ..core.rhythm import Spectrum, aperiodic, floor
from .trials import Session

__all__ = ["ROI", "mirror_pad", "eeg_spectrum", "fit_spectrum", "trial_table", "roi_table", "tracking",
           "attention", "compare_predictors", "behaviour", "group_tracking"]

ROI: Dict[str, Sequence[str]] = {"central": ("Fz", "Cz"), "occipital": ("PO7", "Oz", "PO8")}


def mirror_pad(x: np.ndarray) -> np.ndarray:
    """The span with its mirror image before and after it, three times as long."""
    return np.concatenate([x[::-1], x, x[::-1]])


def eeg_spectrum(x: np.ndarray, fs: float, resolution_hz: float = 0.5) -> Spectrum:
    """Welch spectrum of a mirror-padded span at ``resolution_hz``."""
    from scipy.signal import welch
    x = np.asarray(x, float)
    bad = ~np.isfinite(x)
    if bad.any():
        x = _fill(x, bad)
    y = mirror_pad(x - x.mean())
    nfft = int(round(fs / resolution_hz))
    nper = min(y.size, nfft)
    f, P = welch(y, fs, window="hann", nperseg=nper, noverlap=nper // 2, nfft=max(nfft, nper), detrend="constant")
    n_seg = max(1, (y.size - nper // 2) // max(nper - nper // 2, 1))
    return Spectrum(f=f, P=P, dof=2.0 * n_seg / 3.0 + 1.0, resolution_hz=fs / nper)


def _fill(x, bad):
    out = x.copy()
    good = np.flatnonzero(~bad)
    out[bad] = np.interp(np.flatnonzero(bad), good, x[good]) if good.size else 0.0
    return out


def _have_fooof() -> bool:
    try:
        import fooof  # noqa: F401
        return True
    except Exception:
        return False


def fit_spectrum(spec: Spectrum, band=(3.0, 45.0), method: str = "auto") -> dict:
    """Exponent of the 1/f part, alpha power above it and low-frequency power.

    ``method`` is ``fooof`` (spectral parameterisation, as in the paper),
    ``robust`` (a line through log-spaced bins that leaves peaks out) or
    ``auto``, which takes ``fooof`` where the package is installed.
    """
    if method == "auto":
        method = "fooof" if _have_fooof() else "robust"
    f, P = np.asarray(spec.f), np.asarray(spec.P)
    out = dict(method=method)
    alpha_band = (f >= 8.0) & (f <= 12.0)
    if method == "fooof":
        from fooof import FOOOF
        fm = FOOOF(peak_width_limits=(1.0, 8.0), max_n_peaks=8, min_peak_height=0.05, peak_threshold=2.0,
                   aperiodic_mode="fixed", verbose=False)
        try:
            fm.fit(f, P, list(band))
            off, exp = fm.aperiodic_params_
            out.update(exponent=float(exp), offset=float(off), r2=float(fm.r_squared_))
            pk = [p for p in fm.peak_params_ if 8.0 <= p[0] <= 12.0]
            out["alpha"] = float(max(p[1] for p in pk)) if pk else float(
                np.mean(np.log10(P[alpha_band]) - (off - exp * np.log10(f[alpha_band]))))
            out["alpha_peak"] = bool(pk)
        except Exception:
            out.update(exponent=np.nan, offset=np.nan, r2=np.nan, alpha=np.nan, alpha_peak=False)
    else:
        fit = aperiodic(spec, band, method)
        out.update(exponent=fit["beta"], offset=fit["offset"], r2=fit["r2"], alpha_peak=False)
        out["alpha"] = float(np.mean(np.log10(P[alpha_band]) - np.log10(floor(fit, f[alpha_band])))) \
            if np.isfinite(fit["beta"]) else np.nan
    low = (f >= 1.0) & (f <= 5.0)
    out["low"] = float(np.log10(P[low].mean()))
    return out


def trial_table(sess: Session, start_s: float = 0.6, band=(3.0, 45.0), method: str = "auto",
                min_window_s: float = 0.5, practice: bool = False):
    """One row per trial and channel (a pandas DataFrame).

    ``eeg_exp`` is the spectral exponent of the span from ``start_s`` after
    stimulus onset to the target. ``rest_exp`` is the exponent of the mean
    spectrum of the 0.5 s before each cue, one value per channel. The other
    columns come from the trial as the runner sent it.
    """
    import pandas as pd
    eeg, fs = sess.eeg, sess.eeg.fs
    data = eeg.data if eeg.data.ndim == 2 else eeg.data[:, None]      # samples by channels
    t = eeg.t0 + np.arange(data.shape[0]) / fs
    chans = list(eeg.channels)
    rest_t = {ev["trial"]: ev["t"] for ev in eeg.events if ev.get("ev") == "rest"}
    rest_P = {c: [] for c in chans}
    rest_f = None
    rows = []
    for order, tr in enumerate(tr_ for tr_ in sess.trials if tr_.part == "onef"):
        c = tr.cond
        if c.get("practice") and not practice:
            continue
        onset = float(c["target"]["onset_s"]) / tr.rate              # shown time of the target
        a, b = tr.t_start + start_s, tr.t_start + onset
        if b - a < min_window_s:
            continue
        sel = (t >= a) & (t < b)
        r0 = rest_t.get(tr.index)
        rsel = (t >= r0) & (t < r0 + 0.5) if r0 is not None else None
        resp = tr.response or {}
        base = dict(trial=tr.index, order=order, block=c.get("block"), kind=c.get("kind"), attend=c.get("attend"),
                    cond_v=c.get("cond_v"), scene=c.get("scene"), carrier_a=c.get("carrier_a"),
                    beta_v=c.get("beta_v"), beta_a=c.get("beta_a"), exp_v=c.get("exp_v"), exp_a=c.get("exp_a"),
                    depth=c.get("depth"), window_s=b - a, hit=resp.get("hit"), correct=resp.get("correct"),
                    false_alarm=resp.get("false_alarm"), rt_s=resp.get("rt_s"))
        for ci, ch in enumerate(chans):
            x = data[sel, ci]
            if x.size < min_window_s * fs or np.isfinite(x).mean() < 0.8:
                continue
            fit = fit_spectrum(eeg_spectrum(x, fs), band, method)
            rows.append(dict(base, channel=ch, eeg_exp=fit["exponent"], r2=fit["r2"], alpha=fit["alpha"],
                             low=fit["low"]))
            if rsel is not None and rsel.sum() >= 0.4 * fs and np.isfinite(data[rsel, ci]).all():
                sp = eeg_spectrum(data[rsel, ci], fs)
                rest_P[ch].append(sp.P)
                rest_f = sp.f
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    rest = {}
    for ch in chans:
        if rest_P[ch]:
            sp = Spectrum(f=rest_f, P=np.mean(rest_P[ch], axis=0), dof=2.0 * len(rest_P[ch]), resolution_hz=2.0)
            rest[ch] = fit_spectrum(sp, band, method)["exponent"]
    df["rest_exp"] = df["channel"].map(rest)
    df["keep"] = df["r2"] >= 0.2
    return df


def roi_table(df, roi: Optional[Dict[str, Sequence[str]]] = None):
    """Mean over the channels of each region, one row per trial and region."""
    import pandas as pd
    roi = roi or ROI
    keys = [c for c in df.columns if c not in ("channel", "eeg_exp", "r2", "alpha", "low", "rest_exp", "keep")]
    out = []
    for name, chans in roi.items():
        sub = df[df["channel"].isin(chans) & df["keep"]]
        if sub.empty:
            continue
        g = sub.groupby("trial", sort=True)
        m = g[["eeg_exp", "r2", "alpha", "low", "rest_exp"]].mean()
        first = g[keys].first()
        out.append(pd.concat([first.drop(columns="trial", errors="ignore"), m], axis=1).reset_index()
                   .assign(channel=name, keep=True))
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0]


def _z(x):
    x = np.asarray(x, float)
    s = np.nanstd(x)
    return (x - np.nanmean(x)) / s if s > 0 else x * 0.0


def _design(sub, extra=()):
    """Predictors of the tracking model, z-scored, with attention coded -0.5 and 0.5."""
    cols = {"const": np.ones(len(sub)), "exp_a": _z(sub["exp_a"]), "exp_v": _z(sub["exp_v"]),
            "order": _z(sub["order"])}
    att = (sub["attend"] == "visual").to_numpy(float) - 0.5
    if np.ptp(att) > 0:
        cols["attend_visual"] = att
    for e in extra:
        cols[e] = _z(sub[e])
    return cols


def _ols(y, cols):
    import statsmodels.api as sm
    X = np.column_stack(list(cols.values()))
    res = sm.OLS(y, X, missing="drop").fit()
    names = list(cols)
    return {n: dict(beta=float(res.params[i]), t=float(res.tvalues[i]), p=float(res.pvalues[i]))
            for i, n in enumerate(names)}, res


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(p.size)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (p.size - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def tracking(df, by: Optional[str] = None, interaction: bool = False, n_perm: int = 0, seed: int = 0):
    """Slope of the EEG exponent on the stimulus exponents, per channel and region.

    The model of each channel is ``eeg_exp ~ exp_a + exp_v + attention +
    trial order``, all z-scored, so a slope is a standardised effect. ``by``
    names a column (``cond_v``, ``kind``, ``attend``) and gives one fit per
    value. With ``interaction`` the model adds the products of each stimulus
    exponent with attention. ``n_perm`` adds a permutation p-value, from
    shuffling each stimulus exponent over trials. ``p_holm`` corrects over the
    channels of a fit.
    """
    import pandas as pd
    full = pd.concat([df[df["keep"]], roi_table(df)], ignore_index=True)
    rng = np.random.default_rng(seed)
    rows = []
    groups = [(None, full)] if by is None else list(full.groupby(by))
    for val, g in groups:
        block = []
        for ch, sub in g.groupby("channel", sort=False):
            sub = sub.dropna(subset=["eeg_exp", "exp_a", "exp_v"])
            if len(sub) < 12:
                continue
            cols = _design(sub)
            if interaction and "attend_visual" in cols:
                cols["exp_a_x_attend_auditory"] = cols["exp_a"] * -cols["attend_visual"] * 2
                cols["exp_v_x_attend_visual"] = cols["exp_v"] * cols["attend_visual"] * 2
            y = _z(sub["eeg_exp"])
            est, _ = _ols(y, cols)
            for term in [k for k in est if k.startswith("exp_")]:
                row = dict(channel=ch, term=term, n=len(sub), **est[term])
                if by is not None:
                    row[by] = val
                if n_perm and term in ("exp_a", "exp_v"):
                    null = np.empty(n_perm)
                    for i in range(n_perm):
                        c2 = dict(cols)
                        c2[term] = rng.permutation(cols[term])
                        null[i] = _ols(y, c2)[0][term]["t"]
                    row["p_perm"] = float((np.sum(np.abs(null) >= abs(est[term]["t"])) + 1) / (n_perm + 1))
                block.append(row)
        for term in {r["term"] for r in block}:
            sel = [r for r in block if r["term"] == term and r["channel"] not in ROI]
            for r, p in zip(sel, _holm([r["p"] for r in sel])):
                r["p_holm"] = float(p)
        rows += block
    return pd.DataFrame(rows)


def attention(df):
    """EEG exponent by attended modality and region, with blocks as the unit.

    The exponent of every trial is first cleared of the stimulus exponents,
    alpha power and trial order by regression, as in the paper. The table
    gives the mean per region and attended modality, the difference (attend
    light minus attend sound) with a t-test over block means, and the
    interaction as the difference between the regions.
    """
    import pandas as pd
    from scipy import stats
    r = roi_table(df)
    rows, per_block = [], {}
    for name, sub in r.groupby("channel"):
        sub = sub.dropna(subset=["eeg_exp", "exp_a", "exp_v", "alpha"]).copy()
        cols = _design(sub, extra=("alpha",))
        cols.pop("attend_visual", None)
        _, res = _ols(sub["eeg_exp"].to_numpy(float), cols)
        sub["resid"] = res.resid
        bm = sub.groupby(["block", "attend"])["resid"].mean().reset_index()
        per_block[name] = bm
        v, a = bm[bm["attend"] == "visual"]["resid"], bm[bm["attend"] == "auditory"]["resid"]
        t, p = stats.ttest_ind(v, a, equal_var=False) if min(len(v), len(a)) > 1 else (np.nan, np.nan)
        rows.append(dict(region=name, attend_visual=float(v.mean()), attend_auditory=float(a.mean()),
                         difference=float(v.mean() - a.mean()), t=float(t), p=float(p),
                         n_blocks=int(len(v) + len(a))))
    if {"central", "occipital"} <= set(per_block):
        m = per_block["occipital"].merge(per_block["central"], on=["block", "attend"], suffixes=("_o", "_c"))
        d = m["resid_o"] - m["resid_c"]
        v, a = d[m["attend"] == "visual"], d[m["attend"] == "auditory"]
        t, p = stats.ttest_ind(v, a, equal_var=False) if min(len(v), len(a)) > 1 else (np.nan, np.nan)
        rows.append(dict(region="occipital minus central", attend_visual=float(v.mean()),
                         attend_auditory=float(a.mean()), difference=float(v.mean() - a.mean()), t=float(t),
                         p=float(p), n_blocks=int(len(m))))
    return pd.DataFrame(rows)


def compare_predictors(df):
    """Which EEG measure tells the stimulus exponent best, per region.

    The model is turned round, as in the paper: the stimulus exponent of one
    modality on the covariates plus one EEG measure (exponent, alpha power or
    1 to 5 Hz power). A lower AIC marks the better measure.
    """
    import pandas as pd
    r = roi_table(df)
    rows = []
    for name, sub in r.groupby("channel"):
        sub = sub.dropna(subset=["eeg_exp", "alpha", "low", "exp_a", "exp_v"])
        for target, other in (("exp_a", "exp_v"), ("exp_v", "exp_a")):
            for pred in ("eeg_exp", "alpha", "low"):
                cols = _design(sub, extra=(pred,))
                cols.pop(target)
                est, res = _ols(_z(sub[target]), cols)
                rows.append(dict(region=name, stimulus=target, predictor=pred, beta=est[pred]["beta"],
                                 t=est[pred]["t"], p=est[pred]["p"], aic=float(res.aic)))
    return pd.DataFrame(rows)


def behaviour(sess: Session):
    """Accuracy, response time and target depth per attended modality and kind of block."""
    import pandas as pd
    rows = []
    for tr in sess.trials:
        c, r = tr.cond, tr.response or {}
        if tr.part != "onef" or c.get("practice") or not r:
            continue
        rows.append(dict(attend=c["attend"], kind=c["kind"], cond_v=c["cond_v"], correct=bool(r.get("correct")),
                         hit=bool(r.get("hit")), false_alarm=bool(r.get("false_alarm")), rt_s=r.get("rt_s"),
                         depth=c.get("depth")))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    g = d.groupby(["kind", "attend"])
    out = g.agg(n=("correct", "size"), correct=("correct", "mean"), hit=("hit", "mean"),
                false_alarm=("false_alarm", "mean"), rt_s=("rt_s", "median")).reset_index()
    out["depth_second_half"] = [float(x["depth"].iloc[len(x) // 2:].mean()) for _, x in g]
    return out


def group_tracking(tables: Dict[str, "object"]):
    """Tracking over participants: ``{participant: trial_table}``.

    Per channel and region a mixed model ``eeg_exp ~ exp_a + exp_v +
    attention + trial order + rest exponent`` with a random intercept per
    participant (continuous variables z-scored over participants), and a
    t-test over the participants' own slopes.
    """
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy import stats
    parts = []
    for pid, df in tables.items():
        full = pd.concat([df[df["keep"]], roi_table(df)], ignore_index=True)
        parts.append(full.assign(participant=pid))
    allp = pd.concat(parts, ignore_index=True)
    own = pd.concat([tracking(df).assign(participant=pid) for pid, df in tables.items()], ignore_index=True)
    rows = []
    for ch, sub in allp.groupby("channel", sort=False):
        sub = sub.dropna(subset=["eeg_exp", "exp_a", "exp_v"]).copy()
        for c in ("eeg_exp", "exp_a", "exp_v", "order", "rest_exp"):
            sub[c] = _z(sub[c])
        sub["att"] = (sub["attend"] == "visual").astype(float) - 0.5
        formula = "eeg_exp ~ exp_a + exp_v + att + order" + (" + rest_exp" if sub["rest_exp"].std() > 0 else "")
        try:
            res = smf.mixedlm(formula, sub, groups=sub["participant"]).fit(reml=False, method="lbfgs")
        except Exception:
            continue
        for term in ("exp_a", "exp_v"):
            b = own[(own["channel"] == ch) & (own["term"] == term)]["beta"].to_numpy(float)
            t1, p1 = stats.ttest_1samp(b, 0.0) if b.size > 1 else (np.nan, np.nan)
            rows.append(dict(channel=ch, term=term, beta=float(res.params[term]), z=float(res.tvalues[term]),
                             p=float(res.pvalues[term]), n_participants=int(b.size),
                             mean_own_beta=float(b.mean()) if b.size else np.nan, t_own=float(t1), p_own=float(p1),
                             d_own=float(b.mean() / b.std(ddof=1)) if b.size > 1 else np.nan))
    out = pd.DataFrame(rows)
    for term in ("exp_a", "exp_v"):
        sel = (out["term"] == term) & ~out["channel"].isin(list(ROI))
        out.loc[sel, "p_holm"] = _holm(out.loc[sel, "p"].to_numpy())
    return out
