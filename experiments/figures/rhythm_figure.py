"""Figure and table: oscillatory peaks vs 1/f in filmed nature, rendered scenes and recorded surf sound."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rows = json.load(open(D / "rhythms.json"))
INK, MUTED, GRID = "#191919", "#5f5f5f", "#e3e3e3"
CAT = {"fire": "#e8590c", "candle": "#f08c00", "sea": "#1971c2", "water": "#15aabf", "stream": "#15aabf",
       "foliage": "#2f9e44", "grass": "#2f9e44", "rain": "#7048e8", "snow": "#868e96", "surf audio": "#0b5d63"}
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#9a9a9a",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none"})


def real_peaks(fit_, min_db=6.0, min_bw=0.2):
    return [p for p in fit_["peaks"] if not p.get("codec") and p["db"] >= min_db and p["bw"] >= min_bw]


def letter(ax, s, x=-0.2):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def refit(ft, fps=None, codec=None):
    """Refit a stored spectrum with a knee in the aperiodic component."""
    from fooof import FOOOF
    f, p = np.asarray(ft["f"]), np.asarray(ft["p"])
    fm = FOOOF(peak_width_limits=(0.1, 3.0), max_n_peaks=6, min_peak_height=0.1, aperiodic_mode="knee", verbose=False)
    fm.fit(f, p)
    off, knee, exp_ = fm.get_params("aperiodic_params")
    peaks = []
    for c, h, bw in fm.get_params("peak_params").reshape(-1, 3):
        if not np.isfinite(c): continue
        cod = bool((codec and any(abs(c - k * codec) < 0.08 for k in range(1, 40)))
                   or (fps and any(abs(c - m * fps / n) < 0.08 for n in range(2, 13) for m in range(1, n))))
        peaks.append(dict(f=float(c), db=float(10 * h), bw=float(bw), codec=cod))
    kf = float(knee ** (1 / exp_)) if knee > 0 and exp_ > 0 else float("nan")
    return dict(ft, exponent=float(exp_), knee_hz=kf, r2=float(fm.r_squared_), peaks=peaks, ap=(10 ** fm._ap_fit).tolist())


for r in rows:
    for k in ("luminance", "motion", "envelope"):
        if k in r:
            r[k + "_fixed"] = r[k]
            r[k] = refit(r[k], r.get("fps"), r.get("codec_hz"))

table = []
for r in rows:
    series = {"envelope": r["envelope"]} if "envelope" in r else {k: r[k] for k in ("luminance", "motion")}
    for k, ft in series.items():
        pk = real_peaks(ft)
        top = max(pk, key=lambda p: p["db"]) if pk else None
        table.append(dict(name=r["name"], kind=r["kind"], category=r["category"], series=k, exponent=ft["exponent"],
                          r2=ft["r2"], knee_hz=ft.get("knee_hz"), n_peaks=len(pk), n_fixed=len(real_peaks(r[k + "_fixed"])), top_f=top["f"] if top else None, top_db=top["db"] if top else 0.0,
                          eeg_band_peaks=[round(p["f"], 2) for p in pk if p["f"] >= 4]))
json.dump(table, open(OUT / "rhythm_table.json", "w"), indent=1)

EX = [("fire_fireplace_wolf", "luminance", "Filmed fireplace, brightness"),
      ("fire_flames_natureclip", "luminance", "Filmed flames, brightness"),
      ("grass_wind", "luminance", "Filmed grass in wind, brightness"),
      ("sea_choppy_whitaker", "motion", "Filmed sea, motion"),
      ("sub-02_TASCAM_1104S12_cut", "envelope", "Recorded surf, sound envelope"),
      ("fire__woodfire_s0", "luminance", "Rendered fire, brightness")]
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1.0], hspace=0.42)
ga = gs[0].subgridspec(2, 3, hspace=0.55, wspace=0.35)
byname = {r["name"]: r for r in rows}
for i, (nm, k, lab) in enumerate(EX):
    ax = fig.add_subplot(ga[i // 3, i % 3])
    ft = byname[nm][k]
    f, p, ap = map(np.asarray, (ft["f"], ft["p"], ft["ap"]))
    col = CAT.get(byname[nm]["category"], INK)
    ax.loglog(f, p, color=col, lw=0.8)
    ax.loglog(f, ap, color=INK, lw=0.8, ls="--")
    for pk in real_peaks(ft):
        j = int(np.argmin(np.abs(f - pk["f"])))
        ax.plot(f[j], p[j] * 1.8, "v", ms=3.5, color=INK, mec="none")
    ax.set_title(lab, fontsize=7.5, loc="left", pad=3)
    kn = ft["knee_hz"]
    kt = "no knee" if not np.isfinite(kn) or kn < f[0] else f"knee {kn:.2g} Hz"
    ax.text(0.04, 0.05, f"slope {ft['exponent']:.1f}, {kt}", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_yticks([]); ax.minorticks_off()
    ax.set_xticks([0.1, 1, 10] if k != "envelope" else [0.03, 0.1, 1]); ax.set_xticklabels(["0.1", "1", "10"] if k != "envelope" else ["0.03", "0.1", "1"])
    if i % 3 == 0: ax.set_ylabel("Power (log)")
    if i // 3 == 1: ax.set_xlabel("Frequency (Hz)")
    if i == 0: letter(ax, "a", x=-0.25)
# b: every series, top peak height vs aperiodic slope
ax = fig.add_subplot(gs[1])
mk = {"luminance": "o", "motion": "s", "envelope": "D"}
for t in table:
    if t["kind"] == "rendered":
        fc = "none"
    else:
        fc = CAT.get(t["category"], INK)
    x = t["top_f"] if t["top_f"] else 0.06
    ax.scatter(x, t["top_db"], s=18 + 2.2 * t["exponent"] ** 2, marker=mk[t["series"]], facecolors=fc,
               edgecolors=CAT.get(t["category"], INK), linewidths=0.8, alpha=0.9)
ax.axvspan(7, 15, color="#f1f3f5", zorder=0)
ax.text(10.2, 21.5, "tag range", ha="center", fontsize=6.5, color=MUTED)
ax.set_xscale("log"); ax.set_xlim(0.05, 13); ax.set_ylim(-1, 23)
ax.set_xticks([0.06, 0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(["none", "0.1", "0.3", "1", "3", "10"])
ax.set_xlabel("Frequency of the strongest peak (Hz)"); ax.set_ylabel("Peak above 1/f trend (dB)")
for c in ["fire", "candle", "sea", "water", "foliage", "rain", "snow", "surf audio"]:
    ax.scatter([], [], s=20, color=CAT[c], label=c)
ax.scatter([], [], s=20, facecolors="none", edgecolors=INK, label="rendered")
for s_, m_ in mk.items():
    ax.scatter([], [], s=20, marker=m_, facecolors="none", edgecolors=MUTED, label=s_)
ax.legend(fontsize=6.5, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.05), handletextpad=0.2, labelspacing=0.3)
letter(ax, "b", x=-0.08)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"natural_rhythms.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")

# summary numbers
import collections
film = [t for t in table if t["kind"] == "filmed"]
print("fixed-fit series with a peak", sum(t["n_fixed"] > 0 for t in film), "knee medians",
      {c: round(float(np.nanmedian([t["knee_hz"] for t in table if t["category"] == c])), 2) for c in sorted({t["category"] for t in table})})
print("filmed series", len(film), "with a peak >=6 dB, >=0.2 Hz wide:", sum(t["n_peaks"] > 0 for t in film))
print("filmed series with such a peak at >=4 Hz:", sum(bool(t["eeg_band_peaks"]) for t in film),
      [(t["name"], t["series"], t["eeg_band_peaks"]) for t in film if t["eeg_band_peaks"]])
for cat in sorted({t["category"] for t in table}):
    ts = [t for t in table if t["category"] == cat and t["kind"] != "rendered"]
    if not ts: continue
    print(cat, "n", len(ts), "slope median", round(float(np.median([t["exponent"] for t in ts])), 2),
          "peaks", [(round(t["top_f"], 2), round(t["top_db"], 1)) for t in ts if t["top_f"]])
for t in table:
    if t["kind"] == "rendered":
        print("rendered", t["name"], t["series"], round(t["exponent"], 2), t["top_f"] and round(t["top_f"], 2), round(t["top_db"], 1))
