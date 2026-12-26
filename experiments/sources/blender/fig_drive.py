"""Spectra of the drive and of what the rendered tree shows (frame change, brightness)."""
import sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = [sys.argv[0], "meas"]
exec(open("measure_drive.py").read().split("expo = lambda")[0])     # frames(), drive(), psd()

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C1, C2, C3 = "#2a6fdb", "#e07b39", "#3a9a5b"


def norm_psd(x, band=(0.1, 5)):
    f, p = psd(x)
    m = (f >= band[0]) & (f <= band[1])
    return f[m], p[m] / np.exp(np.mean(np.log(p[m])))


fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
# wind 1/f
U, _ = drive("wind_pl1")
f, p = norm_psd(U); ax[0].loglog(f, p, color=MUTED, lw=2, label="wind drive (target)")
for nm, c, lab in (("wind_pl1", C2, "frame change, first model"), ("wind_pl1_v2", C1, "frame change, damped model")):
    if (M / nm).exists():
        f, p = norm_psd(frames(nm)[1]); ax[0].loglog(f, p, color=c, lw=2, label=lab)
ax[0].set_title("Wind drive 1/f, exponent 1", loc="left", fontsize=10, color=INK)
# sines
for nm, c, lab in (("undriven", MUTED, "no drive"), ("wind_sine", C2, "first model"), ("wind_sine_v2", C1, "damped model")):
    if (M / nm).exists():
        f, p = psd(frames(nm)[1]); m = (f >= 0.1) & (f <= 3)
        ax[1].semilogy(f[m], p[m], color=c, lw=2, label=lab)
for f0 in (0.25, 1.0):
    ax[1].axvline(f0, color=GRID, lw=6, zorder=0)
ax[1].set_title("Wind drive at 0.25 Hz and 1 Hz", loc="left", fontsize=10, color=INK)
# light
_, Lt = drive("light_pl1")
f, p = norm_psd(Lt); ax[2].loglog(f, p, color=MUTED, lw=2, label="light drive (target)")
f, p = norm_psd(frames("light_pl1")[0]); ax[2].loglog(f, p, color=C3, lw=2, label="brightness")
ax[2].set_title("Light drive 1/f, exponent 1", loc="left", fontsize=10, color=INK)
for a in ax:
    a.set_xlabel("Frequency (Hz)", color=MUTED); a.grid(True, color=GRID, lw=0.8, which="both"); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(GRID)
    a.tick_params(colors=MUTED, labelsize=8)
    a.legend(frameon=False, fontsize=8, labelcolor=INK)
from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
ax[2].yaxis.set_major_locator(LogLocator(base=10, numticks=6))
ax[2].yaxis.set_minor_formatter(NullFormatter())
ax[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[0].set_ylabel("Power (relative)", color=MUTED)
fig.tight_layout(); fig.savefig("drive_spectra.png", dpi=130)
print("saved")
