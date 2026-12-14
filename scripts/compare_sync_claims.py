#!/usr/bin/env python3
"""Compare the BIAL-report claims between a hand-sync and a refined-sync run.

Both runs are produced by scripts/run_sync_refined_pipeline.py:
  python scripts/run_sync_refined_pipeline.py --sync hand      # -> results/sync_hand
  python scripts/run_sync_refined_pipeline.py --sync refined   # -> results/sync_refined
  python scripts/compare_sync_claims.py

Writes to --out (default results/audio_sync_refinement/):
  claims_comparison.csv     every quantitative report claim, hand vs refined, with a verdict
  eeg_stats_comparison.csv  EEG-audio LMM table (band x metric), both runs
  per_subject_resp.csv      per-subject whole-condition respiration-audio coupling, both runs
  multi_envelope_rank.csv   envelope ranking per metric/condition, both runs

Verdict per row (p-value classes: sig <0.05, trend <0.10, ns): "holds" = same class and
same effect direction; "stronger"/"weaker" = class changed; "direction flips" = sign of
the effect changed. sub-03 has no refined sync, so its per-subject values must be
identical in both runs (printed as a sanity check).
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from HNA.stats import rayleigh_test  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--hand", type=Path, default=ROOT / "results" / "sync_hand")
ap.add_argument("--refined", type=Path, default=ROOT / "results" / "sync_refined")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "audio_sync_refinement")
args = ap.parse_args()
DIRS = {"baseline": args.hand, "refined": args.refined}   # 'baseline' = hand sync (column names kept)
RUNS = ("baseline", "refined")
OUT = args.out; OUT.mkdir(parents=True, exist_ok=True)


def R(run): return DIRS[run]


def run_logs(run):
    return [p for d in ("logs", "logs_quick") for p in (R(run) / d).glob("*.log")]


def band(p):
    if p is None or not np.isfinite(p): return "na"
    return "sig" if p < 0.05 else ("trend" if p < 0.10 else "ns")


def verdict(pb, pr, db=None, dr=None):
    if not (np.isfinite(pb) and np.isfinite(pr)): return "n/a"
    same_dir = True if db is None else (np.sign(db) == np.sign(dr))
    if band(pb) == band(pr) and same_dir: return "holds"
    if not same_dir: return "direction flips"
    order = {"ns": 0, "trend": 1, "sig": 2}
    return "stronger" if order[band(pr)] > order[band(pb)] else "weaker"


rows = []
def add(section, quantity, report, b, r, pb=np.nan, pr=np.nan, db=None, dr=None):
    rows.append(dict(section=section, quantity=quantity, report_value=report, baseline=b, refined=r,
                     verdict=verdict(pb, pr, db, dr) if np.isfinite(pb) else ""))


# 1. nature vs rest -----------------------------------------------------------
REP_NVR = {("resp", "plv"): "LMM p=0.027", ("resp", "wpli"): "LMM p=0.0067", ("resp", "xcorr_peak_r"): "LMM p=0.066 (trend)",
           ("resp", "coh_band_avg"): "unchanged", ("hrv_meannn", "xcorr_peak_r"): "LMM p=0.037",
           ("hrv_meannn", "coh_band_avg"): "LMM p=0.0034 (lower in nature)", ("hrv_meannn", "plv"): "ns", ("hrv_meannn", "wpli"): "ns"}
nvr = {r: pd.read_csv(R(r) / "nature_vs_rest" / "nature_vs_rest_stats.csv") for r in RUNS}
for _, b in nvr["baseline"].iterrows():
    r = nvr["refined"].query("modality == @b.modality and metric == @b.metric").iloc[0]
    add("Nature vs rest", f"{b.modality} {b.metric}: LMM p (beta)", REP_NVR.get((b.modality, b.metric), ""),
        f"{b.lmm_p:.4g} ({b.lmm_beta:+.4f})", f"{r.lmm_p:.4g} ({r.lmm_beta:+.4f})", b.lmm_p, r.lmm_p, b.lmm_beta, r.lmm_beta)
    add("Nature vs rest", f"{b.modality} {b.metric}: Wilcoxon p (delta)", "",
        f"{b.wilcoxon_p:.4g} ({b.delta_mean:+.4f})", f"{r.wilcoxon_p:.4g} ({r.delta_mean:+.4f})",
        b.wilcoxon_p, r.wilcoxon_p, b.delta_mean, r.delta_mean)

# 2. respiration 3-condition --------------------------------------------------
st = {r: {d["metric"]: d for d in json.load(open(R(r) / "coupling_comparison" / "statistical_results.json"))} for r in RUNS}
summ = {r: pd.read_csv(R(r) / "coupling_comparison" / "coupling_summary_all.csv") for r in RUNS}
REP3 = {"plv": "Friedman p=0.165; AUD ~2x", "wpli": "Friedman p=0.165; VIZ vs AUD trend", "coh_band_avg": "", "xcorr_peak_r": ""}
for m in ("plv", "wpli", "coh_band_avg", "xcorr_peak_r"):
    fb, fr = st["baseline"][m]["friedman_p"], st["refined"][m]["friedman_p"]
    add("Resp 3-condition", f"{m}: Friedman p", REP3[m], f"{fb:.4g}", f"{fr:.4g}", fb, fr)
    pb = {d["pair"]: d["p"] for d in st["baseline"][m]["posthoc"]}; pr = {d["pair"]: d["p"] for d in st["refined"][m]["posthoc"]}
    add("Resp 3-condition", f"{m}: VIZ vs AUD Wilcoxon p", "", f"{pb['VIZ_vs_AUD']:.4g}", f"{pr['VIZ_vs_AUD']:.4g}", pb["VIZ_vs_AUD"], pr["VIZ_vs_AUD"])
    gm = {r: summ[r].groupby("condition")[m].mean() for r in RUNS}
    add("Resp 3-condition", f"{m}: group mean VIZ/AUD/MULTI", "",
        " / ".join(f"{gm['baseline'][c]:.3f}" for c in ("VIZ", "AUD", "MULTI")),
        " / ".join(f"{gm['refined'][c]:.3f}" for c in ("VIZ", "AUD", "MULTI")))
    add("Resp 3-condition", f"{m}: highest condition", "AUD" if m in ("plv", "wpli") else "",
        gm["baseline"].idxmax(), gm["refined"].idxmax())

# 3. HR 3-condition -----------------------------------------------------------
hs = {r: pd.read_csv(R(r) / "hrv_audio_coupling_comparison" / "statistical_summary.csv") for r in RUNS}
for feat in ("hr_instantaneous", "HRV_MeanNN"):
    for m in ("coherence", "plv", "wpli", "xcorr"):
        q = "hrv_feature == @feat and metric == @m"
        if hs["baseline"].query(q).empty or hs["refined"].query(q).empty: continue
        fb = hs["baseline"].query(q).friedman_p.iloc[0]; fr = hs["refined"].query(q).friedman_p.iloc[0]
        rep = {("hr_instantaneous", "coherence"): "Friedman p=0.022 (AUD highest)",
               ("hr_instantaneous", "plv"): "p=0.819", ("hr_instantaneous", "wpli"): "p=0.819"}.get((feat, m), "")
        add("HR 3-condition", f"{feat} {m}: Friedman p", rep, f"{fb:.4g}", f"{fr:.4g}", fb, fr)

# 4. phase clustering ---------------------------------------------------------
pp = {r: pd.read_csv(R(r) / "phase_polar" / "phase_per_subject.csv") for r in RUNS}
for c in ("VIZ", "AUD", "MULTI"):
    vals = {}
    for r in RUNS:
        d = pp[r].query("condition == @c")
        Rg, pg = rayleigh_test(d.mean_phase_rad.to_numpy())
        vals[r] = (int((d.within_p < 0.05).sum()), len(d), Rg, pg)
    rep = {"AUD": "4/5 locked; R=0.73 p=0.060", "MULTI": "R=0.22 p=0.808", "VIZ": "intermediate"}[c]
    b, r_ = vals["baseline"], vals["refined"]
    add("Phase clustering", f"{c}: locked subjects; group R, p", rep,
        f"{b[0]}/{b[1]}; R={b[2]:.2f} p={b[3]:.3f}", f"{r_[0]}/{r_[1]}; R={r_[2]:.2f} p={r_[3]:.3f}", b[3], r_[3])

# 5. time-resolved (slopes parsed from the step logs) ---------------------------
pat = re.compile(r"^\s+(VIZ|AUD|MULTI): mean slope=([-+0-9.eE]+), n=(\d+), Wilcoxon p=([0-9.eEna+-]+)")
for m in ("plv", "wpli", "coh", "xcorr"):
    got = {}
    for r in RUNS:
        cands = sorted([p for p in run_logs(r) if p.name.endswith(f"_time_resolved_{m}.log")], key=lambda p: p.stat().st_mtime)
        got[r] = {}
        if cands:
            for line in cands[-1].read_text(encoding="utf-8", errors="replace").splitlines():
                mm = pat.match(line)
                if mm: got[r][mm.group(1)] = (float(mm.group(2)), float(mm.group(4)) if mm.group(4) != "nan" else np.nan)
    for c in ("AUD", "VIZ", "MULTI"):
        if c in got["baseline"] and c in got["refined"]:
            b, r_ = got["baseline"][c], got["refined"][c]
            rep = {("plv", "AUD"): "slope +0.12", ("coh", "AUD"): "slope >0, p=0.063"}.get((m, c), "")
            add("Time-resolved", f"{m} {c}: mean slope (Wilcoxon p)", rep, f"{b[0]:+.3f} ({b[1]:.3g})",
                f"{r_[0]:+.3f} ({r_[1]:.3g})", b[1], r_[1], b[0], r_[0])

# 6. multi-envelope fingerprint ------------------------------------------------
me = {r: pd.read_csv(R(r) / "multi_envelope" / "resp_audio_multi_envelope.csv") for r in RUNS}
rank_rows = []
for m in ("plv", "wpli", "mi"):
    for c in ("VIZ", "AUD", "MULTI"):
        tops = {}
        for r in RUNS:
            g = me[r].query("condition == @c").groupby("envelope")[m].mean().sort_values(ascending=False)
            tops[r] = list(g.index[:3])
            for k, (env, v) in enumerate(g.items(), 1):
                rank_rows.append(dict(run=r, metric=m, condition=c, envelope=env, group_mean=v, rank=k))
        add("Multi-envelope", f"resp {m} {c}: top-3 envelopes", "slow swells + HRV-HF" if m != "mi" else "slow swells",
            ", ".join(tops["baseline"]), ", ".join(tops["refined"]))
pd.DataFrame(rank_rows).to_csv(OUT / "multi_envelope_rank.csv", index=False)

# 7. EEG-audio LMM ----------------------------------------------------------------
es = {r: pd.read_csv(R(r) / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv") for r in RUNS}
m_ = es["baseline"].merge(es["refined"], on=["band", "metric"], suffixes=("_base", "_ref"))
m_.to_csv(OUT / "eeg_stats_comparison.csv", index=False)
for _, x in m_.iterrows():
    for k, lab in (("p_AUD_vs_VIZ", "beta_AUD"), ("p_MULTI_vs_VIZ", "beta_MULTI")):
        rep = ""
        if x.band == "alpha" and k == "p_AUD_vs_VIZ": rep = "AUD elevated"
        if x.band == "low_beta" and k == "p_MULTI_vs_VIZ": rep = "MULTI elevated"
        add("EEG-audio LMM", f"{x.band} {x.metric}: {k} (beta)", rep,
            f"{x[k + '_base']:.3g} ({x[lab + '_base']:+.4f})", f"{x[k + '_ref']:.3g} ({x[lab + '_ref']:+.4f})",
            x[k + "_base"], x[k + "_ref"], x[lab + "_base"], x[lab + "_ref"])
    add("EEG-audio LMM", f"{x.band} {x.metric}: AUD vs MULTI p", "", f"{x.p_AUD_vs_MULTI_base:.3g}", f"{x.p_AUD_vs_MULTI_ref:.3g}",
        x.p_AUD_vs_MULTI_base, x.p_AUD_vs_MULTI_ref,
        x.mean_AUD_base - x.mean_MULTI_base, x.mean_AUD_ref - x.mean_MULTI_ref)

pd.DataFrame(rows).to_csv(OUT / "claims_comparison.csv", index=False)

# per-subject shifts (respiration whole-condition scalars) ---------------------
ps = summ["baseline"].merge(summ["refined"], on=["subject_id", "condition"], suffixes=("_base", "_ref"))
for m in ("plv", "wpli", "coh_band_avg", "xcorr_peak_r", "mi"):
    ps[f"d_{m}"] = ps[f"{m}_ref"] - ps[f"{m}_base"]
ps.to_csv(OUT / "per_subject_resp.csv", index=False)
s3 = ps.query("subject_id == 3")[[c for c in ps.columns if c.startswith("d_")]].abs().to_numpy().max()
print(f"sanity: max |delta| for sub-03 (unchanged sync) = {s3:.3g}")
print(pd.DataFrame(rows)["verdict"].value_counts().to_string())
print(f"written to {OUT}")
