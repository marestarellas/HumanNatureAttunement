#!/usr/bin/env python3
"""Rebuild every pilot output from the raw recordings into one isolated folder.

Nothing under data/processed, results/ or reports/ is written. Everything goes
under --out:

  <out>/data/processed/sub-XX/   preprocessing outputs (01-05, HRV, EEG features)
  <out>/results/<name>/          coupling results and stats, same names as results/
  <out>/figures/                 every figure the steps draw
  <out>/logs/NN_<step>.log       one log per step
  <out>/status.json              step, return code, seconds
  <out>/manifest.json            sha1 of every output + git commit + package versions

PYTHONHASHSEED is fixed to 0, because the surrogate scripts derive seeds from
Python's string hash. With it fixed, two runs of the same code give identical
files. Compare runs with scripts/compare_pilot_outputs.py.

Usage
  python scripts/reproduce_pilot.py --out D:/repro/run1                  # full run
  python scripts/reproduce_pilot.py --out D:/repro/run1 --from-step 12   # resume
  python scripts/reproduce_pilot.py --out ... --raw-dir /path/to/data    # raw data elsewhere
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUBJECTS = ["02", "03", "04", "05", "06"]
CONDS3 = ["VIZ", "AUD", "MULTI"]
CONDS5 = ["VIZ", "AUD", "MULTI", "RS1", "RS2"]
CONTRASTS = [("VIZ", "AUD"), ("VIZ", "MULTI"), ("AUD", "MULTI")]
PACKAGES = ["numpy", "scipy", "pandas", "matplotlib", "seaborn", "statsmodels", "mne",
            "neurokit2", "antropy", "scikit-learn", "soundfile", "fooof", "specparam",
            "humannatureattunement", "hna-pilot"]


def build_steps(raw: Path, out: Path, subs2: list[str], sync: str):
    """Return the ordered list of (name, script, args)."""
    subs1 = [s.lstrip("0") or "0" for s in subs2]
    D, P = out / "data", out / "data" / "processed"
    R, F = out / "results", out / "figures"
    a, fp, st = "scripts/analysis/", "scripts/figures/preliminary/", "scripts/stats/"
    steps = [
        # --- Stage 0: preprocessing -------------------------------------------------
        ("01_align_and_annotate", "scripts/preprocessing/01_align_and_annotate.py",
         ["--subjects", *subs2, "--data-dir", raw, "--output-dir", P, "--sync-source", sync, "--overwrite"]),
        ("02_compute_audio_envelopes", "scripts/preprocessing/02_compute_audio_envelopes.py",
         ["--subjects", *subs2, "--processed-dir", P, "--overwrite"]),
        ("03_merge_audio_into_tables", "scripts/preprocessing/03_merge_audio_into_tables.py",
         ["--subjects", *subs2, "--savepath", P, "--overwrite"]),
        ("04_cut_audio_by_conditions", "scripts/preprocessing/04_cut_audio_by_conditions.py",
         ["--subjects", *subs1, "--data-dir", D]),
        ("05_preprocess_ecg", "scripts/preprocessing/05_preprocess_ecg.py",
         ["--subjects", *subs1, "--data-dir", D, "--overwrite"]),
        # --- Stage 1: features ------------------------------------------------------
        ("extract_hrv_features", "scripts/features/extract_hrv_features.py",
         ["--subjects", *subs1, "--data-dir", D, "--overwrite"]),
        ("extract_eeg_features", "scripts/features/extract_eeg_features.py",
         ["--subjects", *subs2, "--data-dir", D]),
        # --- Stage 2: coupling ------------------------------------------------------
        ("resp_audio_coupling", a + "compute_resp_audio_coupling.py",
         ["--subjects", *subs2, "--data-dir", D, "--figures-dir", F / "per_subject", "--overwrite"]),
        ("hrv_audio_coupling", a + "compute_hrv_audio_coupling.py",
         ["--subjects", *subs2, "--data-dir", D, "--figures-dir", F / "per_subject", "--overwrite"]),
        ("resp_multi_envelope", a + "compute_resp_audio_multi_envelope.py",
         ["--subjects", *subs1, "--data-dir", D, "--results-dir", R / "multi_envelope"]),
        ("hrv_multi_envelope", a + "compute_hrv_audio_multi_envelope.py",
         ["--subjects", *subs1, "--data-dir", D, "--results-dir", R / "multi_envelope_hrv"]),
        ("eeg_audio_correlation", a + "compute_eeg_audio_correlation.py",
         ["--subjects", *subs1, "--conditions", *CONDS5, "--data-dir", D,
          "--output-dir", R / "audio_eeg_correlation"]),
        ("eeg_audio_correlation_band_matched", a + "compute_eeg_audio_correlation_band_matched.py",
         ["--subjects", *subs1, "--conditions", *CONDS3, "--data-dir", D,
          "--output-dir", R / "audio_eeg_correlation_band_matched"]),
        ("eeg_audio_phase_coupling", a + "compute_eeg_audio_phase_coupling.py",
         ["--subjects", *subs1, "--data-dir", D, "--results-dir", R / "eeg_audio_phase_coupling"]),
        # --- Stage 3: stats ---------------------------------------------------------
        ("eeg_audio_phase_coupling_stats", st + "run_eeg_audio_phase_coupling_stats.py",
         ["--plv-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling.csv",
          "--corr-csv", R / "audio_eeg_correlation" / "audio_eeg_correlation_results.csv",
          "--out", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv"]),
    ]
    for corr_dir in ("audio_eeg_correlation", "audio_eeg_correlation_band_matched"):
        for c1, c2 in CONTRASTS:
            steps.append((f"correlation_stats_{corr_dir}_{c1}_vs_{c2}", st + "run_correlation_stats.py",
                          ["--metric", "correlation_direct", "--condition1", c1, "--condition2", c2,
                           "--results-dir", R / corr_dir, "--figures-dir", F / corr_dir]))
    # --- Stage 4: report analyses and figures -------------------------------------
    steps += [
        ("nature_vs_rest", fp + "nature_vs_rest.py",
         ["--subjects", *subs1, "--modalities", "resp", "hrv_meannn", "hrv_meannn_swell_0p1",
          "--data-dir", D, "--report-dir", F, "--results-dir", R / "nature_vs_rest"]),
        ("compare_coupling_conditions", fp + "compare_coupling_conditions.py",
         ["--subjects", *subs1, "--conditions", *CONDS3, "--data-dir", D,
          "--output-dir", F / "respiration_audio", "--results-dir", R / "coupling_comparison",
          "--report-dir", F]),
        ("compare_hrv_audio_coupling", fp + "compare_hrv_audio_coupling.py",
         ["--subjects", *subs1, "--hrv-feature", "HRV_RMSSD", "HRV_MeanNN", "HRV_SDNN",
          "--conditions", *CONDS3, "--metrics", "xcorr", "coherence", "plv", "wpli",
          "--data-dir", D, "--figures-dir", F / "hrv_audio",
          "--results-dir", R / "hrv_audio_coupling_comparison"]),
        ("compare_hr_audio_coupling", fp + "compare_hrv_audio_coupling.py",
         ["--subjects", *subs1, "--hrv-feature", "hr_instantaneous", "HRV_MeanNN",
          "--conditions", *CONDS3, "--metrics", "xcorr", "coherence", "plv", "wpli",
          "--data-dir", D, "--figures-dir", F / "hr_audio",
          "--results-dir", R / "hr_audio_coupling_comparison"]),
        ("phase_polar", fp + "phase_polar.py",
         ["--subjects", *subs1, "--data-dir", D, "--figures-dir", F, "--results-dir", R / "phase_polar"]),
    ]
    for m in ("plv", "wpli", "coh", "xcorr"):
        steps.append((f"time_resolved_{m}", fp + "time_resolved_coupling.py",
                      ["--subjects", *subs1, "--metric", m, "--data-dir", D, "--figures-dir", F]))
    steps += [
        ("resp_multi_envelope_heatmap", fp + "resp_multi_envelope_heatmap.py",
         ["--input-csv", R / "multi_envelope" / "resp_audio_multi_envelope.csv", "--figures-dir", F]),
        ("hrv_multi_envelope_heatmap", fp + "hrv_multi_envelope_heatmap.py",
         ["--input-csv", R / "multi_envelope_hrv" / "hrv_audio_multi_envelope.csv", "--figures-dir", F]),
        ("eeg_audio_correlation_3cond", fp + "eeg_audio_correlation_3cond.py",
         ["--corr-csv", R / "audio_eeg_correlation" / "audio_eeg_correlation_results.csv",
          "--stats-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv",
          "--out", F / "eeg_audio_correlation_3cond"]),
        ("eeg_audio_plv_3cond", fp + "eeg_audio_plv_3cond.py",
         ["--phase-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling.csv",
          "--stats-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv",
          "--out", F / "eeg_audio_plv_3cond"]),
        ("eeg_audio_wpli_3cond", fp + "eeg_audio_wpli_3cond.py",
         ["--phase-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling.csv",
          "--stats-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv",
          "--out", F / "eeg_audio_wpli_3cond"]),
        ("cross_modal_coupling", fp + "cross_modal_coupling.py",
         ["--subjects", *subs1, "--conditions", *CONDS3, "--data-dir", D, "--results-dir", R,
          # PLV is computed on instantaneous heart rate since the May 8 HRV
          # rework; the HRV_RMSSD files hold only the slow metrics.
          "--hrv-feature", "hr_instantaneous",
          "--figures-dir", F, "--cross-modal-dir", R / "cross_modal"]),
        ("resting_state_features", fp + "plot_resting_state_features.py",
         ["--subjects", *subs1, "--data-dir", D, "--output-dir", F / "resting_state",
          "--results-dir", R / "resting_state_features"]),
        ("surrogate_resp_audio", fp + "surrogate_resp_audio.py",
         ["--subjects", *subs1, "--data-dir", D, "--n-surrogates", "200",
          "--out", F / "surrogate_resp_audio", "--results-dir", R / "surrogate_resp_audio"]),
        ("surrogate_hrv_audio", fp + "surrogate_hrv_audio.py",
         ["--subjects", *subs1, "--data-dir", D, "--n-surrogates", "200",
          "--out", F / "surrogate_hrv_audio", "--results-dir", R / "surrogate_hrv_audio"]),
        ("surrogate_significance", fp + "surrogate_significance.py",
         ["--subjects", *subs1, "--conditions", *CONDS3, "--n-surrogates", "200", "--data-dir", D,
          "--figures-dir", F, "--results-dir", R / "surrogate_tests"]),
    ]
    return steps


def sha1(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_describe": git("describe", "--tags", "--always", "--dirty"),
        "git_dirty_files": [l for l in git("status", "--porcelain", "--untracked-files=no").splitlines()],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }


def write_manifest(out: Path, args) -> Path:
    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.parent.name != "logs" and p.name not in ("status.json", "manifest.json"):
            files[p.relative_to(out).as_posix()] = {"sha1": sha1(p), "bytes": p.stat().st_size}
    man = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "args": {k: str(v) for k, v in vars(args).items()},
           "environment": environment(), "files": files}
    path = out / "manifest.json"
    path.write_text(json.dumps(man, indent=1))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="Output root (created if missing)")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data", help="Raw data root with sub-XX/ folders")
    ap.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS, help="Two-digit subject ids")
    ap.add_argument("--sync-source", choices=["hand", "refined"], default="hand")
    ap.add_argument("--from-step", type=int, default=1, help="Resume from this step number")
    ap.add_argument("--keep-uncut", action="store_true",
                    help="Keep merged_annotated.csv (~300 MB per subject; only step 01 reads it)")
    ap.add_argument("--slim-mb", type=float, default=0,
                    help="After the manifest is written, delete output files larger than this "
                         "many MB (their sha1 stays in manifest.json). 0 keeps everything.")
    ap.add_argument("--list", action="store_true", help="Print the steps and exit")
    args = ap.parse_args()

    out = args.out.resolve()
    steps = build_steps(args.raw_dir.resolve(), out, args.subjects, args.sync_source)
    if args.list:
        for i, (name, script, _) in enumerate(steps, 1):
            print(f"{i:02d} {name:45s} {script}")
        return

    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)  # use the installed packages only
    status_path = out / "status.json"
    status = json.loads(status_path.read_text()) if args.from_step > 1 and status_path.exists() else []
    status = [s for s in status if s["step"] < args.from_step]

    for i, (name, script, sargs) in enumerate(steps, 1):
        if i < args.from_step:
            continue
        log = logs / f"{i:02d}_{name}.log"
        cmd = [sys.executable, str(ROOT / script), *map(str, sargs)]
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
        sec = round(time.time() - t0, 1)
        # Some scripts catch per-subject errors and still exit 0; the count of
        # tracebacks in the log makes those visible in status.json.
        n_tb = log.read_text(encoding="utf-8", errors="replace").count("Traceback (most recent call last)")
        status.append({"step": i, "name": name, "rc": rc, "sec": sec, "log": log.name,
                       "tracebacks": n_tb})
        status_path.write_text(json.dumps(status, indent=1))
        warn = f", {n_tb} traceback(s) in log" if n_tb else ""
        print(f"{i:02d}/{len(steps)} {name}: rc={rc} ({sec:.0f}s{warn})", flush=True)
        if rc != 0:
            raise SystemExit(f"step {i} {name} failed, see {log}")
        if name == "04_cut_audio_by_conditions" and not args.keep_uncut:
            for p in (out / "data" / "processed").glob("sub-*/tables/merged_annotated.csv"):
                p.unlink()

    flagged = [f"{s['step']:02d} {s['name']} ({s['tracebacks']})" for s in status if s.get("tracebacks")]
    if flagged:
        print("steps with caught errors in their logs: " + ", ".join(flagged))
    print(f"manifest -> {write_manifest(out, args)}")
    if args.slim_mb > 0:
        slim(out, args.slim_mb)
    print(f"done -> {out}")


def slim(out: Path, limit_mb: float) -> None:
    """Delete outputs above limit_mb that the manifest records."""
    files = json.loads((out / "manifest.json").read_text())["files"]
    freed = 0
    for rel, info in files.items():
        if info["bytes"] > limit_mb * 1e6:
            p = out / rel
            if p.exists():
                freed += info["bytes"]
                p.unlink()
    print(f"slimmed: freed {freed / 1e9:.2f} GB (hashes kept in manifest.json)")


if __name__ == "__main__":
    main()
