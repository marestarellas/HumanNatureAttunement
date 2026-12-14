#!/usr/bin/env python3
"""Run the BIAL-report pipeline with the REFINED or the HAND audio sync, side by
side with the original outputs (nothing under data/processed, results/<x> or
reports/*/figures is written).

  --sync refined (default)
    data/sync_refined/processed/   preprocessing outputs (01-04, + ECG/HRV)
    results/sync_refined/          coupling results, stats, figures, logs
  --sync hand
    data/sync_hand/processed/      copy of the analysis inputs in data/processed
    results/sync_hand/             same analyses on the hand-sync data

Steps (refined)
  1. 01_align_and_annotate.py --sync-source refined (audio_sync_refined from config;
     subjects without one fall back to audio_sync)
  2. 02-04 on the refined processed root
  3. ECG/HRV: copied from data/processed when merged_annotated_cut.csv is
     byte-identical (it is: audio_sync only changes the audio side); otherwise
     recomputed with 05_preprocess_ecg.py + extract_hrv_features.py
Steps (hand)
  1-3. copy merged_annotated_with_audio.csv, audio_<COND>.wav, ecg_processed/ and
     hrv_features_*.csv from data/processed (some analysis scripts write their
     per-subject JSONs next to their inputs, so they never run on data/processed)
Both
  4. All coupling analyses, stats and report figures, with explicit output dirs

Usage
  python scripts/run_sync_refined_pipeline.py                 # refined, full (~45 min, ~5 GB)
  python scripts/run_sync_refined_pipeline.py --skip-preproc  # reuse data/sync_refined
  python scripts/run_sync_refined_pipeline.py --sync hand     # hand reference (~30 min, ~2.6 GB)
  python scripts/compare_sync_claims.py                       # -> results/audio_sync_refinement/
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HAND = DATA / "processed"
SUBS2 = ["02", "03", "04", "05", "06"]
SUBS1 = [s.lstrip("0") for s in SUBS2]
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
REF_ROOT = REF = OUT = None


def configure(sync):
    global REF_ROOT, REF, OUT
    REF_ROOT = DATA / f"sync_{sync}"
    REF = REF_ROOT / "processed"
    OUT = ROOT / "results" / f"sync_{sync}"


def sha(p, chunk=1 << 22):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Runner:
    def __init__(self):
        self.log_dir = OUT / "logs"; self.log_dir.mkdir(parents=True, exist_ok=True)
        self.status, self.n = [], 0

    def run(self, name, script, *args):
        self.n += 1
        log = self.log_dir / f"{self.n:02d}_{name}.log"
        cmd = [sys.executable, str(ROOT / script), *map(str, args)]
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n"); f.flush()
            rc = subprocess.call(cmd, cwd=str(ROOT), env=ENV, stdout=f, stderr=subprocess.STDOUT)
        self.status.append(dict(step=self.n, name=name, rc=rc, sec=round(time.time() - t0, 1), log=log.name))
        (OUT / "status.json").write_text(json.dumps(self.status, indent=1))
        print(f"{self.n:02d} {name}: rc={rc} ({time.time() - t0:.0f}s)", flush=True)
        if rc != 0:
            raise SystemExit(f"step {name} failed; see {log}")


def copy_ecg_hrv():
    for s in SUBS2:
        src, dst = HAND / f"sub-{s}", REF / f"sub-{s}"
        (dst / "tables").mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "ecg_processed", dst / "ecg_processed", dirs_exist_ok=True)
        for f in (src / "tables").glob("hrv_features_*.csv"):
            shutil.copy2(f, dst / "tables" / f.name)


def preprocess_hand(r):
    for s in SUBS2:
        src, dst = HAND / f"sub-{s}", REF / f"sub-{s}"
        (dst / "tables").mkdir(parents=True, exist_ok=True)
        (dst / "audio").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "tables" / "merged_annotated_with_audio.csv", dst / "tables")
        for f in (src / "audio").glob("audio_*.wav"):
            shutil.copy2(f, dst / "audio" / f.name)
    copy_ecg_hrv()
    r.status.append(dict(step=0, name="copy hand-sync analysis inputs from data/processed", rc=0))
    (OUT / "status.json").write_text(json.dumps(r.status, indent=1))
    print("hand-sync inputs copied to", REF, flush=True)


def preprocess_refined(r):
    r.run("01_align_and_annotate", "scripts/preprocessing/01_align_and_annotate.py",
          "--subjects", *SUBS2, "--sync-source", "refined", "--output-dir", REF, "--overwrite")
    r.run("02_compute_audio_envelopes", "scripts/preprocessing/02_compute_audio_envelopes.py",
          "--subjects", *SUBS2, "--processed-dir", REF, "--overwrite")
    r.run("03_merge_audio_into_tables", "scripts/preprocessing/03_merge_audio_into_tables.py",
          "--subjects", *SUBS2, "--savepath", REF, "--overwrite")
    r.run("04_cut_audio_by_conditions", "scripts/preprocessing/04_cut_audio_by_conditions.py",
          "--subjects", *SUBS1, "--data-dir", REF_ROOT)
    identical = {}
    for s in SUBS2:
        a, b = REF / f"sub-{s}" / "tables" / "merged_annotated_cut.csv", HAND / f"sub-{s}" / "tables" / "merged_annotated_cut.csv"
        identical[s] = a.exists() and b.exists() and sha(a) == sha(b)
        full = REF / f"sub-{s}" / "tables" / "merged_annotated.csv"
        if full.exists():
            full.unlink()  # identical to data/processed (does not depend on audio_sync); ~300 MB each
    (OUT / "eeg_physio_identity_check.json").write_text(json.dumps(identical, indent=1))
    if all(identical.values()):
        copy_ecg_hrv()
        print("ECG/HRV copied from data/processed (EEG/physio tables identical)")
    else:
        print(f"EEG/physio tables differ {identical}; recomputing ECG/HRV")
        r.run("05_preprocess_ecg", "scripts/preprocessing/05_preprocess_ecg.py",
              "--subjects", *SUBS1, "--data-dir", REF_ROOT, "--overwrite")
        r.run("extract_hrv_features", "scripts/features/extract_hrv_features.py",
              "--subjects", *SUBS1, "--data-dir", REF_ROOT, "--overwrite")


def analyses(r):
    D, R, F = REF_ROOT, OUT, OUT / "figures"
    a, fp = "scripts/analysis/", "scripts/figures/preliminary/"
    r.run("resp_audio_coupling", a + "compute_resp_audio_coupling.py",
          "--subjects", *SUBS2, "--data-dir", D, "--figures-dir", F / "per_subject", "--overwrite")
    r.run("hrv_audio_coupling", a + "compute_hrv_audio_coupling.py",
          "--subjects", *SUBS2, "--data-dir", D, "--figures-dir", F / "per_subject", "--overwrite")
    r.run("resp_multi_envelope", a + "compute_resp_audio_multi_envelope.py",
          "--subjects", *SUBS1, "--data-dir", D, "--results-dir", R / "multi_envelope")
    r.run("hrv_multi_envelope", a + "compute_hrv_audio_multi_envelope.py",
          "--subjects", *SUBS1, "--data-dir", D, "--results-dir", R / "multi_envelope_hrv")
    r.run("eeg_audio_correlation", a + "compute_eeg_audio_correlation.py",
          "--subjects", *SUBS1, "--conditions", "VIZ", "AUD", "MULTI", "RS1", "RS2",
          "--data-dir", D, "--output-dir", R / "audio_eeg_correlation")
    r.run("eeg_audio_phase_coupling", a + "compute_eeg_audio_phase_coupling.py",
          "--subjects", *SUBS1, "--data-dir", D, "--results-dir", R / "eeg_audio_phase_coupling")
    r.run("eeg_audio_stats", "scripts/stats/run_eeg_audio_phase_coupling_stats.py",
          "--plv-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling.csv",
          "--corr-csv", R / "audio_eeg_correlation" / "audio_eeg_correlation_results.csv",
          "--out", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv")
    r.run("nature_vs_rest", fp + "nature_vs_rest.py", "--subjects", *SUBS1,
          "--modalities", "resp", "hrv_meannn", "hrv_meannn_swell_0p1",
          "--data-dir", D, "--report-dir", F, "--results-dir", R / "nature_vs_rest")
    r.run("compare_coupling_conditions", fp + "compare_coupling_conditions.py", "--subjects", *SUBS1,
          "--conditions", "VIZ", "AUD", "MULTI", "--data-dir", D, "--output-dir", F / "respiration_audio",
          "--results-dir", R / "coupling_comparison", "--report-dir", F)
    r.run("compare_hrv_audio_coupling", fp + "compare_hrv_audio_coupling.py", "--subjects", *SUBS1,
          "--hrv-feature", "hr_instantaneous", "HRV_MeanNN", "--conditions", "VIZ", "AUD", "MULTI",
          "--metrics", "xcorr", "coherence", "plv", "wpli",
          "--data-dir", D, "--figures-dir", F / "hrv_audio", "--results-dir", R / "hrv_audio_coupling_comparison")
    r.run("phase_polar", fp + "phase_polar.py", "--subjects", *SUBS1, "--data-dir", D,
          "--figures-dir", F, "--results-dir", R / "phase_polar")
    for m in ("plv", "wpli", "coh", "xcorr"):
        r.run(f"time_resolved_{m}", fp + "time_resolved_coupling.py", "--subjects", *SUBS1,
              "--metric", m, "--data-dir", D, "--figures-dir", F)
    r.run("resp_multi_envelope_heatmap", fp + "resp_multi_envelope_heatmap.py",
          "--input-csv", R / "multi_envelope" / "resp_audio_multi_envelope.csv", "--figures-dir", F)
    r.run("hrv_multi_envelope_heatmap", fp + "hrv_multi_envelope_heatmap.py",
          "--input-csv", R / "multi_envelope_hrv" / "hrv_audio_multi_envelope.csv", "--figures-dir", F)
    r.run("eeg_audio_correlation_3cond", fp + "eeg_audio_correlation_3cond.py",
          "--corr-csv", R / "audio_eeg_correlation" / "audio_eeg_correlation_results.csv",
          "--stats-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv",
          "--out", F / "eeg_audio_correlation_3cond")
    for m in ("plv", "wpli"):
        r.run(f"eeg_audio_{m}_3cond", fp + f"eeg_audio_{m}_3cond.py",
              "--phase-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling.csv",
              "--stats-csv", R / "eeg_audio_phase_coupling" / "eeg_audio_phase_coupling_stats.csv",
              "--out", F / f"eeg_audio_{m}_3cond")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", choices=["refined", "hand"], default="refined",
                    help="refined (default): audio_sync_refined; hand: the original audio_sync reference")
    ap.add_argument("--skip-preproc", action="store_true", help="reuse data/sync_<sync>/processed")
    a = ap.parse_args()
    configure(a.sync)
    r = Runner()
    if not a.skip_preproc:
        (preprocess_hand if a.sync == "hand" else preprocess_refined)(r)
    analyses(r)
    print(f"done -> {OUT}")
