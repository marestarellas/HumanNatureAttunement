# Reproducibility

This file records how the pilot results are rebuilt, which software
versions produce them, and the checks made when the pilot analyses moved
out of the toolbox repository.

## Versions

| What | Version |
|---|---|
| Pilot results | `pilot-v1.0`, tag on `marestarellas/HumanNatureAttunement` (commit `d59b6f0`), the last state where pilot and toolbox shared one repository |
| Pilot package | `hna-pilot` 1.0.1 (this repository), the same analyses with the pilot-specific code in `src/hna_pilot` |
| Toolbox | `humannatureattunement` v0.5.0, installed from its git tag (v0.2.0 until `hna-pilot` 1.0.0) |
| Python | 3.12 |
| Main packages | numpy 2.4.6, scipy 1.18.0, pandas 2.3.3, mne 1.12.1, neurokit2 0.2.13, scikit-learn 1.9.0, statsmodels 0.14.6 |

`uv.lock` pins every package, and the `constraint-dependencies` in
`pyproject.toml` hold the 46 packages of the `pilot-v1.0` environment at
their exact versions. `uv sync` therefore rebuilds that environment, with
toolbox v0.5.0 in place of the toolbox at `pilot-v1.0` (tagged `v0.1.0`).
Toolbox v0.2.0 differs from `v0.1.0` only by the removal of the pilot code,
which now lives in `hna_pilot` with unchanged function bodies. Toolbox
v0.5.0 keeps the function files the pilot imports identical to v0.2.0 and
adds new modules beside them.

## Rebuilding the results

```bash
uv sync
uv run python scripts/reproduce_pilot.py --out data/repro/my_run --raw-dir <recordings>
uv run python scripts/compare_pilot_outputs.py <reference_run> data/repro/my_run
```

The runner executes the 40 steps from raw recordings to report tables and
figures, using the hand-measured audio sync of `config/subjects.json`
(`--sync-source refined` switches to the re-estimated one). It sets
`PYTHONHASHSEED=0`, because the surrogate scripts seed their random
generators from `hash()`, and the mutual-information estimators use
`random_state=42`. Two runs of the same code in the same environment
therefore write identical data files.

Each run folder holds the step logs in `logs/`, and `status.json` with the
exit code, duration and number of caught tracebacks of each step.
`manifest.json` records the git commit, the package versions and the sha1
of every output file. `--slim-mb 50` deletes the large intermediate tables
after hashing them, and the comparison script checks those files against
the manifest hash.

## Reference runs

**Run A, `pilot-v1.0`.** The pipeline in the toolbox repository, run on
2026-12-06 from the raw recordings of sub-02 to sub-06, in the repository
environment synced from its `uv.lock`. Steps 1 to 6 ran at commit
`7c64087` and steps 7 to 40 at commit `96087da`. The code of steps 1 to 6
is identical at the two commits. The manifest lists 708 output files.

**Run B, this package.** A fresh clone of the `pilot` branch of the toolbox
repository (commit `71c9df5`, also in this repository's history),
`uv sync --locked`, then all 40 steps in one invocation from
the same raw recordings, with `--slim-mb 50`.

**Result.** Run B equals Run A in every data file. All 268 CSV, JSON and
NPY files have identical bytes, 20 of them (the large intermediate tables)
through the manifest hashes. Of the 440 figure and audio files, 392 have
identical bytes. The other 48 are 37 PDFs, which embed their creation
date, and 11 PNGs whose scatter points used unseeded jitter
(`compare_hrv_audio_coupling.py`, `time_resolved_coupling.py`). Those two
scripts now seed the jitter and give identical PNGs on repeated runs.
Run B took 58 minutes.

**Run C, toolbox v0.5.0.** A clone of this package at commit `a0d5f69`
with toolbox v0.5.0 (commit `20a8381`) installed in place of v0.2.0, all
40 steps in one invocation on 2026-12-07 from the same raw recordings,
with `--slim-mb 50`. Run C equals Run A in every data file, with identical
bytes in all 268 CSV, JSON and NPY files. The same 48 figure files differ
from Run A as in Run B. 33 of the 37 PDFs are identical once the creation
date is removed. The 11 PNGs and the 4 PDFs of the time-resolved figures
show the same points at shifted horizontal jitter positions, because Run A
predates the seeded jitter.

## Tracked result tables

`results/` holds the tables the reports read. At `pilot-v1.0` every tracked
table is the Run A output, so a run in the locked environment reproduces
them byte for byte. Compared with the tables tracked before the freeze,
which came from intermediate files of May 2026 and older library versions,
the values changed as follows.

- `audio_eeg_correlation`, `audio_eeg_correlation_band_matched`,
  `coupling_comparison/statistical_results.json`, `phase_polar`,
  `multi_envelope_hrv`: equal within 1e-4.
- `coupling_comparison/coupling_summary_all.csv`,
  `multi_envelope/resp_audio_multi_envelope.csv` and the respiration
  cross-correlation row of `nature_vs_rest`: the old tables came from
  per-subject files written on 2026-05-06 by a `windowed_xcorr` that
  demeaned overlapping windows in place, so each window altered the data of
  the next. The function was fixed on 2026-05-07. The nature-versus-rest
  LMM p for respiration cross-correlation moves from 0.066 to 0.075, still a
  trend. Group-mean cross-correlation in the multi-envelope table moves by
  at most 0.003. PLV, wPLI, coherence and every cardiac value are unchanged.
- `eeg_audio_phase_coupling` and its stats: sub-02 has five dead channels
  (constant signal). They are now dropped in all six bands, where the old
  table kept them in delta. Every condition contrast keeps its significance
  level.
- `cross_modal` and `surrogate_tests`: the old tables predate a
  regeneration of the per-subject coupling files on 2026-05-06, which
  changed the respiration PLV of sub-05 MULTI and sub-06 VIZ. The
  heart-rate PLV column now reads the instantaneous-heart-rate files.
- `hrv_audio_coupling_comparison`: since 2026-05-08 coherence, PLV and wPLI
  are computed on instantaneous heart rate, and their table is
  `hr_audio_coupling_comparison` (new in `results/`). It holds the values
  the preliminary report quotes (coherence Friedman p = 0.022, PLV and wPLI
  p = 0.819). The HRV table keeps the cross-correlation rows.
- `resting_state_features`: the old table came from EEG feature files made
  by uncommitted code. The committed feature code of
  2026-05-06 gives the new values exactly. The same two features (low-beta
  and high-beta relative power) pass FDR.
- `surrogate_resp_audio` and `surrogate_hrv_audio`: the observed values are
  equal within 1e-7. The null distributions differ because the May runs used
  a random hash seed. Every row keeps its significance (7 of 75 and 2 of 75
  rows below p = 0.05).

## Code changes made while freezing pilot-v1.0

- `compute_eeg_audio_correlation.py` keeps the filters that produced its
  results (`sosfiltfilt` padded with `min(len // 4, 500)` samples, float64
  resampling). The toolbox `bandpass` it called since May uses scipy's
  default padding, which changes r by up to 0.07 on these segments. The
  script, the coherence script and the mutual-information script take the
  `EEG-ch*` columns as channels, where the old exclusion list also let the
  eight `env_*` band envelopes through.
- `HNA.features.psd` and `spectrum_overlay.py` call `np.trapezoid`, because
  numpy 2.4 removed `np.trapz`. `extract_eeg_features.py` exits with an
  error when a subject fails.
- `compute_eeg_audio_phase_coupling.py` skips constant channels before
  filtering.
- `cross_modal_coupling.py` reads the heart-rate PLV from the
  instantaneous-heart-rate files.
- `reproduce_pilot.py` counts the tracebacks in each step log.

The reports in `reports/` predate the freeze. In both reports the
respiration cross-correlation p of the nature-versus-rest contrast (0.066)
is 0.075 with the frozen pipeline, and the cross-correlation panels of
`nature_vs_rest_resp.png` and `resp_multi_envelope_heatmap.png` show the
old values. In the preliminary report the p-values of
`eeg_audio_plv_3cond.png` and `eeg_audio_wpli_3cond.png` shift slightly with
the same significance levels. The frozen run writes the current figures to
`<out>/figures`.

## Limitations

- Both reference runs ran on one Windows 11 machine. Other platforms and
  BLAS builds can change trailing digits, so comparisons across machines
  should use `--rtol 1e-6`.
- Figures are compared by sha1 only. PDFs embed their creation date, so
  their bytes differ between runs. Their content follows from the compared
  tables.
- Steps 24 and 25 write per-subject time plots only for the metrics present
  in each coupling file and log a caught error for the others (13
  tracebacks). Their tables are complete.
- The reference runs use the hand-measured audio sync. The refined sync
  (`--sync-source refined`) awaits its own reference run.
