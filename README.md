# HumanNatureAttunement

**Does the body synchronize with nature?** People often describe feeling
"attuned" to a natural setting — their breath and attention slipping into
step with the swell of the sea or the motion of a landscape. This project
asks whether that felt experience has a measurable neurophysiological
signature: whether the slow rhythms of the body (breathing, heart-rate
variability, cortical activity) *couple* to the rhythms of the sensory
environment.

To study it, we treat every modality — audio, video, EEG, ECG/HRV,
respiration — as a 1-D signal and quantify the coupling between sensory
**input** (a sea-coast soundscape or video) and physiological **output**,
through four complementary families of coupling estimators (linear,
oscillatory, information, complexity).

This repository holds three things:

- the **HNA Python toolbox** (`src/HNA/`) — a modality-agnostic library for
  multimodal coupling, feature extraction, surrogate testing, and stats;
- the **processing & analysis scripts** that run the pilot study end-to-end;
- a **preliminary results report** from the pilot dataset (n = 5, sea-coast
  field recordings on the coasts of Chile and Mallorca, Spain).

It is the analysis home of the *Multisensory Synchronization as a Mechanism
of Nature Connectedness* project, shared openly for collaborators and
reproduction.

## What's in the toolbox

The HNA toolbox is built around the question *"do two 1-D physiological/sensory
signals couple, and how?"* The answer depends on what kind of structure
you suspect, so the toolbox groups every coupling estimator into four
families that each ask a different question:

| Family            | Asks                                                     | Methods                                                        |
|-------------------|----------------------------------------------------------|----------------------------------------------------------------|
| **Linear**        | Do amplitudes co-vary linearly, with possible lag?       | windowed cross-correlation                                     |
| **Oscillatory**   | Are they synchronised in phase / share a band?           | Welch coherence, PLV, wPLI, PAC (Tort MI, Canolty MVL)         |
| **Information**   | Is there *any* (also non-linear) dependence, with direction? | MI, effective MI (bias-corrected), Granger, transfer entropy   |
| **Complexity**    | Do their *scaling* statistics match?                     | exponent / fluctuation / MSE matching, alpha-trace coupling    |

All families share a windowed estimator API and plug into the same
surrogate-test (`HNA.surrogates.surrogate_test`), cluster-permutation
(`HNA.stats.cluster_permutation_paired_1d`), and paper-style plotting
(`HNA.viz.*`) infrastructure.

Per-modality preprocessing and modality-agnostic feature extraction
(PSD bands, entropy, fractal exponents, FOOOF aperiodic) are kept in
their own subpackages — see [`src/HNA/README.md`](src/HNA/README.md) for
the full module map.

## Methods report — visual tour

The first three figures of [`reports/methods/methods.tex`](reports/methods/methods.tex)
give a visual entry point to the coupling framework.

### Fig 1 — The features × coupling design space

![Framework matrix](reports/methods/figures/Methods5_features_x_coupling.png)

A 3 × 4 grid: feature rows (raw signal / oscillatory features /
complexity features) crossed with coupling-method columns (linear /
oscillatory / information / complexity). Every coupling analysis lives
in exactly one cell. Bold cells name canonical methods shipped in the
HNA toolbox; the figure also makes two identities visible —
"complexity coupling" is just *linear* coupling on a *complexity*
feature, and PAC is *oscillatory* coupling between two *oscillatory*
features.

### Fig 2 — Each coupling family on the same synthetic pair

![Coupling families on one pair](reports/methods/figures/Methods1_coupling_families.png)

A constructed audio-vs-respiration pair coupled at 0.20 Hz with a 0.5 s
phase lag, viewed through one canonical estimator per family:
cross-correlation (linear), PLV (oscillatory), MI / Pearson scatter
(information), and fluctuation-curve overlap (complexity).

### Fig 3 — Five clear coupling scenarios

![Five coupling scenarios](reports/methods/figures/Methods3_coupling_cases.png)

Five synthetic signal pairs, each constructed to exemplify a single
coupling structure (linear, $90^\circ$ phase-locked, cross-frequency
PAC, non-linear / information, complexity-matched). Each row's
single-method peak corresponds to the family it was built to test —
the take-home is that no single metric is "best" across coupling types.

## Showcase — video modality features

A short clip showing **oscillatory** and **complexity** features
extracted live from the video modality of a sea-coast recording. The
video frames feed into `HNA.modules.video` to produce 1-D feature
traces that plug into the same coupling / surrogate / stats / viz
infrastructure used for audio, EEG, ECG, and respiration.

https://github.com/user-attachments/assets/a34a3a87-b420-4da9-9430-ad9d099fa613

Full-quality download (75 MB):
[showcase_compare-01_web.mp4](https://github.com/marestarellas/HumanNatureAttunement/releases/download/media-v1/showcase_compare-01_web.mp4).

## Pipeline at a glance

```
raw EEG / ECG / respiration / audio
        │
        ▼
scripts/preprocessing/01_align_and_annotate.py
        │   per-subject trigger alignment, condition annotation
        ▼
scripts/preprocessing/02_compute_audio_envelopes.py
        │   12 band-organized audio envelope columns at 256 Hz
        ▼
scripts/preprocessing/03_merge_audio_into_tables.py
        │   -> data/processed/sub-XX/tables/merged_annotated_with_audio.csv
        ▼
scripts/preprocessing/04_cut_audio_by_conditions.py + 05_preprocess_ecg.py
        │   per-condition WAVs, cleaned ECG + R-peaks
        ▼
scripts/features/extract_eeg_features.py + extract_hrv_features.py
        │   PSD band-power + entropy + (FOOOF aperiodic)  via HNA.features
        │   HRV time series                               via HNA.modalities.ecg
        ▼
scripts/analysis/compute_*_coupling.py + compute_eeg_audio_*.py
        │   any of the 4 coupling families, per (subject, condition)
        ▼
scripts/stats/run_*.py  +  scripts/figures/{methods,preliminary,video_v3}/*
        │   LMMs, Friedman + Wilcoxon post-hoc, cluster permutation,
        │   paper-ready figures
        ▼
reports/preliminary_results/report.tex
```

The pipeline is config-driven: per-subject specifics (condition order,
audio sync time, trigger threshold, manual trigger patches) live in
`config/subjects.json` and the scripts default to repo-root-relative paths
(`<repo>/data`, `<repo>/results`, `<repo>/figures`) with explicit
`--data-dir` / `--results-dir` / `--figures-dir` CLI overrides.

## Running the full pilot pipeline

```bash
DATA="/path/to/data"
PYTHONPATH=src

# Stage 0 — preprocessing
python scripts/preprocessing/01_align_and_annotate.py        --subjects 02 03 04 05 06 --data-dir "$DATA" --overwrite
python scripts/preprocessing/02_compute_audio_envelopes.py   --subjects 02 03 04 05 06 --processed-dir "$DATA/processed" --overwrite
python scripts/preprocessing/03_merge_audio_into_tables.py   --subjects 02 03 04 05 06 --savepath "$DATA/processed" --overwrite
python scripts/preprocessing/04_cut_audio_by_conditions.py   --subjects 2 3 4 5 6 --data-dir "$DATA"
python scripts/preprocessing/05_preprocess_ecg.py            --subjects 2 3 4 5 6 --data-dir "$DATA" --overwrite

# Stage 1 — features
python scripts/features/extract_eeg_features.py              --subjects 02 03 04 05 06 --data-dir "$DATA"
python scripts/features/extract_hrv_features.py              --subjects 2 3 4 5 6 --data-dir "$DATA" --overwrite

# Stage 2 — coupling
python scripts/analysis/compute_resp_audio_coupling.py       --subjects 02 03 04 05 06 --data-dir "$DATA" --overwrite
python scripts/analysis/compute_hrv_audio_coupling.py        --subjects 02 03 04 05 06 --data-dir "$DATA" --overwrite
python scripts/analysis/compute_resp_audio_multi_envelope.py --subjects 2 3 4 5 6 --data-dir "$DATA"
python scripts/analysis/compute_eeg_audio_correlation.py     --subjects 2 3 4 5 6 --conditions VIZ AUD MULTI RS1 RS2 --data-dir "$DATA"

# Stage 3 — figures (see scripts/figures/{methods,preliminary,video_v3}/)
python scripts/figures/preliminary/A_spectrum_overlay.py     --subjects 2 3 4 5 6 --conditions VIZ AUD MULTI --data-dir "$DATA"
python scripts/figures/preliminary/nature_vs_rest.py         --subjects 2 3 4 5 6 --modalities resp hrv_meannn hrv_meannn_swell_0p1 --data-dir "$DATA"
```

## Methods-suite figures

A set of standalone, paper-ready figures built on synthetic signals shows
*what each coupling family detects*, independent of the pilot dataset —
useful as a methods section or teaching reference. The generators live in
[`scripts/figures/methods/`](scripts/figures/methods/) and write to
[`reports/methods/figures/`](reports/methods/figures/); the first three are
previewed in the visual tour above.

## Building the preliminary report

```bash
cd reports/preliminary_results
tectonic -X compile report.tex
# → report.pdf  (≈11 MB; gitignored, regenerated locally)
```

`tectonic` auto-downloads the necessary LaTeX packages on first run. Install
with `conda install -c conda-forge tectonic` or `cargo install tectonic`.

## Documentation

- [`src/HNA/README.md`](src/HNA/README.md) — toolbox guide:
  module map, coupling-method table, surrogate testing recipe, plotting
  style, guidelines for adding new modalities.
- [`REPORT.md`](REPORT.md) — narrative project status + reproduction instructions.
- [`reports/preliminary_results/report.tex`](reports/preliminary_results/report.tex) —
  the formal preliminary-results report (LaTeX source).

## Authors

Antoine Bellemare-Pepin, Mar Estarellas, Karim Jerbi, Michael Lifshitz.

## License

MIT.
