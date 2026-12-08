# HNA pilot study

**Does the body synchronize with nature?** People often describe feeling
"attuned" to natural elements, such as their breath getting sync with the swell of the sea or the motion of a landscape. This project
asks whether that felt experience has a measurable neurophysiological
signature: whether the rhythms of the body (breathing, heart-rate
variability, cortical activity) *couple* to the rhythms of the sensory
environment.

This repository holds the analyses of the pilot study, a field study on
the coasts of Chile and Mallorca (Spain). Five participants (sub-02 to
sub-06) experienced the sea in three conditions, auditory-only (AUD),
visual-only (VIZ) and audio-visual (MULTI), between two silent rest
periods (RS1, RS2). We recorded 32-channel EEG, single-lead ECG, a
respiration belt and the on-site audio.

The coupling methods come from the HNA toolbox
([marestarellas/HumanNatureAttunement](https://github.com/marestarellas/HumanNatureAttunement)),
installed at a pinned release (`v0.5.0`, see `pyproject.toml`). Work on the
toolbox therefore leaves these results unchanged until this repository moves
to a newer release on purpose.

## Layout

```
src/hna_pilot/          pilot-specific code (imported as hna_pilot)
  io.py                 loaders for the recorder's per-channel CSVs and the TASCAM audio
  triggers.py           trigger alignment, RS1 / conditions / RS2 annotation
  conditions.py         condition palette and order, segment extraction
scripts/
  preprocessing/        01 align + annotate ... 05 ECG cleaning
  features/             EEG band power + entropy, HRV
  analysis/             respiration-, HRV- and EEG-audio coupling
  stats/                LMMs, Friedman + Wilcoxon, FDR
  figures/preliminary/  report figures
  figures/methods/      worked-example figure for the toolbox methods report
  reproduce_pilot.py    rebuild every output from the raw recordings
  compare_pilot_outputs.py  compare two output folders
config/subjects.json    per-subject condition order, audio sync, trigger fixes, status
reports/                preliminary_results/ and bial_preliminary/ (TeX + figures)
results/                curated result tables used by the reports
notebooks/              exploration notebooks (legacy/ keeps old prototypes)
data/                   recordings and processed tables (gitignored)
```

## Installation

```bash
git clone https://github.com/marestarellas/sea-project-pilot.git
cd sea-project-pilot
uv sync                 # Python 3.12, toolbox v0.5.0 and the exact package versions in uv.lock
uv run pytest           # fast checks of the pilot package and config
```

`uv sync` installs the toolbox from its git tag, so a fresh clone needs
network access once.

## Reproducing the results

```bash
uv run python scripts/reproduce_pilot.py --out data/repro/my_run
uv run python scripts/compare_pilot_outputs.py <reference_run> data/repro/my_run
```

`reproduce_pilot.py` runs the 40 steps from raw recordings to report
tables and figures (about one hour and 6 GB for five subjects) into the
`--out` folder, and leaves `data/processed`, `results/` and `reports/`
untouched. It fixes `PYTHONHASHSEED`, so two runs of the same code give
identical data files. `--raw-dir` points to recordings stored elsewhere,
and `--sync-source refined` uses the re-estimated audio sync.

`compare_pilot_outputs.py` compares every CSV, JSON and NPY file by value
and lists any difference. [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) records
the reference runs and the checks made when the pilot moved out of the
toolbox repository.

## Adding participants

1. Put the recordings under `data/sub-XX/` with the same layout as the
   existing subjects (`eeg/`, `physio/`, `audio/`).
2. Add `sub-XX` to `config/subjects.json` with its condition order,
   `audio_sync`, any trigger patches, and `"status": "ready"`.
3. Run the pipeline with the new list, for example
   `uv run python scripts/reproduce_pilot.py --out data/repro/n6 --subjects 02 03 04 05 06 07`.

The pipeline code stays the same. Adding subjects changes the group
statistics, so tag the new state (for example `pilot-v1.1`) once its
results are reviewed.

## Reports

```bash
cd reports/bial_preliminary && tectonic -X compile report.tex
cd reports/preliminary_results && tectonic -X compile report.tex
```

[`REPORT.md`](REPORT.md) holds the narrative project status, the subject
table and the audio-sync refinement notes.

## Authors

Antoine Bellemare-Pepin, Mar Estarellas, Karim Jerbi, Michael Lifshitz.

## License

MIT.
