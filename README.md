# HumanNatureAttunement

**Does the body synchronize with nature?** People often describe feeling
"attuned" to natural elements, such as their breath getting sync with the swell of the sea or the motion of a landscape. This project
asks whether that felt experience has a measurable neurophysiological
signature: whether the rhythms of the body (breathing, heart-rate
variability, cortical activity) *couple* to the rhythms of the sensory
environment.

To study it, we treat every modality (audio, video, EEG, ECG/HRV,
respiration) as a 1-D signal and quantify the coupling between sensory
**input** (a sea-coast soundscape or video) and physiological **output**,
through four complementary families of coupling estimators (linear,
oscillatory, information, complexity).

This repository holds the toolbox side of the project:

- the **HNA Python toolbox (beta)** (`src/HNA/`), a modality-agnostic library for
  multimodal coupling, feature extraction, surrogate testing and stats;
- the **methods report** (`reports/methods/`), built on synthetic signals;
- the **video-module report** (`reports/video_v3/`).

The pilot study (n = 5, sea-coast field recordings on the coasts of Chile
and Mallorca, Spain) has its analyses in
[marestarellas/HNA-Pilot](https://github.com/marestarellas/HNA-Pilot).
It installs a pinned release of this toolbox, so work on the toolbox leaves
the pilot results reproducible.

The recording experiments on the Unicorn Core-8 (1/f tracking, frequency
ladder, short series, visual experiment) live in
[AntoineBellemare/HNA-Experiments](https://github.com/AntoineBellemare/HNA-Experiments),
which pins this toolbox in the same way.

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
video frames feed into `HNA.modalities.video` to produce 1-D feature
traces that plug into the same coupling / surrogate / stats / viz
infrastructure used for audio, EEG, ECG, and respiration.

https://github.com/user-attachments/assets/a34a3a87-b420-4da9-9430-ad9d099fa613

Full-quality download (75 MB):
[showcase_compare-01_web.mp4](https://github.com/marestarellas/HumanNatureAttunement/releases/download/media-v1/showcase_compare-01_web.mp4).

## Stimulus generation

`HNA.generation` makes stimuli whose properties follow chosen time series,
so a property of the video (light, wind, waves, playback speed) can be
coupled with respiration, heart rate and EEG against a known driver.

A **driver** is the time series (a sinusoid, tagging tones, a breathing
pacer, 1/f^beta noise, wind turbulence, keyframes or a recorded signal). A
**score** binds drivers to parameters. The same score renders a synthetic
sea, edits filmed footage, drives a presentation loop frame by frame, or
exports per-frame values (`Score.save_csv`) for a game engine or
TouchDesigner. Every render writes a `.score.json` sidecar.

```python
from HNA.generation import Score, Sine, PowerLawNoise, WindTurbulence
from HNA.generation.sea import synthesise, macros, WaveComponent
from HNA.generation.channels import modulate_video
from HNA.generation.validate import validate_track

score = (Score(duration_s=120, fps=30)
         .extend(macros.light(Sine(0.1), depth=0.25))                  # light at 6 cycles/min
         .extend(macros.wind_gusts(WindTurbulence(duration_s=120))))  # gusts on the wind sea
synthesise("sea.mp4", duration_s=120, fps=30, score=score, codec="h264",
           components=[WaveComponent(f_p_hz=0.12, amplitude_m=0.7),
                       WaveComponent(f_p_hz=0.5, direction_deg=50, amplitude_m=0.45)])
validate_track("sea.mp4", score, "image.gain")    # r with the driver, peak at 0.1 Hz

# The same kind of score on filmed footage: playback speed with a 1/f profile
footage = Score(60, 30).add("time.speed", PowerLawNoise(beta=1, duration_s=60),
                            base=1.0, depth=0.25, lo=0.3)
modulate_video("filmed_sea.mp4", "filmed_sea_pink.mp4", footage)
```

`HNA.generation.tagging` holds the standard steady-state paradigms: disk
or full-field flicker, checkerboard pattern reversal, multi-target SSVEP
(including the 40-target joint frequency-phase layout), hemifield tagging
for attention, intermodulation of two image halves, radial motion (SSMVEP)
and fast periodic oddball sequences. Each renders losslessly at the display
refresh rate and reads back with `tagging.validate`, and
`scripts/presentation/psychopy_tagging.py` draws the same paradigm live in
PsychoPy from its JSON.

```python
from HNA.generation import tagging

stim = tagging.MultiTarget(freqs_hz=(7.5, 8.57, 10, 12), refresh_hz=60)
tagging.render(stim, "targets.mkv", duration_s=20)    # FFV1 + .tagging.json
tagging.validate(stim, "targets.mkv")                 # peak and SNR per target
```

`scripts/generation/driver_examples.py` renders a gallery of driven clips
and validates each, `scripts/generation/sea_views.py` renders the sea from
several viewpoints (eye level, cliff, drone, top-down, low sun, storm), and
`scripts/generation/tagging_examples.py` renders every tagging paradigm. `HNA.modalities.video.fingerprint` summarises a clip by
the body rhythms its light and motion can reach, and
`scripts/corpus/fingerprint_corpus.py` compares a set of clips by
category. The sea renderer is described in
[`reports/wave_synthesis/wave_synthesis.tex`](reports/wave_synthesis/wave_synthesis.tex).

## Installation

```bash
uv sync                    # core toolbox, exact versions from uv.lock
uv sync --extra video      # + OpenCV and pydmd for HNA.modalities.video
uv sync --group dev        # + pytest
uv run pytest              # smoke tests (imports, core estimators, study independence)
```

With pip, `pip install -e .` (add `.[video]` for the video module).

## Versions

Releases are git tags `vMAJOR.MINOR.PATCH` (see [`CHANGELOG.md`](CHANGELOG.md)).
A study installs one tag, for example

```toml
dependencies = [
  "humannatureattunement @ git+https://github.com/marestarellas/HumanNatureAttunement.git@v0.2.0",
]
```

and its own `uv.lock` records the exact commit. Changes that alter the
output of a public function get a new minor version, so a study moves to
a new toolbox release only when it chooses to.

## Methods-suite figures

A set of standalone, paper-ready figures built on synthetic signals shows
*what each coupling family detects*, independent of the pilot dataset —
useful as a methods section or teaching reference. The generators live in
[`scripts/figures/methods/`](scripts/figures/methods/) and write to
[`reports/methods/figures/`](reports/methods/figures/); the first three are
previewed in the visual tour above. The worked-example figure
(`Methods6v2_worked_example.png`) uses one pilot recording, so its
generator lives with the pilot analyses.

## Building the reports

```bash
cd reports/methods && tectonic -X compile methods.tex
cd reports/video_v3 && tectonic -X compile video_v3.tex
```

`tectonic` auto-downloads the necessary LaTeX packages on first run. Install
with `conda install -c conda-forge tectonic` or `cargo install tectonic`.

## Documentation

- [`src/HNA/README.md`](src/HNA/README.md) is the toolbox guide, with the
  module map, coupling-method table, surrogate testing recipe, plotting
  style and guidelines for adding modalities.
- [`CHANGELOG.md`](CHANGELOG.md) lists what changed in each release.
- [`reports/methods/methods.tex`](reports/methods/methods.tex) and
  [`reports/video_v3/video_v3.tex`](reports/video_v3/video_v3.tex) are the
  methods and video-module reports (LaTeX source).

## Authors

Antoine Bellemare-Pepin, Mar Estarellas, Karim Jerbi, Michael Lifshitz.

## License

MIT.
