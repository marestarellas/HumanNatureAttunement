# Structure of the toolbox

The toolbox does four things. It describes environmental signals, it
describes biosignals, it compares the two, and it generates stimuli with set
properties to test those comparisons. Each of the four has one entry point,
and all of them exchange the same object, the `Signal`.

```
                 generation                       signals.env            signals.physio
        drivers, Score, scenes, paradigms     describe(file) -> Signals   cleaning, from_table
                     |                                 |                        |
                     | from_score (ground truth)       |                        |
                     v                                 v                        v
                  +--------------------------- Signal ----------------------------+
                  |        data, fs, t0, channels, modality, events, meta          |
                  +----------------------------------------------------------------+
                         |                                   |
                  features.extract                    coupling.couple
               one Signal -> numbers              two Signals -> CouplingResult
                         |                                   |
                         +------------- stats, surrogates, viz --------------------+

   experiment: Protocol (what each block contains) -> session runner -> recording
               -> load_session (EEG Signal + Trials) -> tag_table, trial_table
```

## Packages

| Package | Role | Entry points |
| --- | --- | --- |
| `HNA.core` | Shared contracts | `Signal`, `align`, `sliding`, `psd`, `spectral_exponent`, `peak_snr`, `tag_snr`, `band_profile`, `make_surrogate` |
| `HNA.signals` | Any modality as Signals, and files as summary rows | `describe`, `from_score`, `physio.from_table`, `profile`, `fingerprint`, `describe_folder` |
| `HNA.features` | One signal to numbers | `extract`, `list_features`, `register_feature` |
| `HNA.coupling` | Two signals to a coupling value | `couple`, `couple_all`, `list_methods`, `register` |
| `HNA.generation` | Stimuli with set properties | `Score`, drivers, `scenes.render_scene`, `tagging`, `battery` |
| `HNA.experiment` | Protocol to results table | `Protocol`, `runner`, `load_session`, `tag_table`, `trial_table` |
| `HNA.experiment.ladder*` | Frequency ladder, controlled and natural tags from 0.1 to 30 Hz (`docs/frequency_ladder.md`) | `ladder.design`, `ladder.build_stimuli`, `ladder_analysis.fast_table`, `ladder_analysis.slow_table` |
| `HNA.experiment.onef*` | Spectral-exponent tracking task (`docs/onef_experiment.md`) | `onef.design`, `onef_runner`, `onef_analysis.tracking`, `onef_sim.simulate_recording` |
| `HNA.acquisition` | Clocks of a recording | `sync.rebuild_eeg`, `sync.photodiode_lag` |
| `HNA.stats`, `HNA.surrogates`, `HNA.viz` | Inference and figures | unchanged |

`HNA.modalities` keeps the per-modality functions (`decompose_envelope`,
`quantify_video`, `filter_eeg`, `clean_respiration`, `preprocess_ecg_segment`).
`HNA.signals` calls them and returns Signals.

## The Signal

A `Signal` holds samples of one or several channels on a regular grid, with
the sampling rate, the time of the first sample on the recording clock,
channel names, a modality tag and events. `align(a, b)` puts two signals of
different rates and start times on one grid. `couple` does this itself, so a
256 Hz audio envelope and a 4 Hz heart-rate series go in as they are.

```python
from HNA.signals import describe
from HNA.signals.physio import from_table
from HNA.coupling import couple, couple_all, to_frame

env = describe("sea.wav")["env_swell_0p1"]              # environment
resp = from_table(df, "respiration", fs=256, modality="respiration")   # body

couple(env, resp, "plv", f0=0.1)                         # one method
couple(env, resp, "plv", win_sec=120, step_sec=30)       # over time
couple(env, resp, "coherence", n_surrogates=200)         # with a surrogate test
to_frame(couple_all(env, resp))                          # every method, one table
```

Every method returns a `CouplingResult` with the same fields: `value`,
`times_s` and `values` when windowed, `p`, `z` and `null` after a surrogate
test, and `extras` for what the method reports besides its value. By
convention the first argument is the environment and the second the body, and
directed methods measure the influence of the first on the second.

The functions of the four family modules (`windowed_xcorr`, `plv_phase_sync`,
`band_coherence` and the others) keep their signatures and return types.

### Choosing the surrogate

`couple(..., n_surrogates=200, surrogate=name)` takes a name from
`HNA.core.surrogates`.

| Signal | Surrogate | What it keeps |
| --- | --- | --- |
| Broadband (envelope, respiration, heart rate) | `phase_shuffle` | the power spectrum |
| Aperiodic with slow structure | `time_shift` | the whole waveform |
| Slow relation, fast structure to keep | `block_shuffle` | the content of each block |
| Tagged or narrow-band response | `frequency_shift` | the envelope and spectral shape |

A signal dominated by one sinusoid keeps it under `phase_shuffle` and
`time_shift`, so its phase locking stays high under those nulls.
`frequency_shift` moves the response a fraction of a hertz away and tests
whether locking is specific to the stimulus frequency.

## Describing files

```python
from HNA.signals import describe, profile, fingerprint, describe_folder

sigs = describe("rain.mp4")                 # luminance, frame_diff, flow_mag_mean, ...
profile(sigs["luminance"])                  # band powers, breathing peak, 1/f exponent, complexity
fingerprint("rain.mp4")                     # one row: picture, and sound under audio.* keys
table = describe_folder("clips/", out="clips.csv", workers=6)
```

### Regions of the frame

```python
describe("beach.mp4", grid=(4, 4))                       # 16 tiles
describe("beach.mp4", patch_frac=0.2)                    # square tiles, side 20% of the height
describe("beach.mp4", regions={"sky": (0, 0, 1, 0.4), "water": (0, 0.4, 1, 1)})

lum = describe("beach.mp4", grid=(4, 4))["region.luminance"]
couple(lum.channel("r3c1"), respiration, "plv", f0=0.2)  # one tile against a biosignal

fingerprint_regions("beach.mp4", grid=(4, 4))            # one row per tile
describe_folder("clips/", by_region={"patch_frac": 0.25})
```

Boxes are `(x0, y0, x1, y1)` in fractions of the frame from the top left. A
region can also be a boolean mask, or an array with one box per frame for a
region that moves, such as a window around a gaze position. Each region gives
luminance, contrast, saturation, motion energy and optical-flow speed.

`describe` returns time courses, for coupling with a biosignal. `fingerprint`
returns numbers, for comparing files with each other or a filmed clip with a
rendered one. `describe_folder` accepts a folder, a list of paths or a CSV
manifest whose columns (category, licence) are carried into the table.

## Adding things

**A coupling method.** One function and one decorator. It then has windows,
surrogate tests, alignment and a row in `couple_all`.

```python
from HNA.coupling import register

@register("my_measure", family="information")
def my_measure(x, y, fs, k=3):
    return value, {"detail": other}
```

**A feature.** The same pattern with `HNA.features.register_feature`. The
function takes `(x, fs, **params)` and returns a number or a dict of numbers.
`extract` then applies it to whole signals, windows and multi-channel Signals.

**A modality.** For an environmental file type, a describer that returns named
Signals.

```python
from HNA.signals import register_describer
from HNA.core import Signal

@register_describer("thermal", extensions=(".csv",))
def describe_thermal(path, **params):
    return {"temperature": Signal(values, fs, name="temperature", modality="thermal")}
```

For a biosignal, a cleaning function in `HNA.modalities` and a call to
`from_table` or `Signal(...)`. EMG, skin conductance or eye tracking need
nothing else to reach every feature and coupling method.

**A scene.** A render function with the shared arguments, registered with
`HNA.generation.scenes.register_scene`. The scene declares the prefixes of
its own score targets and the shared targets it supports, and `render_scene`
checks a score against both before rendering.

## Shared and scene-specific parameters

A score addresses a scene at two levels.

| Level | Targets | Units |
| --- | --- | --- |
| Shared | `light.intensity`, `motion.turbulence`, `wind.strength` | multiplier of the scene's own setting (1 leaves the preset as it is) |
| Shared, on the frame | `image.gain`, `image.warmth`, `image.contrast`, `image.saturation` | absolute, the same in every scene |
| Scene-specific | `fire.puff_hz`, `trees.freq_scale`, `components[1].amplitude_m`, `sky.cloud_cover`, ... | the scene's own units |

| Shared target | sea | fire | trees | water |
| --- | --- | --- | --- | --- |
| `light.intensity` | `sun.intensity` | `fire.brightness` | `sun.intensity` | `light.sun_intensity` |
| `motion.turbulence` | (none) | `fire.turbulence` | `wind.turbulence` | `water.steepness` |
| `wind.strength` | (use `sea.macros.wind_gusts`) | `fire.sway` | `wind.speed_ms` | `water.flow_ms` |

| Shared target | sky | grass | rain |
| --- | --- | --- | --- |
| `light.intensity` | `sun.intensity` | `sun.intensity` | `sky.intensity` |
| `motion.turbulence` | `clouds.evolution` | `wind.gustiness` | `rain.rate` |
| `wind.strength` | `clouds.wind_ms` | `wind.speed_ms` | `rain.slant_deg` |

A scene with several looks keeps them as presets of one scene. `water` has
ten (granite ripples, golden sand, pebble pool, slate film, blue rapids, murky
shallow, turquoise lagoon, forest stream, blue cove, moss brook). They share one renderer and one parameter set, so a score written
for one preset runs on the others. `fire` has eleven. Six use the natural flame
model (woodfire, hearth, log closeup, flame curtain, bonfire, glowing embers)
and five use drawn tongues (campfire, fireplace, candle, blue burner, spirit
bowl), plus the three `*_regular` presets with one clear puffing rhythm.
`trees` has eleven (single tree, grove, canopy closeup, leaf closeup, golden
canopy, birch grove, weeping willow, autumn maple, conifer stand, forest
interior, winter oak), built from species, crown, leaf and season parameters.
`sky` (cumulus, overcast breaking, sunset, cirrus, overhead closeup), `grass`
(meadow, wheat field, flower meadow, blades closeup, wheat ears closeup) and
`rain` (pond, puddle, downpour, dark streaks, window pane) have five each.

One score with shared targets runs on any scene that supports them, and a
score can mix both levels. A modulation that exists in one scene only, such
as the puffing of a flame, stays a scene-specific target.

**A surrogate.** A function `fn(x, rng, fs=None, **params)` with
`HNA.core.surrogates.register_surrogate`. `couple` then accepts its name.

**A paradigm.** A block kind in `HNA.experiment.runner`, and an entry in
`HNA.experiment.protocol.TAGS_OF` when the tagged frequencies follow from the
paradigm parameters. `Block.expected()` then tells the analysis which
frequencies, intermodulation terms and exponents the response should show.

## The validation loop

A generated stimulus carries its ground truth. `from_score(score)` returns the
driver of each track as a Signal, `describe(clip)` returns what the rendered
clip contains, and `load_session(recording)` returns the EEG with one `Trial`
per presentation. The three share one type, so the same `couple` and `extract`
calls compare driver with clip (did the render follow the score) and stimulus
with brain (did the response follow the stimulus).

## Limitations

- `HNA.experiment.runner` holds the session logic and the PsychoPy calls in
  one module. Its tests cover the tag table and a rehearsal with the
  simulated device. The drawing code runs only under PsychoPy.
- `sea`, `fire` and `trees` keep their own `synthesise` functions and
  parameter classes. `render_scene` shares the common arguments and the
  shared targets.
- A shared target sets the same relative change of the scene's parameter. The
  change it produces in the picture differs between scenes. For
  `light.intensity` at 1 ± 0.3, the mean pixel level moves by 31% in the
  campfire, 30% in the sea and 5% in the single tree, where the sun lights
  the leaves only. `image.gain` changes the frame by the same amount in every
  scene.
- The rendered scenes match filmed footage in part. `docs/scene_tuning.md`
  lists each measure. The water scene has no filmed comparison yet.
- The water scene draws ripples on a flat surface. Breaking water, splashes
  and bubbles under the surface are outside its model, and its foam is a
  drifting texture. A frame of 640 x 400 takes about half a second at
  standard quality.
- `couple` on sliding windows calls the method once per window. The family
  modules' own `windowed_*` functions filter the whole signal first and stay
  the faster choice for phase measures on long recordings.
- Regions are boxes, tiles and masks given by the user. The toolbox has no
  automatic separation by object or depth, and no reader for eye-tracking
  files. Sound is described on its mono mix.
- The sound track of a video is read through ffmpeg, which is an external
  program. Without it a video row holds the picture only.
