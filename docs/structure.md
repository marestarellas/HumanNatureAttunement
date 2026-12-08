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
| `HNA.core` | Shared contracts | `Signal`, `align`, `sliding`, `psd`, `spectral_exponent`, `peak_snr`, `tag_snr` |
| `HNA.signals` | Any modality as Signals | `describe`, `from_score`, `physio.from_table` |
| `HNA.features` | One signal to numbers | `extract`, `list_features`, `register_feature` |
| `HNA.coupling` | Two signals to a coupling value | `couple`, `couple_all`, `list_methods`, `register` |
| `HNA.generation` | Stimuli with set properties | `Score`, drivers, `scenes.render_scene`, `tagging`, `battery` |
| `HNA.experiment` | Protocol to results table | `Protocol`, `load_session`, `tag_table`, `trial_table` |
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
the score targets it accepts, and `render_scene` checks a score against them
before rendering.

**A paradigm.** A block kind in the session runner, and an entry in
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

- The session runner (`scripts/presentation/tagging_session.py`) stays a
  script, because it runs under the PsychoPy interpreter. It reads the same
  protocol file as `HNA.experiment.Protocol`.
- `sea`, `fire` and `trees` keep their own `synthesise` functions and
  parameter classes. `render_scene` wraps them and shares only the common
  arguments.
- `couple` on sliding windows calls the method once per window. The family
  modules' own `windowed_*` functions filter the whole signal first and stay
  the faster choice for phase measures on long recordings.
- Audio description offers envelope bands only. Video description offers
  light, motion, texture and modal signals.
