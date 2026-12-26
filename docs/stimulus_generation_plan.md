# Stimulus generation and natural-video characterisation, plan

Status on 2026-12-06.

**Decision (2026-12-06).** Build B (shared drivers, scores, channels and
validation) and C (natural-video corpus report) first, then fire and
trees. Stimuli play in a video player, in PsychoPy and later in a 3-D or
VR environment. Every property that carries an oscillation or a
complexity level (light, wind, waves, playback speed) is controllable, and
outputs look realistic.

**Built for v0.4.0.** Drivers (section 3), scores with per-frame CSV
export and sidecars, image and playback-speed channels for rendered and
filmed video, `validate_track`, sea macros (light, sun, wind gusts, wave
groups, camera sway), and `HNA.modalities.video.fingerprint` with a corpus
script. Region tagging (T1) and 1/f drivers (C1) work through the channels.
Still open are the realistic renderer, the PsychoPy runner, motion tagging
(T3), C2, C3, S1, S2, and the footage for the corpus.

## 1. Where things stand

Toolbox v0.3.0 (branch `toolbox`, tag `v0.3.0` on
`marestarellas/HumanNatureAttunement`) contains `HNA.generation.sea`, ported
from the May 2026 branch and adapted to `HNA.modalities.video`. The pilot
still pins v0.2.0, so its results stay as frozen.

Nine 40 s example clips were rendered and read back with the video
features (`scripts/generation/sea_examples.py`).

| Clip | Requested f_p (Hz) | Height-field peak (Hz) | Visual peak (Hz) | Visual / requested |
|---|---|---|---|---|
| fp_0.10 | 0.10 | 0.13 | 0.225 | 2.25 |
| fp_0.20 | 0.20 | 0.25 | 0.35 | 1.75 |
| fp_0.40 | 0.40 | 0.42 | 0.525 | 1.31 |
| calm_morning | 0.43 | 0.52 | 0.525 | 1.24 |
| light_swell | 0.25 | 0.28 | 0.35 | 1.40 |
| stormy | 0.10 | 0.13 | 0.225 | 2.24 |
| small_chop | 0.51 | 0.60 | 0.60 | 1.18 |
| swell 0.10 + chop 0.45 | two systems | | 0.675 | |
| chop pulsing in a 10 s cycle | 0.10 swell, 0.45 chop | | 0.50 | |

The brightness of water follows surface slope, and slope grows with wave
frequency squared at equal height. The visual peak therefore sits above the
requested `f_p`, most for slow seas, and a fourfold range of requested
frequency (0.10 to 0.40 Hz) gives a 2.3-fold range of visual frequency
(0.225 to 0.525 Hz). The ocean tile (200 m, 128 cells) also allows only a
discrete set of slow wave frequencies. In a swell with chop, the chop
dominates the pixel spectrum. In the v0.4.0 gallery a driven amplitude
(wave groups paced at 0.10 Hz) gives a motion-energy peak at 0.100 Hz,
21.8 dB above neighbouring frequencies (r = 0.95 with the driver).

## 2. Controllable parameters of the sea generator

`synthesise(out_mp4, f_p_hz=None, duration_s, fps, resolution, tier, wind,
components, water, sun, sky, camera, seed, grid_N, patch_L_m, out_wav,
audio_listener_xy, audio_sample_rate, mux_av)`.

**Wave field** (all tiers)

| Parameter | Effect |
|---|---|
| `f_p_hz` | Peak frequency of the height spectrum. Sets wind speed through U10 = 0.13 g / f_p. |
| `WindSpec.speed_U10`, `direction_deg` | Wind speed (used when `f_p_hz` is absent) and direction. |
| `WindSpec.depth_m` | Water depth in the dispersion relation. |
| `WindSpec.spreading` | Directional spread, `cosine_squared`, `mitsuyasu` or `donelan`. |
| `WaterSpec.choppiness` | Horizontal displacement (sharper crests). |
| `components=[WaveComponent(...)]` | Several wave systems, each with `f_p_hz` or `speed_U10`, `direction_deg`, `weight` or `amplitude_m` (significant height in metres), `spreading`. `mix_components` sets equal height, equal power or chosen power ratios. |
| `seed`, `grid_N`, `patch_L_m` | Random phases, grid resolution and tile size. The tile size sets the slowest available wave frequencies. |

**Look** (NumPy tier)

| Parameter | Effect |
|---|---|
| `WaterSpec.foam_coverage`, `foam_threshold`, `water_color` | Foam amount, where foam appears, deep-water colour. |
| `Sun.azimuth_deg`, `elevation_deg`, `color`, `intensity` | Sun glints and shading. |
| `Sky.horizon_color`, `zenith_color`, `turbidity` | Sky gradient and its reflection. |
| `Camera.height_m`, `pitch_deg`, `yaw_deg`, `fov_deg` | Viewpoint. |
| `duration_s`, `fps`, `resolution` | Output timing and size. |

**Changes over time.** Every field above, and each component's `weight`
or `amplitude_m`, accepts a keyframe `Schedule(t=[...], y=[...],
kind="linear" | "smoothstep" | ...)`. Examples are a sunset over 5 minutes,
a camera pan, or chop that rises and falls at a set rate.

**Audio.** `out_wav` writes a surf track synthesised from the same ocean
(breaking events follow the wave field), `audio_listener_xy` places the
listener, and `mux_av` joins it to the video with ffmpeg.

**Accepted but unused in the NumPy tier.** `WindSpec.fetch_km` (the ocean
uses a Phillips spectrum, fetch enters only JONSWAP), `Sky.model` other
than `horizon_zenith`, `Sky.hdri_path`, and the Blender-only camera optics
(`focal_mm`, `aperture_fstop`, `focus_distance_m`). The Blender tier writes
a script that uses them. The Taichi tier is a stub.

## 3. Design principle, scene × driver × channel

Each stimulus combines three independent choices.

- **Scene.** What is shown (sea, fire, trees, a flat field, real footage).
- **Driver.** The time series that carries the manipulated property, such as
  a sinusoid at f, several tagging tones, 1/f^β noise with a chosen
  exponent, a breathing-pacer waveform or a keyframe schedule.
- **Channel.** Where the driver acts, such as global luminance, the contrast
  of one region, wave amplitude, wind speed, flame heat release, branch
  forcing or playback speed.

Every render writes a JSON sidecar with all parameters, the seed, the
toolbox version and the driver sampled at the frame rate. Physiology can
then be coupled with the known driver as well as with the measured video
features, and the two analyses check each other. Every generator gets a
`validate_*` function with a strict criterion (target peak within a set
tolerance, and a set ratio of target-band power over neighbouring bands).

## 4. Building blocks and options

### 4.1 Sea, control of the visual rhythm

- **S1 Calibration inverse.** Measure the visual peak over a grid of `f_p`,
  camera heights and look settings, and invert the table so that a request
  names the visual frequency. Keeps the broadband natural spectrum.
- **S2 Exact-period swell.** A sum of long-crested (Gerstner) wave trains
  at exactly the requested frequencies, computed directly instead of on the
  FFT tile. The brightness then repeats at the wave period. Most precise,
  more regular than a natural sea.
- **S3 Wave groups.** A broadband sea whose amplitude envelope follows a
  driver, so sets of larger waves arrive at a chosen rate (0.05 to 0.3 Hz).
  Natural seas carry such groups, and the pulsing example already does
  this with a schedule.

### 4.2 Frequency tagging and SSVEP

- **T1 Luminance or contrast tagging.** Flicker at f on a flat field
  (reference SSVEP, 6 to 20 Hz) and on regions of a natural scene, for
  example sea at f1 and sky at f2. Region tags read out where attention
  goes, and intermodulation terms (f1 + f2) read out integration.
- **T2 Slow tagging for body rhythms.** Drivers at 0.1 Hz, the resonance
  frequency of the cardiovascular system in paced breathing (Lehrer and
  Vaschillo), and at 0.15 to 0.3 Hz (breathing range), applied to wave
  amplitude or luminance. Visual breathing pacers give the known-effect
  reference.
- **T3 Motion tagging (SSMVEP).** Motion that oscillates at f, such as wave
  phase speed or a slow radial expansion, in place of luminance flicker. It
  evokes a steady-state response with less visible flicker.

Constraints for T1 and T3.
- A square-wave tag needs an integer number of frames per cycle, so a 60 Hz
  display gives 6, 7.5, 10, 12, 15 and 20 Hz. Sampled sinusoidal modulation
  reaches other frequencies, best on 120 or 144 Hz displays.
- A 30 fps file carries frequencies up to 15 Hz. H.264 compression smooths
  flicker, so tagged stimuli are drawn at presentation time (PsychoPy) or
  stored losslessly, with a photodiode patch to verify timing.
- Participants are screened for photosensitivity, and full-field
  high-contrast flicker avoids the most provocative range near 15 to 20 Hz.

### 4.3 Complexity matching (1/f)

- **C1 1/f^β drivers.** Noise with spectral exponent β (0 white, 1 pink,
  2 brown, or a sweep) at equal mean and variance, on any channel. The
  known-effect reference is synchronisation to fractal metronomes, where
  the scaling of tapping intervals follows that of the metronome (Stephen
  et al. 2008, Marmelat and Delignières 2012). The toolbox complexity
  family (exponent matching, alpha-trace coupling) measures it directly.
- **C2 Spatiotemporal 1/f fields.** Dynamic noise textures with separate
  spatial and temporal exponents, the standard vision-science stimulus for
  scale-free structure.
- **C3 Phase-scrambled natural video.** Each clip keeps its spatiotemporal
  amplitude spectrum and loses its phase structure (3-D FFT, or IAAFT to
  also keep the intensity distribution). Same 1/f statistics without waves,
  flames or leaves, which separates scene content from spectral
  statistics.

### 4.4 Fire

- **F1 Procedural flame (NumPy).** Domain-warped noise advected upward,
  a blackbody colour map, and a flicker rate set by the puffing law of
  buoyant flames, f ≈ 1.5 / √D Hz with D the fire base diameter in metres
  (Cetegen and Ahmed 1993). D = 0.5 m gives 2.1 Hz and D = 1 m gives 1.5 Hz.
  The law plays the role that the wind-speed law plays for the sea. Slower
  drivers (gusts, log collapse) act on heat release.
- **F2 Buoyant fluid solver.** Stable fluids with temperature and buoyancy
  (Stam 1999), on the GPU with Taichi. Puffing emerges from the physics,
  and the controls are heat release, base size and wind.
- **F3 Blender Mantaflow script.** Photoreal fire with the F2 parameters,
  emitted like the sea's Blender tier. Long renders.

Fire audio is crackle (clicks with a driver-controlled rate) plus a
broadband roar envelope. The puffing law predicts a dominant fire rhythm of
1 to 3 Hz, in the cardiac and delta range, where the sea's rhythm falls in
the breathing range. The corpus report (4.6) tests this.

### 4.5 Trees in wind

- **W1 Procedural tree.** A branch hierarchy (L-system or space
  colonisation), each branch a damped oscillator whose natural frequency
  follows its length and stiffness, driven by wind with a Kaimal turbulence
  spectrum (f^-5/3 in the inertial range) and a gust envelope. Leaves
  flutter at a few hertz. Trunks of mature trees sway near 0.1 to 1 Hz.
  Turbulent wind gives this scene a 1/f-type drive and a sway rhythm in the
  breathing range.
- **W2 Blender tree.** The sapling add-on with a wind force field,
  photoreal.
- **W3 Real footage with motion processing.** Phase-based video motion
  processing (Wadhwa et al. 2013) amplifies, attenuates or retimes motion
  in a chosen temporal band of real footage. It applies equally to sea and
  fire clips and keeps the natural look. The control is limited to bands
  already present in the footage.

### 4.6 Report on natural videos

**Corpus.** Sea (four clips available), fire (campfire, fireplace,
candle), trees (single tree, canopy, grass), flowing water (stream,
waterfall), rain, snowfall, and urban controls (traffic, crowd), plus the
synthetic clips. Each clip is shot on a tripod without cuts or zoom, at
least 3 minutes long, at 30 or 60 fps, with its original audio. The source
and licence of each clip are logged (own recordings, or CC0 libraries).

**Measures, grouped by the rhythm each can drive.**
- Breathing band (0.1 to 0.5 Hz): peak frequency, peak width, band-power
  fraction, stability of the peak over 30 s windows.
- Cardiac and HRV bands: power in 0.04 to 0.15 Hz, 0.15 to 0.4 Hz and
  0.8 to 2 Hz.
- EEG range: luminance and motion power from 1 Hz to the Nyquist frequency
  of the clip.
- Complexity: temporal spectral exponent β of luminance, motion energy and
  pixel signals, DFA α, multiscale entropy, spatial 1/f slope and fractal
  dimension.
- Motion: optical-flow magnitude, direction entropy, dominant DMD modes.
- Audio–video congruence: coupling between each clip's audio envelope and
  its video features.

**Output.** One fingerprint per clip, a comparison across categories, and a
table that links each property to the physiological rhythm it could drive
and to the generator parameter that reproduces it. Synthetic clips sit in
the same feature space, so each generator can be tuned to land on the
values measured in nature.

## 5. Shared infrastructure

- `HNA.generation.drivers`: sinusoid, tone sets, 1/f^β noise, pacer
  waveforms, schedules.
- `HNA.generation.channels`: luminance, regional contrast, playback speed,
  and the scene-specific hooks (wave amplitude, wind, heat release).
- Sidecar writer and strict validator, shared by all scenes.
- Encoding presets: H.264 at high bitrate for slow stimuli, lossless (FFV1)
  or runtime drawing for tagged stimuli.
- Optional presentation runner (PsychoPy) with photodiode patch and LSL
  markers.

## 6. Roadmap

| Phase | Toolbox version | Content |
|---|---|---|
| 0 | v0.3.0 (done) | Sea generator port, gallery, measured ratios |
| 1 | v0.4.0 | Drivers, channels, sidecar, strict validation, sea S1 to S3 |
| 2 | v0.5.0 | Tagging and SSVEP (T1 to T3), 1/f stimuli (C1 to C3) on flat fields, sea and real footage |
| 3 | v0.6.0 | Fire (F1, then F3) |
| 4 | v0.7.0 | Trees (W1 or W3) |
| From now | separate | Natural-video corpus and report. Its measured ranges set the targets of phases 2 to 4. |

Each phase ships with tests, a `validate_*` function, a gallery script and a
method note in `reports/`.

## Limitations

- The NumPy tier is stylised. It renders no whitecaps or spray, and the
  `stormy` preset reads as a calm grey sea.
- The frame rate of a file caps the temporal frequencies it carries, and
  tagging above 15 Hz needs 60 fps or presentation-time drawing.
- `validate_clip` currently passes a target that holds 5% of band power,
  which accepts clips whose visual peak lies far from the request.
- 40 s clips resolve frequency in steps of 0.025 Hz. Stimuli aimed at 0.1 Hz
  need clips of 2 to 3 minutes for a stable estimate.
