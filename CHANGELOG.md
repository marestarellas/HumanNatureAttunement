# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the toolbox is in 0.x, a minor
version may remove or rename public names, and every such change is listed
here with its replacement.

## v0.4.0 (2026-12)

v0.4.0 adds drivers and scores, which move any stimulus parameter along a
chosen time series, and a fingerprint of the coupling-relevant properties
of a video.

Added:
- `HNA.generation.drivers`: `Sine`, `Square`, `Tones`, `Chirp`, `Pacer`,
  `PowerLawNoise` (1/f^beta with a set exponent), `WindTurbulence`
  (Kaimal gust spectrum), `Keyframes`, `Recorded`, and the combinators
  `Sum`, `Product`, `Affine`, `Clip`, `Delay` (also `+`, `-`, `*`). Drivers
  serialise to dicts and rebuild exactly. `ssvep_frequencies` and
  `is_frame_locked` give frame-exact flicker frequencies.
- `HNA.generation.score`: `Track` (driver to parameter) and `Score` (the
  tracks of one stimulus), with per-frame CSV export for engines and
  presentation software, aliasing and clipping checks, and JSON sidecars
  written next to every render.
- `HNA.generation.channels`: image tracks (`gain` and `warmth` in linear
  light, `contrast`, `saturation`), for the whole frame or a masked region,
  and the playback-speed track `time.speed`. `modulate_video` applies a
  score to filmed footage. `FrameModulator.apply` transforms one frame, for
  presentation loops.
- `HNA.generation.validate`: `validate_track` reads a clip back and checks
  correlation with the driver, spectral peaks at the driver frequencies and
  the 1/f exponent.
- `HNA.generation.video_io`: ffmpeg writer with all-intra H.264 (stimuli),
  lossless H.264, FFV1 and preview presets.
- `HNA.generation.sea`: `synthesise(score=..., regions=..., codec=...)`
  binds tracks to light, foam, camera and wave-component heights, and
  `sea.macros` builds tracks for light, sun, wind gusts, wave groups and
  camera sway.
- `HNA.modalities.video.fingerprint`: relative power of light and motion
  signals in physiological bands, the breathing-band peak and its
  stability, 1/f exponent, DFA, entropy, and spatial and motion
  descriptors, per clip. `codec_peaks_hz` lists narrow frame-difference
  peaks at fps/n, which flag compression rhythms in filmed footage.
- Scripts `scripts/generation/driver_examples.py` (gallery with validation)
  and `scripts/corpus/fingerprint_corpus.py` (fingerprints of a clip set,
  compared by category).
- `HNA.generation.fire`: synthetic fire videos (presets `campfire`,
  `fireplace`, `candle`). The flames puff at 1.5 / sqrt(D) Hz for a fuel bed
  of diameter D (Cetegen and Ahmed 1993), with jitter that gives the
  luminance spectrum a peak of finite width. Intensity, height, lean,
  turbulence, puffing frequency and depth, colour temperature and sparks
  can follow tracks (`fire.<field>`), and the fire light reaches the floor,
  walls and logs frame by frame. `fire.macros` builds tracks for a breathing
  glow, wind gusts and 1/f flicker.
- `scripts/generation/fire_examples.py`: natural and driven fire clips,
  validated, with their puffing frequencies and fingerprints.
- `HNA.generation.trees`: trees moving in wind (presets `single_tree`,
  `grove`, `canopy_closeup`). Each branch is a damped oscillator driven by
  the wind force, so the crown sways at the trunk's natural frequency on
  top of the gust spectrum. Kaimal gusts cross the scene at the wind speed.
  Scores move `wind.speed_ms`, `wind.gust_ms`, `wind.turbulence`,
  `wind.direction_deg`, `trees.freq_scale`, `trees.sway_gain`,
  `leaves.flutter`, `sun.intensity` and the clouds, and image tracks act on
  the regions `trees`, `sky` and `ground`. `trees.macros` gives
  `wind_gusts`, `breathing_sway`, `gust_complexity` and `sunlight`.
- `scripts/generation/tree_examples.py`: natural and driven tree clips,
  read-back checks, fingerprints and a gallery.
- `HNA.generation.tagging`: standard steady-state and frequency-tagging
  paradigms (`Flicker`, `Checkerboard` pattern reversal, `MultiTarget`
  with joint frequency-phase coding and the 40-target layout of the SSVEP
  benchmark, `Hemifield`, `Intermodulation`, `RadialMotion`, `Oddball` fast
  periodic stimulation). Sine tags are sampled at the refresh rate, on/off
  tags are checked for frame locking, and `linear=True` pre-corrects for
  the sRGB display curve. `render` writes lossless video with a JSON
  sidecar and `validate` finds every tag in its region of the video.
- `scripts/presentation/psychopy_tagging.py` draws the same paradigms live
  in PsychoPy from their JSON, frame-locked, with optional LSL markers and
  a timing log.
- `scripts/generation/sea_views.py` renders the sea from eye level, a
  cliff, a drone, straight down, toward a low sun and in a storm, and
  `scripts/generation/tagging_examples.py` renders and checks every
  tagging paradigm.

Changed:
- Sea renderer: the direct-light part of the water and foam shading scales
  with `Sun.intensity` (before, only glints and the sun disc did). Clips
  with intensity 1 are unchanged. The presets `calm_morning` (1.1) and
  `stormy` (0.6) render slightly brighter and darker water.
- Sea renderer: slope and foam are read from an image pyramid of the wave
  field, at the level matched to each pixel's footprint on the water, and the
  slope variance filtered out widens the sun highlight
  (`synthesise(lod=True)`, the default). Distant water shows a smooth
  surface and a glitter path, where point sampling showed white speckle.
  `lod=False` reproduces the v0.3.0 sampling.
- `synthesise` writes all-intra H.264 by default (`codec="h264"`, every
  frame a keyframe), and falls back to OpenCV `mp4v` without ffmpeg. The
  v0.3.0 default, `mp4v`, encodes a keyframe every 12 frames, and its
  frame-difference energy pulses at fps/12 and harmonics (1.25 Hz and up
  at 15 fps). Default x264 settings would pulse at 0.12 Hz at 30 fps (a
  keyframe every 250 frames), so `h264_gop` is meant for previews only.
- `HNA.modalities.video.extract_timestack`: `dominant_freq_hz` is NaN when
  the largest in-band value sits on a band edge. With the 8 s Welch window
  (0.125 Hz resolution, now the `window_s` parameter) and the 0.05 Hz lower
  bound, the lowest in-band bin is 0.125 Hz, and any spectrum that falls
  with frequency returned 0.125 Hz as its dominant frequency. Clips with a
  resolved interior peak give the same value as before.

## v0.3.0 (2026-12)

v0.3.0 adds stimulus generation. Every function present in v0.2.0 gives the
same numerical results.

Added:
- `HNA.generation.sea`, synthetic sea videos with set wave properties. An FFT
  ocean (Tessendorf, Phillips spectrum) takes a peak frequency `f_p_hz` or a
  wind speed, several wave systems (`WaveComponent`, `mix_components`), and
  keyframe `Schedule`s that move any look or wave parameter over time. The
  NumPy renderer writes MP4 (needs the `video` extra), `render_blender`
  writes a Blender script for photoreal renders, and `audio` writes a paired
  surf track. `validate_clip` reads a clip back with `HNA.modalities.video`.
- `scripts/generation/synthesise_ocean.py` (command line) and
  `scripts/generation/sea_examples.py` (a gallery of clips with their
  measured frequencies).
- `reports/wave_synthesis/`, the method note with its figures.
- Tests for the generator (seed reproducibility, the `f_p`/wind-speed
  mapping, a render read back with the video features).

Known behaviour:
- `f_p_hz` sets the peak of the height spectrum. The brightness of the
  rendered water follows surface slope, which weights faster waves, so the
  peak of the pixel spectrum lies above `f_p_hz`, at 2.25 times `f_p_hz` for
  0.10 Hz, 1.75 times for 0.20 Hz and 1.3 times for 0.40 Hz (40 s clips,
  `sea_examples.py`).

## v0.2.0 (2026-12)

v0.2.0 removes the code tied to the pilot study. Every remaining function
gives the same numerical results as in v0.1.0.

Removed (moved to the pilot package `hna_pilot`):
- `HNA.utils` and all its functions (`load_data`, `align_by_first_triggers`,
  `find_last_high_indices`, `annotate_conditions`, `parse_mmss`,
  `get_sync_seconds_for_subject`, `load_audio_for_subject`,
  `get_condition_segments`, `extract_condition_data`). They read the pilot
  recorder's file layout, trigger channels and RS1/condition/RS2 protocol.
- `HNA.viz.CONDITION_COLORS` and `HNA.viz.CONDITION_ORDER` (the pilot's
  condition palette). `HNA.viz.MODALITY_COLORS` stays.

Changed:
- `HNA.coupling.plot_signal_alignment_validation`: the default `env_label`
  is now `"envelope"` (was the pilot column name `"env_swell_0p2"`).
- `scikit-learn` is a declared dependency (it was already required by the
  mutual-information estimators).
- `HNA.__version__` reports the installed version.

Added:
- `tests/` smoke tests (module imports, core estimators, and a check that
  toolbox code holds no study-specific names). Run with `uv run pytest`.

## v0.1.0

State of the toolbox used for the pilot preliminary and BIAL reports
(tag `pilot-v1.0`, same commit as `v0.1.0`).
