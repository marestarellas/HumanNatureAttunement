# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the toolbox is in 0.x, a minor
version may remove or rename public names, and every such change is listed
here with its replacement.

## v0.14.0 (2026-12)

v0.14.0 brings the stimulus pieces of the recording experiments into the
toolbox. The experiments themselves (designs, protocols, session scripts)
moved to the HNA-Experiments repository, which pins this release.

Removed:
- `experiments/` and the experiment reports, now in HNA-Experiments.

Added:
- `HNA.generation.naturalistic`: frequency tags and 1/f drives inside
  rendered or filmed scenes. `onef_drive` (1/f^x series with a band and
  notches around the tag set), `cosine_tag`, `ImageTagger` (light, glints,
  shimmer, flutter and pulse tags carried by the scene's own light and
  detail), `noise_texture` and `DriftingTexture` (a non-natural control),
  `source_time` and `FlowRetimer` (speed drives by optical-flow
  interpolation), `SpatialSlope` and `ClipWriter` (all-intra H.264).
  Built from these pieces, the visual and short-series builds reproduce
  their delivered stimuli frame for frame.
- `HNA.generation.validate`: `tag_snr` (amplitude at the tag over the
  neighbouring bins, optionally on a window of whole cycles),
  `drive_transfer` (coherence with a drive and the exponent of the
  drive-locked part) and `frame_measures` (per-frame luminance, fine detail
  and mean-normalised frame change of a clip).
- `HNA.generation.blender3d.looks`: close-up Poly Haven looks (tree seen
  from below, canopy, sun flecks, meadow) with per-frame wind and light,
  rendered by Blender. `POLYHAVEN_DIR` points to the assets.

## v0.13.0 (2026-12)

v0.13.0 adds mouse ratings to the runner, a 3D plant scene rendered by
Blender, and a wind soundscape.

Added:
- Runner field `rate`: after each trial, a list of `{key, question, low,
  high}` items answered on mouse sliders from 0 to 100 and confirmed with
  space. Each answer is sent as a `rating` marker with its response time.
- Scene `plants3d` (`HNA.generation.blender3d`): birches and a meadow in
  3D, moved by the toolbox's wind physics and rendered by Blender (presets
  `birch_grove` and `meadow`). The Blender side lives in `blender_job.py`.
- `HNA.generation.soundscape`: wind, leaf rustle and grass swish whose
  loudness follows the wind series of the video frame by frame.
- Flicker targets accept `am` (a slow envelope on the flicker depth at
  fixed mean luminance).

Changed:
- The ladder's slow tier runs from 0.1 to 4 Hz (2 and 4 Hz added, 30 s
  each), and its EEG SNR is taken on detrended data.
- `tagging_session.py` makes the process DPI-aware on Windows, so display
  scaling does not resample the window.

## v0.12.0 (2026-12)

v0.12.0 adds the frequency ladder.

Added:
- The frequency ladder (`docs/frequency_ladder.md`): the same frequencies in
  controlled and natural stimuli, for light and for motion. A fast tier of
  steady-state tags from 3 to 30 Hz (40 Hz on a 120 Hz display) and a slow
  tier from 0.1 to 1 Hz driven through the scene physics, with an optional
  paced-breathing version. `HNA.experiment.ladder` (design and clips),
  `ladder_analysis` (tag SNR, slow envelope modulation), `ladder_sim`
  (simulated recording of any runner protocol). Scripts `make_ladder.py`
  and `ladder_report.py`.
- Runner kinds `clip` (a video file read frame by frame, with the light or
  contrast overlay of `frames`) and `drift` (a 1/f texture whose drift
  speed carries the tag). Protocol fields `intro`, `break_every`,
  `break_text`, and `prompt: false` for blocks that start without a key.
  `--pace` times frames by the clock for rehearsals on a display without a
  fixed refresh rate.
- `HNA.experiment.gl_frames`: frames written straight into a PsychoPy
  texture.

Fixed:
- The `frames` kind of the runner (battery blocks `hft`, `scenes`,
  `onef_scenes`) set each frame through `ImageStim.image`. In a readback
  test that path showed a frame at a mean pixel value of 20 for a source of
  49, and took about 10 ms per frame. Frames now go straight into the
  texture and read back within 1 pixel value of the source.

## v0.11.0 (2026-12)

v0.11.0 adds the spectral-exponent tracking experiment, three scenes and
eight tree presets.

Added:
- The spectral-exponent tracking task of Waschke et al. (2021) for the
  Core-8, with rendered scenes that carry the same 1/f series
  (`docs/onef_experiment.md`). `HNA.experiment.onef` holds the design and
  what each trial presents, `onef_stimuli` the clips, `onef_runner` the
  PsychoPy session with an adaptive target, `onef_analysis` the single-trial
  EEG exponents with tracking, attention and group models, and `onef_sim` a
  simulated recording with a known link to the stimulus. Scripts:
  `make_onef.py`, `onef_session.py`, `onef_report.py`, `simulate_onef.py`.
- `simulate_unicorn.py --onef-bank` answers the trials of the task in a live
  rehearsal.
- Scene `sky`: a cloud layer that drifts and renews, with the sun behind it
  (presets `cumulus`, `overcast_breaking`, `sunset`, `cirrus`,
  `overhead_closeup`).
- Scene `grass`: gust waves over a field and single blades as damped
  oscillators (presets `meadow`, `wheat_field`, `flower_meadow`,
  `blades_closeup`, `wheat_ears_closeup`).
- Scene `rain`: rings on a simulated water surface, falling streaks and drops
  on glass (presets `pond`, `puddle`, `downpour`, `dark_streaks`,
  `window_pane`).
- Tree presets `leaf_closeup`, `golden_canopy`, `birch_grove`,
  `weeping_willow`, `autumn_maple`, `conifer_stand`, `forest_interior` and
  `winter_oak`, with `TreeShape` fields for habit, crown shape, leaf shape and
  hang, willow strands and conifer whorls, `species()`, leaf palettes, bark
  colours, falling leaves, mist, snowfall and sun warmth. The three earlier
  presets render the same frames as before.

## v0.10.0 (2026-12)

v0.10.0 widens the fire scene.

Added:
- `Flame.model`: `"tongues"` (default, the drawn flame of earlier versions) or
  `"advected"`, where the fuel bed feeds heat into a field carried upward by a
  buoyant, turbulent flow while it burns out. The flames curl, tear and shed
  pockets. The field keeps its state between frames, so frames are rendered
  in order. Both models take the same fields and scores.
- `Flame.palette`: the colour of the flame by fuel, `wood` (default), `gas`
  (blue), `spirit` (pale blue-violet), `copper` (green) or `ember` (red).
- `Flame.detail`: dark streaks that rise inside the flame body, from 0
  (smooth, default) to 1. A close view of the flames needs it.
- `FireScene(kind="bare")`: a dark floor and an optional burner disc, for a
  flame shown on its own.
- Natural presets on the advected model: `woodfire` (campfire), `hearth`
  (fireplace), `log_closeup`, `flame_curtain` (the frame filled with flames),
  `bonfire` and `glowing_embers`.
- Presets `blue_burner` and `spirit_bowl` on drawn tongues.
- A flame whose base lies below the frame is rendered from its off-screen
  base (advected model).

Changed:
- `spectral_peaks` tests peaks against a floor that follows the spectrum
  where it lies above the fitted 1/f line (`floor_kind="local"`, the
  default). `floor_kind="fit"` gives the earlier test. `aperiodic` also
  returns `misfit_db`, the spread of the spectrum around the line.

Fixed:
- The fire textures came round again every few seconds (7.3 s for the
  campfire), which put a line at 0.137 Hz and its harmonics into every fire
  clip. The textures now scroll without repeating. Existing presets keep
  their settings, and their frames differ from v0.9.0.

## v0.9.0 (2026-12)

v0.9.0 adds rhythm retrieval as swappable parts, and four water presets.

Added:
- `HNA.core.rhythm`: `spectrum` (methods `periodogram`, `welch`,
  `multitaper`, more through `register_spectrum`), `aperiodic` (methods
  `linear`, `robust`, `fooof`, more through `register_aperiodic`),
  `spectral_peaks` (peaks above the 1/f part, tested against chi-square
  noise), `sine_fit` (amplitude and phase at exact frequencies), `relation`
  (names a harmonic, a sum or a difference of the asked frequencies) and
  `retrieve`, which runs them together on one time course.
- `HNA.signals.rhythm`: `rhythms` for one Signal, `rhythm_table` for every
  measure of a file with one row each, `region_agreement` for the whole frame
  of a video against the tiles of a grid, and `VIDEO_FAMILIES`, which groups
  the video measures into light, colour, texture, motion energy, flow and
  pattern.
- `profile`, the video fingerprint and `fingerprint_regions` gain the keys
  `beta_floor`, `floor_r2`, `n_peaks`, `peak1_hz` to `peak3_db`, and
  `at_<hz>.*` for frequencies passed as `asked`. Existing keys keep their
  values.
- Water presets `turquoise_lagoon`, `forest_stream`, `blue_cove` and
  `moss_brook`.
- `docs/rhythm_retrieval.md`.

## v0.8.0 (2026-12)

v0.8.0 adds a fourth scene, clear shallow water seen from above.

Added:
- `HNA.generation.water`: a stream bed, shore or rock pool rendered from four
  optical effects on a moving surface. The bottom is refracted through the
  surface, sunlight is focused into caustics on the bed, the surface mirrors
  sky, clouds and foliage, and the water veils the bottom with depth.
- One scene with six presets, each a set of `Water`, `Light` and `Bottom`
  values: `granite_ripples`, `golden_sand`, `pebble_pool`, `slate_film`,
  `blue_rapids` and `murky_shallow`. `render_scene("water", out,
  preset=...)` renders them, and the shared targets `light.intensity`,
  `motion.turbulence` and `wind.strength` map to the sun, the ripple
  steepness and the current.
- Surface layers: ripples (travelling and standing), long undulations
  (`swell`), fine capillary trains (`micro`), calm and rough zones that drift
  with the current (`patchiness`), bending of the pattern around the stones
  (`warp`), and foam born on steep water (`foam`).
- Motion controls: `tempo` (speed of the waves relative to free ripples of
  that size) and `drift` (share of the current speed at which the ripple
  pattern travels). Free centimetre ripples move near 8 Hz, which a 30 frames
  per second clip shows as flicker, so the default tempo is 0.15.
- Bed: procedural pebbles, granite, sand or slate, or a picture of a real bed
  (`Bottom.image`), with relief and a bank that rises out of the water.
- Score targets `water.<field>` and `light.<field>` for depth, clarity,
  steepness, current, tempo, layers, foam, sun, sky, caustics, reflection,
  foliage, clouds, glints and exposure.
- `quality` of `"draft"`, `"standard"` or `"fine"` (supersampling 1, 1.5, 2).

## v0.7.0 (2026-12)

v0.7.0 retunes the fire and tree scenes against filmed footage and makes the
sea's sky light follow the sun. `docs/scene_tuning.md` gives the measures.

Changed (default look of rendered clips):
- Fire presets `campfire`, `fireplace` and `candle` have a weaker and less
  regular puffing wave and a broadband flicker. The earlier settings are the
  presets `campfire_regular`, `fireplace_regular` and `candle_regular`.
- Tree presets `single_tree` and `grove` have gustier wind (turbulence 0.7),
  slower twigs (3 Hz) and lighter leaf flutter (0.2). The earlier settings
  are `single_tree_fluttering` and `grove_fluttering`. `canopy_closeup` is
  unchanged. Tree presets now carry their `Leaves` and `Dynamics`.
- In the sea, a score track on `sun.intensity` (or the shared
  `light.intensity`) scales the sky light with the sun. A 1 ± 0.3 track then
  moves the mean pixel level by 30%, against 1.3% before. Clips without such
  a track render as before. `Sky.sun_ref` sets the behaviour by hand.
- The sea drops the shared target `motion.turbulence`. Its mapping to
  `water.choppiness` changed the picture by 0.06 grey levels out of 255.

Added:
- `Flame.flicker`: broadband 1/f fluctuation of tongue height and emitted
  light up to 14 Hz. It is a score target (`fire.flicker`).
- `HNA.generation.reference`: `FILMED` (medians and quartiles of fingerprint
  measures over 30 filmed clips in five families), `compare_to_filmed(clip,
  family)` and `distance_to_filmed`.

## v0.6.0 (2026-12)

v0.6.0 completes the description of environmental files, adds null models
for tagged responses and moves the session runner into the package. Every
public name of v0.5.0 keeps its import path, signature and output, except the
default output of `describe` on a sound file, which gains nine descriptor
Signals beside the envelope bands. The modules a v0.2.0 analysis imports stay
as they were in v0.5.0.

Added:
- `HNA.signals.audio.audio_descriptors`: frame-wise loudness, spectral
  centroid, bandwidth, flatness, flux, spectral slope and the level in three
  carrier ranges, at 50 frames per second. `describe` on a sound file returns
  them with the envelope bands (`envelopes=False` or `descriptors=False`
  selects one set). `read_audio` reads the sound track of a video through
  ffmpeg.
- `HNA.signals.profile(sig)`: relative power per physiological band,
  breathing-band peak (frequency, width, height, stability), 1/f exponent and
  three complexity measures of any slow Signal.
- `HNA.signals.fingerprint(path)`: the summary row of a file. A video row
  holds `HNA.modalities.video.fingerprint` and, when the file has a sound
  track, the sound's row under `audio.` keys. `register_fingerprint` adds a
  modality. A sound below -90 dB RMS gives `silent=True` and no other
  measure, and a file with no sound stream gives `has_audio=False`.
- `HNA.signals.describe_folder(source, out=...)`: one row per file of a
  folder, a list or a CSV manifest, in parallel when asked, with failed files
  kept as rows that carry the error. Script
  `scripts/corpus/describe_folder.py`.
- `HNA.modalities.video.regions.region_signals`: luminance, contrast,
  saturation, motion energy and optical-flow speed per region of the frame.
  Regions are a grid (`grid=(rows, cols)`), square tiles of a set size
  (`patch_frac` of the frame height, or `patch_px`), or named boxes and
  masks. A region can also be one box per frame, for a window that moves.
  `describe(video, grid=...)` returns them as multi-channel Signals
  (`region.luminance`, ...), `fingerprint_regions` gives one row per region,
  and `describe_folder(..., by_region={...})` does so for a folder.
- Shared scene targets in `HNA.generation.scenes`: `light.intensity`,
  `motion.turbulence` and `wind.strength` address the same property in every
  scene that has it, as a multiplier of the scene's own setting.
  `scene_info(name).shared` lists the mapping, `resolve_score` shows the
  translated score, and every scene-specific target stays available.
  `register_scene` takes `shared` and `defaults` for a new scene.
- `HNA.core.rhythm`: `BANDS`, `band_profile`, `band_peak`, `peak_stability`
  and `welch_spectrum`, shared by `profile` and the video fingerprint.
- `HNA.core.surrogates`: surrogate generators by name (`phase_shuffle`,
  `time_shift`, `block_shuffle`, `frequency_shift`), `make_surrogate`,
  `register_surrogate` and `surrogate_null`. `couple(..., surrogate=name,
  surrogate_params={...})` accepts all of them. `frequency_shift` is the null
  for a tagged or narrow-band response. In the test case (10 Hz response, 40
  s, band of 1 Hz) the phase-locking value is 0.97, its null mean is 0.96
  under `phase_shuffle` and 0.07 under `frequency_shift`, and
  `frequency_shift` gives 5% false positives on noise at the 0.05 level.
- `HNA.experiment.runner` (the session runner) and
  `HNA.experiment.paradigm_draw` (live drawing of the tagging paradigms).
  `python -m HNA.experiment.runner protocol.json` runs a session where the
  toolbox is installed.

Changed:
- `scripts/presentation/tagging_session.py` and `psychopy_tagging.py` are
  launchers that add `src` to the path and call the modules above. Their
  command lines are unchanged.
- The runner takes the tagged frequencies of a paradigm from
  `HNA.experiment.protocol.TAGS_OF`, the table the analysis reads.
- `couple` draws its surrogates through `HNA.core.surrogates`. Results for
  `phase_shuffle` and `time_shift` equal those of v0.5.0 at the same seed.

## v0.5.0 (2026-12)

v0.5.0 gives the toolbox shared contracts: one signal object, one entry point
for coupling methods, one for features, one for scenes, and a package that
goes from a session protocol to a table of results. It also adds the
recording chain for the Unicorn BCI Core-8 and the frequency-tagging battery.
`docs/structure.md` describes the layout and how to add a method, a feature,
a modality, a scene or a paradigm.

Every public name of v0.4.0 keeps its import path, signature and output. The
modules a v0.2.0 analysis imports (`coupling`, `features`, `modalities`,
`dsp`, `surrogates`, `stats`, `viz`) differ from v0.2.0 by the new exports of
`HNA.coupling` and `HNA.features` only.

Added:
- `HNA.core`: `Signal` (samples of one or several channels with sampling
  rate, start time, channel names, modality and events), `align` and
  `as_pair` (two signals on one grid), `sliding` (one windowing loop), and
  `HNA.core.spectral` (`psd`, `band_power`, `spectral_exponent`, `peak_snr`,
  `tag_snr`).
- `HNA.coupling.couple`, `couple_all`, `list_methods`, `register`, `to_frame`
  and `CouplingResult`. 16 methods of the four families are registered. Each
  runs on whole signals or sliding windows, with or without a surrogate test,
  on arrays or on Signals of different rates.
- `HNA.features.extract`, `list_features` and `register_feature`. 13 features
  are registered. `extract` returns a dict for one signal and a table for
  windows or several channels.
- `HNA.signals`: `describe(file)` returns the named Signals of a sound or
  video file, `from_score` the drivers of a generated stimulus,
  `physio.from_table` the columns of a recording table. `register_describer`
  adds a modality.
- `HNA.generation.scenes`: `render_scene("sea" | "fire" | "trees", out, ...)`
  with shared arguments and a shared `SceneResult`, and `register_scene`.
- `HNA.experiment`: `Protocol` and `Block` (the session file, its checks and
  the expected result of each block), `load_session` (a recording as an EEG
  Signal and one `Trial` per presentation), `tag_table` and `trial_table`
  (signal-to-noise ratio at each expected frequency, spectral exponent).
- `HNA.acquisition.sync`: sample times from the packet counter of the Unicorn
  BCI Core-8, flip-time reports, tag phase and photodiode lag
  (`docs/recording_gtec.md`).
- `HNA.generation.battery` and `scripts/acquisition/make_battery.py`: a
  21-minute battery from SSVEP to 1/f tracking (`docs/tagging_battery.md`).
- `scripts/presentation/tagging_session.py`: session runner with per-flip LSL
  stamps, sound, attention targets and questions.
- Optional extras `acquisition` (pylsl, pyxdf) and `aperiodic` (fooof).

Changed:
- `HNA.generation.validate.spectral_exponent` and `peak_snr`,
  `HNA.modalities.video.fingerprint.spectral_exponent` and
  `HNA.acquisition.sync.tag_snr` are now the functions of
  `HNA.core.spectral`, with the same outputs.
- `scripts/acquisition/battery_report.py` reads the recording through
  `HNA.experiment`. Its table of tagged responses is unchanged.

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
