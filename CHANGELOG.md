# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the toolbox is in 0.x, a minor
version may remove or rename public names, and every such change is listed
here with its replacement.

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
