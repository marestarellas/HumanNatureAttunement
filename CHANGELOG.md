# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the toolbox is in 0.x, a minor
version may remove or rename public names, and every such change is listed
here with its replacement.

## v0.2.0 (2026-12)

The toolbox no longer contains code tied to the pilot study. Numerical
results of every remaining function are unchanged from v0.1.0.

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
