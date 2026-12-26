# Experiments

Each folder holds one experiment for the Unicorn Core-8 sessions. The code that builds and checks the stimuli lives here, together with the participant protocols the runner reads (`scripts/presentation/tagging_session.py`, `scripts/presentation/onef_session.py`) and the measured checks. Generic parts (renderers, taggers, 1/f series, runner, analysis) belong to the toolbox in `src/HNA`.

| folder | experiment | built by | details |
| --- | --- | --- | --- |
| `onef/` | 1/f tracking, Waschke replication plus rendered scenes | `scripts/acquisition/make_onef.py` | `docs/onef_experiment.md` |
| `ladder/` | frequency ladder 0.1–30 Hz, controlled and natural tags, plus the natural-scene tagging sessions of December 2026 | `scripts/acquisition/make_ladder.py`, `ladder/session/` | `docs/frequency_ladder.md` |
| `short/` | short series E0–E3a (brightness, speed and spatial-slope tags, films, sounds) | `short/build_short.py` | `short/README.md` |
| `visual/` | generated-only visual experiment, disk, texture and six scenes, short and long | `visual/build_visual.py` | `visual/README.md` |

Shared folders:
- `sources/` makes the source renders that the short and visual builds tag. `render_src42.py` renders the water, fire and leaf scenes (42 s, 60 fps, two seeds), `blender/looks.py` renders the Blender tree seen from below, and `footage/` prepares the downloaded films.
- `pages/` holds the templates of the viewing-check pages.
- `figures/` makes the stimulus-property and natural-rhythm figures of `reports/Experiment series and natural rhythms.md`.

## In git and out of git

Git keeps the code, the protocols (`sub-*.json`), `design.json`, the `verify*.json` checks, the READMEs and the small figures. Rendered media stays out of git and on this machine:
- `*/stimuli/` holds the clips, disks and sounds that the protocols name, by relative path.
- `sources/media/` holds the source renders and films (`src42/`, `tb84.mp4`, `footage/`).
- `*.frames.csv` are the runner's timing logs from test runs.

## Running

Builds run with the toolbox environment of the repository root.

```
uv sync --extra video --extra aperiodic --extra acquisition
.venv\Scripts\python.exe experiments\visual\build_visual.py
.venv\Scripts\python.exe experiments\visual\verify_visual.py
```

The Blender tree renders with Blender itself.

```
$env:WIND = 4.5; $env:TURB = 0.35; $env:FPS = 30
blender --background --factory-startup --disable-autoexec --python experiments\sources\blender\looks.py -- tree_below <out> 32 640x360 2520
```

## Limitations

The source media of December 2026 was lost to a cleanup of the temporary folder where it was rendered. The stimuli in `*/stimuli/` are intact and are the only copies, so the current protocols run as built. A rebuild of the visual or short stimuli first needs new source renders in `sources/media/`, and those renders will differ from the originals wherever a renderer is not seeded (the Blender wind and the sea). Four scripts were lost with the media: the sea source renderer, `bake41.py` (stimuli of the 41 s natural-scene tagging protocol), the visual viewing-check page builder and the second short-series page template. The scripts in `ladder/session/` are kept as the record of the December sessions and still expect their December inputs.
