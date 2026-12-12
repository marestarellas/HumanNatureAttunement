# Frequency-tagging battery

A 21-minute battery for the Unicorn BCI Core-8 (Fz, C3, Cz, C4, Pz, PO7, Oz,
PO8). It runs from standard tagging to stimulus statistics in rendered scenes.
`docs/recording_gtec.md` describes the recording chain and its timing.

## Parts

| part | stimulus | tags | expected result | min |
| --- | --- | --- | --- | --- |
| rest | eyes closed, eyes open | none | more 8–12 Hz power with eyes closed | 2.1 |
| ssvep | flickering disk, pattern reversal | 7.5, 10, 12, 15 Hz | peak at each tag and its harmonics at PO7, Oz, PO8 | 2.4 |
| assr | 500 Hz tone, amplitude modulated | 40 Hz, then 37 and 43 Hz | 40 Hz response at Fz and Cz, a 6 Hz difference term with two rates | 2.2 |
| attention | two textured patches, count dimmings on one side | left 7.5 Hz, right 12 Hz | larger amplitude at the tag of the attended patch | 3.0 |
| intermodulation | two halves of a 1/f texture | 6 and 7.5 Hz | terms at 1.5, 4.5, 9 and 13.5 Hz, which the stimulus does not contain | 1.1 |
| hft | tree and fire images in SWIFT cycles under a contrast modulation | 1.2 Hz and 12 Hz | terms at 9.6, 10.8, 13.2, 14.4 Hz that grow with certainty (Gordon et al. 2017) | 3.5 |
| scenes | rendered sea and tree | light 7.5 Hz with motion 5 Hz, then exchanged | a separate peak for light and for motion | 1.5 |
| onef | disk and noise with 1/f^x amplitude spectra, x = 0 to 3, attend light or sound | none | EEG spectral exponent follows the stimulus exponent (Waschke et al. 2021) | 3.9 |
| onef_scenes | rendered sea, chop driven by 1/f^x noise, x = 0, 1, 2 | none | exploratory | 1.3 |

Minutes include the 2.5 s between trials. Instructions and answers add about
4 minutes.

## How each replication differs from its source

**Hierarchical frequency tagging.** Gordon et al. (2017) used a 120 Hz screen,
SWIFT at 1.3 Hz, contrast modulation at 10 Hz, faces and houses, and 56 trials
of 50 s. The battery uses 1.2 Hz (50 frames at 60 Hz), 12 Hz, a rendered tree
and a rendered fire, and 4 trials of 50 s, two at 90% certainty and two at 50%.
The contrast modulation spans 30% to 100%, as in Gordon et al. (2019). SWIFT
uses discrete Meyer wavelets with 6 levels, and each image cycle is blended
half and half with a noise cycle from the other image.

**1/f light and sound.** Waschke et al. (2021) used an 85 Hz screen, 432 trials
of 4 to 4.5 s, exponents 0 to 3, an adaptive target and 64 channels with
current source density. The battery uses 16 trials of 12 s, the same four
exponents with different exponents for light and sound in every trial, the
light scaled between 0.5 and 1, noise above 200 Hz as carrier, and a fixed
400 ms flutter at 7 Hz in half of the trials. At 60 Hz the light spectrum ends
at 30 Hz. The exponent is fitted over 3–45 Hz. The full task, with the adaptive
target and rendered scenes, is in `docs/onef_experiment.md`.

**Scenes.** Light is the gain of the whole image, 1 ± 0.2. Motion is playback
speed, 1 ± 0.8, so the frame-to-frame change of the scene rises and falls at
the tag while mean brightness stays flat. Read back from the frames, the light
tag stands 54 to 75 dB above its neighbours in mean luminance and the motion
tag 37 to 46 dB in the normalised frame difference.

## Commands

```
uv run python scripts/acquisition/make_battery.py battery --assets <rendered clips> --refresh 60
PY scripts/acquisition/record_lsl.py data/sub-test_battery.npz
PY scripts/presentation/tagging_session.py battery/battery.json --fullscreen
uv run python scripts/acquisition/battery_report.py data/sub-test_battery.npz
```

`--blocks` runs chosen blocks, `--max-s` shortens every trial for a rehearsal,
and `make_battery.py --short` builds a 6-minute version.

## Limitations

- The battery has run in a window on an unlocked 480 Hz panel with the
  simulated headset, as a test that every block draws, plays and records. A
  run on a locked 60 Hz or 120 Hz display with a participant is still to do.
- With 2 to 8 trials per condition the certainty, attention and exponent
  effects are single-participant estimates. The sources report them over 17 to
  24 participants and many more trials.
- Sound starts on the first flip of its trial and then follows the sound card
  clock. The onset delay of the sound card is unmeasured, and a wireless
  speaker adds a delay of its own. Use wired headphones.
- Speed modulation blends neighbouring source frames, which changes image
  sharpness at the motion tag.
- The tree and fire images share little low-level structure, and the fire is
  a small bright shape, so recognition may be easier for one image.
- `battery_report.py` fits the exponent with a straight line. `specparam`
  gives the published estimate.
