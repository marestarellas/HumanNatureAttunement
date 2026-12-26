# Frequency ladder

The recorded instances of this experiment (participant protocols, stimuli and session scripts) live in the HNA-Experiments repository, which runs these commands from its pinned copy of the toolbox.

The ladder presents the same temporal frequencies in controlled stimuli and
in rendered natural scenes, for light and for motion, from 0.1 to 30 Hz (40
Hz on a 120 Hz display). It runs with the session runner of the tagging
battery and the Core-8.

## Two tiers

**Fast tier** (steady-state responses). Each frequency appears in four forms,
three trials of 12 s each, in random order.

| form | stimulus | what carries the tag |
| --- | --- | --- |
| light, disk | a disk on black | luminance, a gain between 0.6 and 1 of its maximum |
| light, scene | fire, water, leaves or a meadow, full screen | the same gain on the whole picture |
| motion, texture | a grey 1/f texture drifting sideways | speed, 1 ± 0.8 times 0.1 screen widths per second |
| motion, scene | the same scenes | playback speed, 1 ± 0.8 times real time |

Light runs at 3, 4, 5, 6, 7.5, 10, 12, 15, 20 and 30 Hz, and at 40 Hz with
`--refresh 120`. Motion runs at 3 to 15 Hz, since a speed tag needs several
frames per cycle. Every tag is a cosine from trial onset. The scene of a
trial rotates over the four scenes with the frequency and the repeat, so each
frequency shows three of them.

The fast tier holds 108 trials (114 at 120 Hz) and lasts 26 minutes, with a
pause every 18 trials.

**Slow tier** (0.1, 0.25, 0.5 and 1 Hz). Each frequency appears once in four
forms for 60 s: the disk, the drifting texture, a scene whose sunlight
follows the drive (1 ± 0.3 of its preset value), and a scene whose wind
follows it (1 ± 0.6). The scene physics carries the slow drive. The scenes
are a meadow, birches and a cumulus sky. The slow tier holds 16 trials and
lasts 17 minutes, each trial started by the participant.

0.1 Hz sits at the rate of slow paced breathing and of the baroreflex rhythm
of the heart, and 0.25 Hz at the rate of free breathing. The paced version of
the slow tier (`--paced`) asks the participant to breathe in with the rising
half of the drive at 0.1 and 0.25 Hz. The free version asks them to breathe as
they like.

## Commands

```
uv run python scripts/acquisition/make_ladder.py experiments/ladder --participant 01 --reuse experiments/onef/stimuli
uv run python scripts/acquisition/make_ladder.py experiments/ladder --participant 01 --paced --no-render
PY scripts/acquisition/record_lsl.py data/sub-01_ladder_fast.npz
PY scripts/presentation/tagging_session.py experiments/ladder/sub-01_ladder_fast.json --fullscreen
PY scripts/acquisition/record_lsl.py data/sub-01_ladder_slow.npz
PY scripts/presentation/tagging_session.py experiments/ladder/sub-01_ladder_slow.json --fullscreen
uv run python scripts/acquisition/ladder_report.py data/sub-01_ladder_fast.npz data/sub-01_ladder_slow.npz
```

`PY` is the PsychoPy standalone Python. The first call renders the clips
(about an hour on four cores) and writes `stimuli/check.json`. A rehearsal
runs with `simulate_unicorn.py` in place of `gteclsl`, and with `--auto
--pace` on a display without a fixed refresh rate.

## Analysis

`ladder_report.py` gives, for the fast tier, the SNR at each tag and at its
second harmonic at PO7, Oz and PO8 (amplitude over the mean of 10
neighbouring bins per side), per form and frequency, and the difference
between each scene and its controlled form. For the slow tier it gives the
SNR of the EEG at the drive frequency, and how far theta, alpha and beta
power rise and fall with the drive: the SNR of each band's power envelope at
the drive, its modulation depth, and its phase behind the stimulus.

## What the stimuli carry

`stimuli/check.json` gives, for every driven clip, the SNR at its frequency
of each whole-frame measure (brightness, contrast, frame change, frame change
of brightness-normalised frames), from the rendered files.

| clips | brightness | frame change |
| --- | --- | --- |
| fast motion, fire | -13 to -1 dB | 23 to 28 dB |
| fast motion, water | -13 to 3 dB | 43 to 44 dB |
| fast motion, leaves | -7 to 3 dB | 32 to 34 dB |
| fast motion, meadow | -14 to 4 dB | 36 to 38 dB |
| slow light, meadow, birches, sky | 20 to 64 dB | 8 to 29 dB |
| slow wind, meadow | 28 to 39 dB | 24 to 32 dB |
| slow wind, birches | -1 to 21 dB | 27 to 34 dB |
| slow wind, sky | -10 to 5 dB | 13 to 28 dB |

Playback speed puts the motion tag into the frame change and leaves the
brightness at the level of its neighbours. Slow sunlight changes the
brightness and, through shading and highlights, the frame change. Slow wind
over the meadow also changes the brightness of the field, whose gust waves
are paler than the grass, so the meadow's wind trials carry the drive in
light as well as in motion. The sky's wind trials carry it in
motion alone.

The gain on a scene sets the light tag exactly, so the light-scene trials
need no check. The fire's own flicker moves its brightness by 20% (SD over
frames), the water's by 1.5%, the leaves' and the meadow's by under 1%.

## Checks

- **Drawing.** Read back from PsychoPy, a clip frame matches its source
  within 0.2 of 255 on average, the light overlay gives a gain of 0.999 at
  its peak and 0.598 at its trough (0.6 set), and the drifting texture keeps
  its mean luminance constant (SD 0.00 of 255) while its frame change peaks
  at the tag (5.08 Hz for 5 Hz over one second).
- **Analysis on known amplitudes.** In a simulated recording where each
  scene response has 0.6 of the amplitude of its controlled form, the scene
  minus control difference comes back at -3 to -5.5 dB (-4.4 dB set), except
  at 10 Hz, where the simulated alpha rhythm adds to the disk. Simulated alpha
  power rising and falling by 30% with a slow light drive comes back as a
  modulation of 0.19 to 0.38 with a phase within 15 degrees of the drive,
  against 0.02 to 0.12 for trials without it.
- **Live chain.** Both tiers ran with the simulated headset, the recorder
  and the runner, trials shortened to 4 s (fast) and 15 s (slow): 124
  trials, no lost samples, 40,320 frames with a median of 16.66 ms and 2
  frames over 25 ms. The report found every fast tag.

## Limitations

- The ladder has run with a simulated headset and a simulated viewer, in a
  window paced by the clock.
- The disk covers a smaller part of the screen than a scene, so the area of
  the tagged light differs between the controlled and the natural form.
- Playback speed is changed by blending neighbouring frames, which also
  changes the sharpness of the scene at the tag.
- Light values are linear in luminance only with a calibrated monitor
  (`--monitor`).
- The participant has no task. Vigilance over 26 minutes rests on the pauses.
- Flicker between about 3 and 60 Hz can trigger seizures in people with
  photosensitive epilepsy. Screen participants before presenting these stimuli.
