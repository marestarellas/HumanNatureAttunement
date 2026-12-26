# Spectral-exponent tracking with the Core-8

The recorded instances of this experiment (participant protocols, stimuli and session scripts) live in the HNA-Experiments repository, which runs these commands from its pinned copy of the toolbox.

This experiment replicates the audio-visual task of Waschke et al. (2021,
eLife 10:e70068) on the Unicorn BCI Core-8 and extends it to rendered natural
scenes that carry the same 1/f temporal structure.

## The finding to replicate

Waschke et al. presented a flickering disk and an amplitude-modulated noise
together. The amplitude of each followed 1/f^x noise with x between 0 and 3,
drawn independently for light and sound. Over 24 participants and 432 trials
each, three results held.

1. The spectral exponent of the EEG over occipital electrodes rose with the
   exponent of the light, and over central electrodes with the exponent of
   the sound (single-participant slopes, Cohen's d = 0.79 and 1.03).
2. Attention to one modality flattened the EEG spectrum over the region of
   that modality (occipital, d = 1.52).
3. Attention raised the tracking of the sound (d = 0.49).

## Conditions

| condition | what the participant sees or hears | what carries the 1/f^x series |
| --- | --- | --- |
| `disk` | a disk on a black screen | luminance of the disk, between 0.5 and 1 |
| `scene_light` | a wood fire seen close, or clear shallow water | mean brightness of the frame, between 0.5 and 1 of its reference |
| `water_motion` | the same water | speed of the waves and the current, so the frame-to-frame change |
| sound `white` | noise above 200 Hz | loudness |
| sound `fire`, `water` | a synthetic fire or stream texture | loudness |

`disk` with white noise is the stimulus of the paper. `scene_light` keeps the
light signal of the disk and replaces the picture with a moving natural scene.
A gain per frame holds the mean brightness on the series, so the scene's own
flicker stays out of the brightness. `water_motion` moves the series from
light into motion, with the mean brightness held level. Scene blocks play the
sound texture of the scene on screen.

## Trial and task

A trial follows the paper. The cross turns green for 0.25 s. Light and sound
start together 0.5 s after the cue and run for 4 to 4.5 s. Trials are 2 to
3.25 s apart. The participant attends the light or the sound for a whole
block of 36 trials. The attended stream holds one target, 0.4 s in which its
series becomes a sine at 6 to 7.5 Hz. The participant presses space as fast
as possible. A press between 0.15 and 1.5 s after target onset is a hit, and
a press before that makes the trial incorrect.

The depth of the target follows a weighted up-down staircase per attended
modality and kind of block, which holds the share of correct trials near
70%. The session starts with four clear targets per modality. After each
block the screen shows the percentage correct and a break of at least one
minute.

In `water_motion` the visual target is a sinusoidal dimming of the frame,
since the wave speed is fixed in the rendered clip.

## Session designs

| design | blocks | trials | minutes of trials |
| --- | --- | --- | --- |
| `replication` | 12 noise | 432 disk | 53 |
| `generalisation` | 12 scene | 216 `scene_light`, 216 `water_motion` | 53 |
| `combined` | 6 noise, 6 scene, in pairs | 216 disk, 108 and 108 | 53 |
| `rehearsal` | 1 noise, 1 scene | 72 | 9 |

Breaks add 11 minutes to a session of 12 blocks. The attended modality
alternates from block to block, and the first modality and the first kind of
block follow from the participant code. Within a block every exponent appears
equally often for light and for sound, and the two are uncorrelated (|r| below
0.05).

## How the stimuli are made

`make_onef.py` writes four series of 30 s per visual condition and for the
sound, one per exponent, by inverse Fourier transform with random phases, and
scales each to its range. A trial presents a span of 4 to 4.5 s cut from them
at a random place, as in the paper. The exponent of each span over 1 to 25 Hz
is stored with the trial (`exp_v`, `exp_a`) and is the predictor of the
analysis.

The clips are rendered once, at 60 frames per second and 640 by 360 pixels:
`plain_fire` (fire preset `log_closeup`), `plain_water` (water preset
`turquoise_lagoon`) and `water_motion_b0` to `_b3`. For the motion clips the
plain clip gives the frame change of the water at each point of its own
motion, and the wave speed of every frame is the wanted change over that
value. `clips.npz` holds the brightness, contrast and frame change of every
frame of every clip, which the runner uses for the gain and the analysis for
the delivered series.

Delivered exponents per nominal value, mean over the trials of one protocol
(SD in brackets):

| nominal | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `disk` | -0.01 (0.13) | 0.99 (0.14) | 2.06 (0.12) | 2.41 (0.18) |
| `scene_light` | -0.02 (0.13) | 1.05 (0.09) | 2.01 (0.12) | 2.56 (0.30) |
| `water_motion` | 0.08 (0.15) | 0.96 (0.13) | 1.88 (0.09) | 1.60 (0.29) |
| sound | -0.03 (0.17) | 1.05 (0.11) | 2.01 (0.12) | 2.61 (0.25) |

A span of 4 s of a series with exponent 3 holds little power above 1 Hz, so
its fitted exponent falls short of 3 in every condition. In `water_motion`
the frame change follows the series with r = 0.997 over each 30 s clip, and
the water's own frame change takes over above 1 Hz for the steepest series,
which caps the delivered exponent near 1.9. The brightness of the water
clips varies by 1.5% before the gain levels it. The fire clip varies by 20%
in brightness, so its reference sits at 55% of its mean and the fire is shown
dimmer than rendered.

## How this version differs from the paper

| | Waschke et al. (2021) | this version |
| --- | --- | --- |
| EEG | 64 channels, 1000 Hz, current source density | 8 channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8), 250 Hz, device reference |
| regions | FC1, FC2, Fz, C1, C2, Cz and PO3, PO4, POz, O1, O2, Oz | Fz, Cz and PO7, Oz, PO8 |
| artifacts | independent component analysis, visual rejection | fit quality (R2 at least 0.2), 8 channels leave too few components for ICA |
| exponent fit | 3 to 55 Hz | 3 to 45 Hz, clear of mains at 50 and 60 Hz |
| display | 85 Hz | 60 Hz (120 Hz with each value held for two refreshes) |
| light series | up to 42.5 Hz | up to 30 Hz |
| target timing | not reported | onset between 1.6 s and 0.6 s before the end |
| staircase rule | not reported | weighted up-down, 1 dB down after a correct trial, 2.33 dB up otherwise |
| triggers | wired | LSL markers and a frame stream, device clock rebuilt from the packet counter |

## Commands

`PY` stands for the PsychoPy standalone Python,
`"C:\Program Files\PsychoPy\python.exe"`. The other commands run in the
toolbox environment.

Build the stimuli once and one protocol per participant.

```
uv run python scripts/acquisition/make_onef.py experiments/onef --participant 01 --design replication --refresh 60
uv run python scripts/acquisition/make_onef.py experiments/onef --participant 01 --design generalisation --refresh 60
```

Rehearse without a headset. The simulator answers the trials with a response
of known direction, and `--auto` presses the key. On a display without a fixed
refresh rate, replace `--fullscreen` with `--pace`.

```
PY scripts/acquisition/simulate_unicorn.py --onef-bank experiments/onef/stimuli/bank.npz
PY scripts/acquisition/record_lsl.py data/rehearsal.npz
PY scripts/presentation/onef_session.py experiments/onef/sub-01_replication.json --auto --fullscreen --no-audio
uv run python scripts/acquisition/onef_report.py data/rehearsal.npz
```

Record a participant.

```
gteclsl stream --montage unicorn --aux
PY scripts/acquisition/record_lsl.py data/sub-01_onef.npz
PY scripts/presentation/onef_session.py experiments/onef/sub-01_replication.json --fullscreen --monitor <calibrated monitor>
uv run python scripts/acquisition/onef_report.py data/sub-01_onef.npz
```

`--lang fr` shows the instructions in French. `--photodiode` draws the
photodiode patch of `docs/recording_gtec.md`. `--blocks 3,4` runs chosen
blocks, for a session that was interrupted. The runner writes the behaviour,
the frame times and the staircases next to the protocol.

Without a recording, `simulate_onef.py` writes a whole simulated session.

```
uv run python scripts/acquisition/simulate_onef.py experiments/onef/sub-01_replication.json data/sim.npz --model exponent --slope 0.05
```

## Before a session

- Set the stimulus display to a fixed 60 Hz or 120 Hz mode, variable refresh
  rate off, and run in full screen. The runner prints the measured refresh
  rate and the spread of the flip intervals.
- Give the calibrated monitor with `--monitor`, so the light is linear.
- Use wired headphones and set the level once for all participants.
- Start `gteclsl`, then the recorder, then the session. The start screen
  tells whether a recorder is connected.
- Run the photodiode check of `docs/recording_gtec.md` once per session
  (`--photodiode`), since the radio delay changes when the link is set up.
- Screen for photosensitive epilepsy.

## Analysis

`onef_report.py` follows the steps of the paper on each recording.

1. The EEG of each trial is cut from 0.6 s after onset to the target, mirror
   padded, and its spectrum taken by the Welch method at 0.5 Hz resolution.
2. The exponent is fitted over 3 to 45 Hz by spectral parameterisation
   (`fooof`, the settings of the paper) or by a line through log-spaced bins
   that leaves peaks out. Alpha power above the fit and 1 to 5 Hz power are
   kept as controls. The 0.5 s before each cue give a resting exponent per
   channel.
3. Tracking. Per channel and region the EEG exponent is regressed on the
   exponents of light and sound, attention and trial order, all z-scored. The
   slopes come for all trials, per visual condition and per attended
   modality, with Holm correction over the 8 channels.
4. Attention. The exponent is cleared of the stimulus exponents, alpha power
   and trial order, then compared between attended modalities per region,
   with blocks as the unit.
5. Specificity. The model is turned round and the stimulus exponent predicted
   from the EEG exponent, from alpha power or from 1 to 5 Hz power.
6. Behaviour. Accuracy, false alarms, median response time and target depth.

With several recordings the script adds a mixed model per channel with a
random intercept per participant, and a t-test over the participants' own
slopes.

The generalisation is tested by the slope of the occipital EEG exponent on
`exp_v` within `scene_light` and within `water_motion`, against the slope
within `disk`.

## Checks

- **Analysis on a known effect.** Simulated recordings of 432 trials with the
  EEG exponent set to follow the stimulus exponent with slope 0.05 return
  0.055 at the occipital channels and 0.067 at the central ones (line fit),
  0.047 and 0.060 with `fooof`. A recording without any link returns slopes
  with |t| below 1.8 at all channels. The attention effect comes back in the
  simulated direction.
- **Group level.** 24 simulated participants with 432 disk trials and a
  per-trial standardised slope near 0.03 to 0.04 give z = 5.4 for light at
  the occipital channels and 3.8 for sound at the central ones, with d = 1.10
  and 0.76 over the participants' own slopes. The paper reports z above 3.5
  and d = 0.79 and 1.03.
- **Live chain.** A rehearsal of 72 trials with the simulated headset, the
  recorder and the PsychoPy session ran without lost samples. The staircases
  held 75% and 69% correct, and the report found the simulated response at
  the occipital channels (slope -0.30, t = -2.6, the direction of the `band`
  response of the simulator).
- **Scene frames.** A scene block shows each rendered frame for 16.7 ms
  (median 16.66 ms, longest 24.6 ms over 2036 frames, clock-paced window).
  The runner writes frames straight into the texture, since the image class
  of PsychoPy takes about 10 ms to accept a new array.
- **Sound.** One short rehearsal played the sound path at low volume. The
  level and the timing of the sound are unmeasured.

## Planning the sample

The paper reports z values between 3.5 and 5 for the tracking slopes in a
mixed model over about 10,000 trials. That corresponds to a standardised
slope near 0.04 to 0.05 per trial, which a single participant with 432 trials
shows as a t value near 1. The result is a group result. With the effect
sizes of the paper for single-participant slopes (d = 0.79 for light, 1.03
for sound, from 432 trials each), a two-sided test at 0.05 with 80% power
needs 15 participants for light and 10 for sound. If the spread between
participants comes from trial noise, d falls with the square root of the
trial count. Half the trials, as `combined` gives the disk, then need 28
participants for light and 17 for sound. A quarter of the trials, as
`combined` gives each scene condition, need 53 for an effect of the size the
paper found for light.

The simulated group above confirms that the analysis reaches the z values of
the paper at that per-trial slope with 24 participants and 432 trials.

The study uses two visits per participant, `replication` first and
`generalisation` second, so the disk has the 432 trials of the paper and each
scene condition 216. `combined` remains for a single-visit pilot.

## What a linear response predicts

A response that follows the stimulus linearly adds its own power to the
background EEG. Its effect on the fitted exponent depends on the band it
passes. In the simulation a response function of about 20 ms (flat up to
20 Hz) raises the EEG exponent with the stimulus exponent, and a response
function like those measured for light and sound (4 to 12 Hz) lowers it,
since flat stimuli then add the most power at the low end of the fit range.
The model simulation of the paper used the predicted response alone, without
background activity. The sign of the slope is therefore informative, and the
report prints it.

## Limitations

- The task has run with a simulated headset and a simulated observer. A
  session with a participant and the Core-8 is still to do.
- The rehearsals ran in a window on a laptop panel without a fixed refresh
  rate, with frames timed by the clock (`--pace`). A run on a fixed 60 Hz or
  120 Hz display in full screen is still to do.
- Luminance is linear in the stored values only on a display with a gamma
  table. On an uncalibrated display the light series passes a power function.
- The sound starts on the first flip and then follows the sound card clock.
  The onset delay of the sound card is unmeasured. Use wired headphones.
- Eight channels without current source density mix sources more than the
  montage of the paper, and the regions hold 2 and 3 electrodes.
- `water_motion` delivers a narrower range of exponents than the disk, and
  its target is a dimming of the frame.
- The fire and water sound textures are synthetic, and their own
  fluctuation adds to the loudness series.
- The paper gives neither the timing of targets within a trial nor the
  staircase rule, so both are choices of this version.
- Flicker between about 3 and 60 Hz can trigger seizures in people with
  photosensitive epilepsy. Screen participants before presenting these stimuli.
