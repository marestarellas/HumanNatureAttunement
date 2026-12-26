# Short experiment series

One visit of about 50 minutes, with E0 to E3 in their short versions from `reports/Experiment series and natural rhythms.md`. Stimuli and protocols come from `build_short.py` (kept next to this file), and E3b comes from the 1/f task (`make_onef.py --design rehearsal`).

| part | protocol | content | minutes |
| --- | --- | --- | --- |
| E0 | `sub-pilot01_E0.json` | rest with eyes closed and open (60 s each), disk flicker at 7.5, 12, 10, 17.5 Hz (20 s each), 40 Hz tone (60 s) | 5 |
| E1 | `sub-pilot01_E1.json` | 4 disk trials (brightness tag plus brightness 1/f), 6 water scenes with a 12 Hz tag on brightness (6 %) or wave speed and a 1/f series on another of brightness, speed and spatial slope, 2 filmed clips (fire, sea), 5 ratings after scenes and clips | 13 |
| E2 | `sub-pilot01_E2.json` | 2 noise trials at 40 Hz (loudness tag plus loudness 1/f), 4 surf trials at 40 Hz with loudness and left–right position swapping roles, 3 min of unmodified surf, 5 ratings after surf | 10 |
| E3a | `sub-pilot01_E3a.json` | fire with a 6 % 12 Hz brightness tag and a fire sound pulsing by 15 % at 12 Hz (same) or 9.25 Hz (unrelated), attend picture or sound with 3 targets per stream per trial, then picture alone and sound alone | 9 |
| E3b | `../onef/sub-pilot01_rehearsal.json` | 1/f task, one block of disk and white noise (attend sound) and one of scenes (attend light) | 10 |

Headphones throughout (E2 position needs them). Trials of 41 s give five 8 s epochs after the first second.

## Running

Start the headset stream and the recorder once, then run the parts in order from the toolbox folder. The recorder keeps one file for the whole visit.

```powershell
.venv\Scripts\python.exe scripts\acquisition\record_lsl.py data\sub-pilot01_short.npz --require-eeg
```

```powershell
& "C:\Program Files\PsychoPy\python.exe" scripts\presentation\tagging_session.py C:\Users\skite\Documents\Github\HumanNatureAttunement\experiments\short\sub-pilot01_E0.json --fullscreen --wait-recorder 30
```

Repeat with `_E1`, `_E2` and `_E3a`, then run E3b with the 1/f runner.

```powershell
& "C:\Program Files\PsychoPy\python.exe" scripts\presentation\onef_session.py C:\Users\skite\Documents\Github\HumanNatureAttunement\experiments\onef\sub-pilot01_rehearsal.json --fullscreen --wait-recorder 30
```

## Stimulus checks

`verify_sounds.json` and `verify_scenes.json` hold the measures of the delivered files (`verify_short.py`, `verify_scenes.py`). Tag SNR is the amplitude at the tag over neighbouring bins. Coherence with the 1/f driver is taken over 0.25–3 Hz.

| stimulus | tag in its measure | 1/f coherence (exponent) |
| --- | --- | --- |
| E1 disk | exact at every tag | 1.0 (0.9–3.25 for x = 1 and 3) |
| E1 brightness tag (6 %) | luminance SNR 399–427 | speed 0.97 (1.04) and 0.64 (3.05), spatial slope 0.43 (3.24) |
| E1 speed tag | frame change SNR 14–53, luminance 1.1–1.7 | spatial slope 0.94 (1.23), brightness 0.98 (0.88) and 0.66 (2.95) |
| E2 noise | loudness SNR 13–15 at 40 Hz | 0.94 (0.87) and 0.35 (3.66) |
| E2 surf, loudness tag | loudness SNR 16, level difference 0.2–2.4 | position 0.99–1.0 (0.77, 3.42) |
| E2 surf, position tag | level difference SNR 16, loudness 1.6–2.0 | loudness 0.54 (0.61) and 0.14 (2.6) |
| E3a fire sound (15 %) | SNR 21–27 at 12 Hz, 16–18 at 9.25 Hz | targets dip 8–11 dB for 200 ms |

Frame change is read from the decoded all-intra files, where compression noise varies from frame to frame, so the speed tag reads lower here than in the uncompressed property tests. The surf's loudness 1/f at x = 3 stays below the surf's own loudness fluctuations above 0.25 Hz. Automatic runs of every protocol (`--auto --pace --no-audio`, windowed) completed, with at most 0.3% dropped frames.

Depths were set in a viewing check (brightness tag 6 %, spatial slope as a 1/f drift only at 0.5, fire sound 15 %).

## Limitations

The surf excerpts come from session recordings and have not been listened to, so a voice or handling noise may remain in one of them. The rating sliders and the sound path have only run in automatic mode. The E3a target dips (8–12 dB) and visual spots are fixed in strength, with no staircase.

## Sources

Filmed clips: `fire_flames_natureclip` (from 30 s) and `sea_foamy_whitaker` (from 20 s) of the openly licensed footage corpus, 60 s each at 960×540 and 30 fps. Surf: the TASCAM recordings of sub-03, sub-05 and sub-07, at 600, 700, 800 and 1300 s for the trials and sub-05 from 1500 s for the 3 min excerpt.
