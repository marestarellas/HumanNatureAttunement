# Visual experiment

Generated stimuli only, from a fully controlled disk to rendered nature scenes. Every trial carries one frequency tag and one 1/f series, so the EEG can be read for steady-state responses at the tag and for tracking of the 1/f drive. Stimuli and protocols come from `build_visual.py`, and `verify_visual.py` measures every delivered file.

| version | protocol | trials | stimulus | with ratings, rest and breaks |
| --- | --- | --- | --- | --- |
| short | `sub-pilot01_visual_short.json` | 16 | 10.9 min | about 15 min |
| long | `sub-pilot01_visual_long.json` | 48, in 4 parts | 32.8 min | about 45 min |

Both versions open with 60 s of rest with eyes closed and 60 s with eyes open. The short version uses a subset of the long version's clips, so the two can be compared directly.

## Design

Each trial lasts 41 s. The tag is a cosine from trial onset at 7.5, 10, 12 or 17.5 Hz. The 1/f series has exponent x = 1 or 3, zero mean, spans [-1, 1] and is notched at ±0.5 Hz around 4, 7.5, 9.25, 10, 12, 17.5 and 40 Hz and their second harmonics. The disk series runs from 0.05 to 60 Hz. Texture and scene series stop at 3.5 Hz, because at x = 1 a broadband brightness drift adds about 4 % of flicker at 4–30 Hz over a bright sky, as much as the 6 % pulse.

| kind | what it is | tag | 1/f series |
| --- | --- | --- | --- |
| disk | uniform disk, controlled anchor | brightness, 25 % | brightness, 30 % |
| texture | drifting grey noise with a 1/f spatial spectrum, non-natural | image (6 % brightness pulse) or motion (speed ±80 %) | the other of speed (±80 %) or brightness (±30 %) |
| scene | six rendered scenes | image (the scene's own method) or motion (speed ±80 %), motion only on sea and tree | the other of speed (±80 %) or brightness (±30 %) |

The image tag sits where the scene already has light or detail.

| scene | source | image tag method |
| --- | --- | --- |
| water, granite ripples | toolbox water renderer | shimmer, fine detail sharpens and softens at constant mean (depth 0.7) |
| water, slate film | toolbox water renderer | glints, small bright specks twinkle together (0.8) |
| sea, light swell | toolbox sea renderer | none, motion tag only |
| woodfire | toolbox fire renderer | whole-frame brightness pulse, 6 % |
| tree seen from below | Blender, natural wind, 30 fps | none, motion tag only |
| leaf close-up | toolbox tree renderer | light, the brightest regions brighten and dim (0.35) |

The scenes and the granite, slate, woodfire and leaf methods were picked by eye, and the first natural-scene recording gave its clearest responses on the woodfire pulse and the leaf light. The depths follow the viewing check of the short series. A 12 Hz brightness pulse looked natural up to 6 %, wave speed carrying the tag under a brightness drift looked natural, and a spatial-slope tag looked artificial at every depth tested, so spatial slope is left out here. A whole-frame pulse made the bright sky of the sea and the tree flash, so those two scenes carry the tag in their motion only.

The long version crosses the factors in full for the controlled kinds:
- 8 disk trials (4 frequencies × 2 exponents)
- 16 texture trials (2 tag kinds × 4 frequencies × 2 exponents)
- 24 scene trials, four per scene, each scene at all four frequencies and both exponents. Granite, slate, woodfire and leaf cover the 2 tag kinds × 2 exponents, and sea and tree carry the motion tag in all four trials. That gives 8 image-tag and 16 motion-tag scene trials.

The short version keeps 4 disk, 4 texture and 8 scene trials. Each scene appears at least once, with woodfire and leaf twice (once per tag kind). Each tag kind × exponent cell appears twice and each frequency twice within the scenes.

Trials come in a fixed pseudo-random order with the same mix of kinds in each part and no kind three times in a row. Five ratings (naturalness, absorption, pleasantness, calm and mind wandering) follow every scene trial. They follow every texture trial in the short version and every second one in the long version. Responses to motion tags can appear at the tag frequency and at its second harmonic.

## Running

Start the headset stream and the recorder, then run the protocol from the toolbox folder.

```powershell
.venv\Scripts\python.exe scripts\acquisition\record_lsl.py data\sub-pilot01_visual_short.npz --require-eeg
```

```powershell
& "C:\Program Files\PsychoPy\python.exe" scripts\presentation\tagging_session.py C:\Users\skite\Documents\Github\HumanNatureAttunement\experiments\visual\sub-pilot01_visual_short.json --fullscreen --wait-recorder 30
```

Use `_visual_long.json` for the long version. Rebuilding for another participant takes `python build_visual.py <folder> --participant <id> --only protocols`, which reuses the rendered clips.

## Stimulus checks

`verify.json` holds the measures of every delivered file, decoded frame by frame at 640×360.
- **Tag SNR** is the amplitude at the tag (or at its second harmonic for motion) over 10 neighbouring bins on each side, computed over 1–41 s, the window the EEG epochs use. The measure depends on the tag: luminance for pulse, light, glints and the disk, fine detail for shimmer, frame change for motion.
- **1/f coherence** is the coherence of the matching measure with the driver over 0.25–3 Hz.

| stimulus | tag SNR in its measure | 1/f coherence, x = 1 | 1/f coherence, x = 3 |
| --- | --- | --- | --- |
| disk | 615–72800 (luminance) | 1.0 (exponent 0.8–1.0) | 1.0 (exponent 3.0–3.3) |
| texture, image tag | 161–250 (luminance) | speed 0.96–0.98 | speed 0.52–0.73 |
| texture, motion tag | 114–175 (frame change) | brightness 0.99 | brightness 0.98–0.99 |
| granite, shimmer | 306–485 (detail) | speed 0.96 | speed 0.45 |
| slate, glints | 24–50 (luminance) | speed 0.85 | speed 0.19 |
| leaf, light | 97–102 (luminance) | speed 0.86 | speed 0.22 |
| sea, tree and woodfire, 6 % pulse | 46–5450 (luminance) | speed 0.66–0.90 | speed 0.17–0.27 |
| scenes, motion tag | 20–477 (frame change, lowest on tree and sea) | brightness 0.98–1.0, woodfire 0.53 | brightness 0.63–0.99, woodfire 0.18 |

Motion tags leave luminance nearly untouched (luminance SNR at the tag 0.3–1.6). Frame change is computed on frames divided by their mean, so the brightness drift in motion-tag trials does not count as motion.

Automatic runs (`--auto --pace --no-audio`, windowed) of the short protocol and of a trimmed long protocol (the rest blocks and the first trial of each part) dropped 17 of 93,120 and 5 of 43,920 frames, before the drifts were capped at 3.5 Hz. A rerun of the short protocol with the re-rendered clips dropped 3,219 of 93,120 frames (3.5 %) while other programs held the CPU near 96 %, so close them before a recording.

Previews for a viewing check are on the page https://claude.ai/artifact/TrvjLpfCoFbmTXDD9enUB5.

## Limitations

The x = 3 speed series concentrates its power below 0.25 Hz, so frame change follows it only partly over 0.25–3 Hz (coherence 0.17–0.45 in the scenes). The woodfire is dark (mean luminance 0.1), and its own flicker masks most of its brightness drift. The image tags differ between scenes in method and strength, so scene and tag method are confounded within the image-tag trials, and the image-versus-motion comparison rests on four scenes. The texture's motion is computed exactly at 120 Hz, while the scenes are retimed from 60 fps (30 fps for the tree) renders by optical-flow interpolation. The texture, the motion tag on fire and leaf, and the clips with the 3.5 Hz drift cap have not yet been judged by eye.
