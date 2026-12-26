# Natural rhythms and the experiment series

This report answers two questions. The first is whether real nature videos and sounds carry oscillations that the brain could follow, or whether their dynamics are broadband, which would make the 1/f exponent the better signature of brain–environment coupling. The second is how to organise the experiments so that oscillations and 1/f structure are tested in vision, in sound and in both together, from fully controlled stimuli to natural ones, with a short and a long version of each.

## 1. Oscillation or 1/f in real nature

### What we measured

The 24 openly licensed filmed clips of the footage corpus (fire, candle, sea, stream and waterfall, foliage, grass, rain, snow), four rendered scenes and four surf recordings from the pilot sessions were analysed. For each video, two series were taken per frame, mean luminance and mean absolute frame difference (motion). For the surf, the series was the broadband sound envelope. Spectra were parameterised with an aperiodic component that has a knee and with Gaussian peaks (FOOOF), over 0.1–12 Hz for video and 0.03–8 Hz for sound. A peak counts when it rises at least 6 dB above the aperiodic fit, is at least 0.2 Hz wide and sits away from the clip's codec frequencies (keyframe pulses and fractions of the frame rate).

![Spectra of natural stimuli](natural_rhythms.png)

**Figure.** (a) Spectra (solid) and aperiodic fits (dashed) for six series, with peaks marked by triangles. (b) Strongest peak of every series against its frequency. Filled symbols are filmed or recorded, open symbols rendered. Symbol size grows with the aperiodic slope. Series without a peak sit at "none".

### Results

| source | clips | aperiodic slope (median) | knee (median) | peaks |
| --- | --- | --- | --- | --- |
| fire | 3 | 1.9 | 1.5 Hz | one, 0.4 Hz at 7 dB |
| candle | 2 | 1.3 | below range | none |
| sea (video) | 4 | 2.2 | 0.4 Hz | 0.8–1.2 Hz at 6–8 dB in motion |
| foliage and grass | 5 | 2.0–3.0 | 0.2–0.8 Hz | 1.0 Hz at 9.5 dB in one clip, plus the 6–12 Hz peaks below |
| rain, water, stream, snow | 10 | 1.3–1.9 | 0.2–0.3 Hz (stream 4 Hz) | 0.1–2.1 Hz at 7–10 dB, one stream at 2.1 Hz and 17 dB |
| surf sound envelope | 4 | 1.1 | below range | 0.19–0.21 Hz at 6–10 dB in two recordings |
| rendered fire | 1 | 2.4 | 0.3 Hz | 1.15 Hz at 13.5 dB in motion |

- Every natural series follows an aperiodic shape. Power is flat below a knee and falls with a slope of 1.1 to 3 above it. The knee sits at 1.2–2.6 Hz for fire and at 0.2–0.8 Hz for water, foliage and grass.
- Seventeen of the 48 filmed series carry a peak, and all of them are 6 to 11 dB high (except two from one stream clip). These peaks are slow (0.1–2 Hz) and broad.
- Peaks between 6 and 12 Hz appear in seven filmed clips. Most are narrow, and in two clips the same frequency appears in luminance and in motion, which suggests camera, compression or lighting sources. None of these clips shows candles, the one natural source known to oscillate in this range.
- Surf sound has the clearest natural oscillation, the wave train at 0.19–0.21 Hz (5 s waves) in two of four recordings.
- The rendered fire is more periodic than filmed fire, with a 1.15 Hz motion peak at 13.5 dB where filmed fire has none.

### How this fits the literature

Flames do oscillate. A single buoyant flame puffs at f ≈ 1.5/√D Hz, about 2–3 Hz for a 0.3–0.5 m campfire (Cetegen and Ahmed 1993), and a bundle of three or more candles oscillates near 10 Hz (Kitahata et al. 2009). A fireplace holds many flames with different sizes and phases. Their sum shows the puffing timescale as a knee near 1.5 Hz and loses the narrow peak, which is what the filmed fires show. Trees sway at a damped fundamental of 0.1–1 Hz under broadband wind (Jackson et al. 2019), which matches the foliage knees. Surf is a quasi-periodic train of broadband bursts at 0.05–0.2 Hz (Deane). Water sounds are scale-invariant (Geffen et al. 2011), natural movies fall off near ω⁻² (Dong and Atick 1995), and auditory cortex prefers 1/f^γ dynamics with γ near 1–1.5 (Garcia-Lazaro et al. 2006).

### What this means for the EEG

- Real fire, water and foliage carry little power in the 7–15 Hz range that drives SSVEPs, and they carry no stable narrow oscillation there. A steady-state response to unmodified real fire is unlikely.
- Their natural rhythms sit at 0.1–3 Hz, as broad bumps and knees. Following them is a tracking problem (temporal response functions, coherence with the stimulus series). The slow tests found no phase-locking below 1 Hz, which matches reports of weak tracking under about 0.5–1 Hz.
- The aperiodic structure (slope and knee) is the property every natural source has. That makes 1/f tracking the most general candidate signature of coupling to natural dynamics. It also remains the least tested. Waschke et al. (2021) showed it with synthetic stimuli only, and no study has tested it with natural sounds or videos. Evoked broadband activity and tag peaks bias exponent fits, so those must be removed before fitting.
- Injected tags remain the most sensitive test of whether a feature of a scene reaches visual cortex, and the pilot showed that they work inside natural scenes.

The experiments therefore measure three signatures on the same recordings. These are (1) steady-state responses to injected tags, (2) the EEG aperiodic exponent against the stimulus exponent, and (3) tracking of the stimulus's own slow dynamics.

## 2. What exists now

| piece | status | role in the series |
| --- | --- | --- |
| Tagging battery (rest, disk SSVEP, 40 Hz ASSR, attention, intermodulation, HFT, scenes, short 1/f) | built, 21 min, run once | localiser and seed of E2 and E3 |
| Frequency ladder, fast tier (disk vs scene, light 3–30 Hz, motion 3–15 Hz) | built | E1 levels 1 and 3 |
| Frequency ladder, slow tier, slow and AM quick tests | built, quick tests null | optional, superseded by tracking and 1/f |
| Natural tagging, quick round | recorded, n = 1, p = 0.006 | E1 level 4, pilot |
| Natural tagging, full round (32 × 41 s, ratings) | ready to record | E1 level 4 |
| 1/f task (Waschke replication, disk and scene, attend light or sound) | built, 53 min per design | E3b and the 1/f arms of E1 and E2 |
| Sea-wave audio coupling (32-channel pilot, AUD, VIZ, MULTI) | analysed | E2 level 4 and E4 |
| Filmed footage corpus (24 clips, CC or public domain) | measured | E1 level 5 |

Missing pieces are embedded amplitude modulation in natural sounds, an audio-visual tag protocol, 1/f modulators notched at the tag frequencies and blocks of filmed clips.

## 3. The proposed series

Every experiment crosses an oscillation factor (tag frequency) with a 1/f factor (stimulus exponent), so each trial yields an SSVEP or ASSR measure and an exponent measure. In the controlled conditions both ride on brightness or loudness, as in Waschke et al. (2021). In the generated scenes and sounds they ride on two different properties of the same stimulus, one carrying the tag and one carrying the 1/f series, rotated across trials so every property carries each signal (section 4 lists the properties and how cleanly each carries them). The 1/f series is notched at ±0.5 Hz around each tag and its harmonics, so the tag bins carry only the tag and the exponent fit excludes them. Trials last 41 s, giving five 8 s epochs after the first second. Every scene or sound trial ends with the five ratings (naturalness, absorption, pleasantness, calm, mind-wandering).

### E0. Localiser, at the start of every session

Rest with eyes closed and open (individual alpha frequency), disk flicker at the four visual tags, and 40 Hz ASSR.

| version | content | minutes |
| --- | --- | --- |
| short | 1 min rest each, 1 trial per tag, 1 min ASSR | 4 |
| long | 1 min rest each, 2 trials per tag, 2 min ASSR | 6 |

### E1. Vision, from controlled flicker to natural scenes

Question. Does the response to a tag survive the move from a disk to natural scenes, and does the EEG exponent follow the exponent of the scene's dynamics?

| block | tag on | 1/f on | levels |
| --- | --- | --- | --- |
| controlled | disk brightness | disk brightness | tags 7.5, 10, 12, 17.5 Hz, x = 1 or 3 |
| scene, cross-property | brightness (6 %), playback speed or sway | another of brightness, speed, sway and spatial slope | 9 ordered pairs, x = 1 or 3, tag 7.5 or 12 Hz balanced across pairs |
| filmed nature | none | the footage's own dynamics | fire, sea, foliage, 2 min each |

| version | content | minutes with ratings and breaks |
| --- | --- | --- |
| short | 4 disk trials, 6 scene trials at 12 Hz (brightness and speed each carry the tag three times, and brightness, speed and spatial slope each carry the 1/f series once at x = 1 and once at x = 3), two filmed clips of 1 min | 14 |
| long | 8 disk trials, 24 scene trials (each property carries the tag in 6 trials, 30 epochs, and the slope in 6), three filmed clips of 2 min | 40 |

Ratings follow every second scene trial in E1 and E2, which keeps the property blocks under 25 s of rating per minute of stimulus. Responses to motion tags (speed, sway) can appear at the tag frequency and at its second harmonic, because motion energy rises twice per cycle, so the analysis reads both.

The full natural round, ready now, is the embedded-scene part of E1 without the 1/f factor. It can run first and serve as the E1 pilot.

### E2. Sound, from amplitude-modulated noise to recorded surf

Question. Does the steady-state response to amplitude modulation survive embedding in natural sound, does the EEG exponent follow the loudness exponent, and does the EEG track the surf's own wave rhythm?

| block | tag on | 1/f on | levels |
| --- | --- | --- | --- |
| controlled | noise loudness (AM) | noise loudness | rates 4, 7.5, 17.5, 40 Hz, x = 1 or 3 |
| surf, cross-property | one of loudness, timbre, position | another of the three | 6 ordered pairs, x = 1 or 3, rate 7.5 or 40 Hz balanced |
| brook, event density | density or position | the other | x = 1 or 3, rate 7.5 Hz (exploratory) |
| recorded surf | none | the surf's own envelope | 2 recordings, 3 min each (envelope tracking, 0.2 Hz wave rhythm, exponent) |

Position needs headphones, as in the 1/f task.

Auditory responses at 4–17.5 Hz are weaker than SSVEPs and need minutes per rate. The 40 Hz rate gives the reference amplitude. Eyes stay on a fixation cross over a still frame, and saline on the central electrodes improves the signal (Pontifex and Coffman 2023).

| version | trials | minutes with ratings and breaks |
| --- | --- | --- |
| short | 2 AM noise trials at 40 Hz, surf with loudness and position swapping roles (4 trials at 40 Hz), one surf recording of 3 min | 10 |
| long | 8 AM noise trials, 12 surf trials, 4 brook trials, two surf recordings of 3 min | 30 |

### E3. Sound and vision together, with attention

E3a, oscillations. A scene with an embedded visual tag at 12 Hz plays with a sound modulated at a rate in one of four relations to it.

| relation | sound rate | what it tests |
| --- | --- | --- |
| same, 1:1 | 12 Hz | combined response at one frequency, compared with the sum of the unimodal responses |
| 1:2 | 6 Hz | shared harmonic at 12 Hz |
| 2:3 | 8 Hz | shared harmonic at 24 Hz |
| unrelated | 9.25 Hz | separate responses and intermodulation at 2.75 and 21.25 Hz |

The participant attends the picture or the sound in alternating blocks and reports brief targets in the attended stream. Attention raises the steady-state response of the attended modality (Saupe et al. 2009, Keitel et al. 2011), and a shared low rate enhances the response at that rate (Covic et al. 2017). Cross-modal intermodulation is unreliable in EEG (Giani et al. 2012, Lapenta et al. 2023), so it is an exploratory measure and the design is powered on the tag frequencies. The long version adds matched and mismatched pairs (fire picture with fire sound or with surf sound). Unimodal trials in the same session give the baselines.

E3b, 1/f. This is the existing 1/f task in its combined design, with light and loudness following independent exponents while the participant attends one of them. It is the Waschke replication with the scene conditions.

| version | content | minutes |
| --- | --- | --- |
| short | E3a with same and unrelated relations, two attention conditions, 8 trials plus 2 unimodal, and E3b with 2 blocks | 20 |
| long | E3a with all four relations, attention, congruence, 32 trials plus 6 unimodal (35 min); E3b combined design (64 min) | two visits |

### E4. Body coupling, later

Long free exposure (10 min blocks) to filmed and rendered nature with sound, recording EEG, HRV and respiration, to test slow coupling at 0.05–0.4 Hz against shuffled and time-shifted surrogates. This continues the sea-wave pilot and uses what E1 to E3 establish about each signature.

### Running order

| step | content | duration |
| --- | --- | --- |
| now | full natural round (E1 pilot) | 34 min |
| next | short series, E0 + E1 + E2 + E3 short in one visit | about 48 min |
| then | long versions, one experiment per visit (E1, E2, E3a, E3b) | 45–70 min each |

The short series gives SNR per minute for every signature on the Unicorn, which sets the trial counts of the long versions before they are recorded.

## 4. Properties that carry a tag and a 1/f series

Each candidate property was driven by a 10 Hz tag (7.5 and 40 Hz for sound) or by a 1/f series (x = 1 and x = 3) in a rendered water scene (20 s at 120 Hz), in a synthetic brook texture and in a pilot surf recording (40 s). The output was then measured with the toolbox's own descriptors (luminance, frame change, optical-flow speed, curl and divergence, global flow, radial spatial slope, fine detail, and for sound loudness, spectral centroid, onset rate and interaural level difference). A property is useful when its own measure carries the signal and the other measures stay low. For the 1/f series the criterion is the coherence of each measure with the driver over 0.25–3 Hz, where chance is about 0.15 for vision and 0.05 for sound.

![Stimulus properties](stimulus_properties.png)

**Figure.** Rows are the driven property, columns the measure of the result. (a, c) Tag SNR, the amplitude at the tag (or its second harmonic, for motion measures that rectify) over neighbouring bins. (b, d) Coherence of each measure with the 1/f driver (x = 1).

Vision.

- Playback speed carries both signals in every motion measure (tag SNR 200–280, coherence 0.96–0.98) and leaves luminance flat (SNR 2.7, coherence 0.05). It also leaves the per-pixel luminance at 10 Hz at chance, so a response to it is a response to motion. It is the closest to how nature carries 1/f, since wind and current set the speed of matter.
- Spatial slope, the steepness of the frame's spatial spectrum at fixed mean brightness and contrast (scenes grow sharper and rougher, then smoother), carries both signals cleanly in its own measure (SNR 792, coherence 0.98). It also changes fine detail (SNR 187) and moves luminance a little (SNR 13).
- Image shift and the two warps carry the tag strongly, mostly at 20 Hz in motion energy. The rotational and compressive warps raise both curl and divergence, so whole-frame measures cannot tell them apart, and one sway property is enough. A 1/f series on displacement reaches the velocity with an exponent lowered by 2. The sway therefore needs its 1/f series on velocity, which makes it a variant of playback speed in space.
- Brightness carries both signals in luminance and fine detail (SNR 342, coherence 0.97). It stays the reference.
- A travelling band of brightness gives a local oscillation at every pixel (per-pixel SNR 19) with a weaker global one (25). The gain on the scene's main motion mode is weak in every measure (SNR at most 6.6) and is dropped.

Sound.

- Position (left–right balance at constant power) is the cleanest property, with level-difference SNR 88 at 7.5 Hz and 16 at 40 Hz, coherence 1.0, recovered exponents 0.89 and 3.22, and no leak into loudness or timbre.
- Loudness carries the tag well (SNR 41–63), and its 1/f series reaches coherence 0.55–0.57 for x = 1 because the brook and the surf fluctuate in loudness on their own.
- Timbre (power moving between the bands below and above 1.5 kHz at constant total power) carries the tag in the spectral centroid (SNR 21–34) and the 1/f series at coherence 0.36–0.52. On the brook it also moves loudness (SNR 16), because the grains above 1.5 kHz are burstier than the bed below. On the surf it stays clean.
- Event density changes the onset rate (SNR 15) together with the centroid (21) and loudness (12), and its 1/f series reaches coherence 0.19 only. It stays exploratory.

For x = 3, every property keeps the right exponent in its driver-locked part (2.7–3.2) with lower coherence, because a steep series puts most of its power below 0.25 Hz. Verifying x = 3 needs the full 41 s trials.

The E1 scenes therefore use brightness, playback speed, spatial slope and sway (speed in space). The E2 sounds use loudness, timbre and position, with event density as an exploratory block.

A viewing check of the short-series stimuli set the depths by eye. Wave speed carrying the 12 Hz tag under a slow brightness drift looked natural at the tested depths. A 12 Hz brightness pulse looked natural up to 6 % of the frame's brightness (8 % looked like flicker). Spatial slope looked artificial as a 12 Hz tag at every depth down to 0.15, so it carries only the 1/f series, at 0.5. A 12 Hz loudness pulse on the fire sound passed at 15 % and sounded artificial at 25 % and above.

## 5. Decisions for the design

- Exponent levels. x = 1 and x = 3 bracket the natural range measured here (slopes 1.1–3.0) at half the cost of four levels. Four levels (0–3) match Waschke et al. (2021).
- Visual anchor for E3. 12 Hz gave the clearest pilot response for the fire pulse and sits in the alpha band. 17.5 Hz avoids alpha with a weaker expected response.
- Filmed clips. The corpus clips run at 24–30 fps, so on the 120 Hz display each frame holds for 4 or 5 refreshes. Clips with codec peaks need re-encoding all-intra before use, which the corpus excerpts already are.

## Limitations

The footage analysis covers 24 clips of 1–3 minutes, with four or fewer per category, and whole-frame series only. Local rhythms such as one flame or one branch can carry peaks that the frame average hides. The codec filter removes peaks at known codec frequencies, and peaks from other camera sources may remain. Aperiodic fits with and without a knee disagree on several spectra, and the conclusions above hold under both fits. The literature statements on flame physics, ASSR durations and cross-modal intermodulation come from a search of about 20 sources, with several marked unverified in `research_notes/Natural rhythms and audiovisual tagging/notes.md`. Durations are estimates from trial counts and need the short series to confirm SNR per minute on this headset. The property tests use one rendered scene, one synthetic texture and one surf recording, with 20 to 40 s per condition, and the measures are whole-frame or whole-signal descriptors, so properties that differ only locally may look alike.
