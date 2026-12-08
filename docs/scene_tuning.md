# Rendered scenes against filmed footage

The fire and tree scenes are tuned so that their light and motion have the
rhythms of filmed footage of the same thing. This page gives the reference,
the settings that changed and the measures after the change.

## Reference

`HNA.generation.reference.FILMED` holds medians and quartiles over 30 openly
licensed filmed clips (Internet Archive, Creative Commons or public domain)
in five families: sea (10), fire (5), foliage (5), flowing water (4), rain
and snow (6). Each clip is an excerpt without scene changes at 320 px,
measured in 60 s segments.

Eleven measures are compared. For motion energy (mean absolute frame
difference) they are the share of power at 0.1 to 0.5 Hz, 0.8 to 2 Hz, 1 to
4 Hz, 4 to 8 Hz and 8 to 13 Hz, and the 1/f exponent. For the mean light of
the frame they are the share at 0.1 to 0.5 Hz, 1 to 4 Hz, 4 to 8 Hz and 8 to
13 Hz, and the 1/f exponent.

```python
from HNA.generation.reference import compare_to_filmed
compare_to_filmed("fire.mp4", "fire")      # value, filmed median, quartiles, inside
```

## Settings

| Scene | Parameter | Before | Now |
| --- | --- | --- | --- |
| campfire | `puff_depth`, `puff_jitter` | 0.35, 0.10 | 0.15, 0.30 |
| campfire | `sway`, `flicker` | 0.06, 0 | 0.04, 1.0 |
| fireplace | `puff_depth`, `puff_jitter` | 0.30, 0.08 | 0.05, 0.35 |
| fireplace | `sway`, `flicker` | 0.025, 0 | 0.05, 1.0 |
| candle | `puff_depth`, `sway`, `flicker` | 0.30, 0.05, 0 | 0, 0.08, 0.4 |
| single tree, grove | wind `turbulence` | 0.30, 0.32 | 0.7 |
| single tree, grove | `twig_hz`, leaf `flutter` | 5, 1.0 | 3, 0.2 |

The earlier settings stay available as `campfire_regular`,
`fireplace_regular`, `candle_regular`, `single_tree_fluttering` and
`grove_fluttering`. They give a scene with one clear fast rhythm, about 2 Hz
of puffing for the campfire and 4 to 13 Hz of leaf flutter for the trees.

## Measures

60 s clips at 320 x 180, 30 frames per second. "Inside" counts the measures
between the filmed quartiles, out of 11. "Distance" is the mean gap to the
filmed median in units of the interquartile range (log scale for shares).

| Preset | Inside, before | Inside, now | Distance, before | Distance, now |
| --- | --- | --- | --- | --- |
| campfire | 2 | 5 | 1.45 | 0.60 |
| fireplace | 0 | 6 | 1.56 | 0.48 |
| candle | 1 | 4 | 1.84 | 0.94 |
| single tree | 3 | 7 | 2.10 | 0.67 |
| grove | 2 | 6 | 5.37 | 3.41 |
| canopy close-up (unchanged) | 4 | 4 | 1.03 | 1.03 |

Motion energy, as an example of what moved.

| Preset | 4 to 8 Hz share | 8 to 13 Hz share | 1/f exponent |
| --- | --- | --- | --- |
| filmed fire (median, quartiles) | 0.086 (0.066 to 0.115) | 0.045 (0.044 to 0.121) | 0.79 (0.64 to 0.98) |
| fireplace, before | 0.442 | 0.018 | -0.17 |
| fireplace, now | 0.151 | 0.126 | 0.60 |
| filmed foliage (median, quartiles) | 0.030 (0.024 to 0.060) | 0.055 (0.015 to 0.152) | 1.31 (1.04 to 1.32) |
| single tree, before | 0.236 | 0.296 | 0.42 |
| single tree, now | 0.044 | 0.041 | 1.31 |

## Sea

The sea keeps its settings. Its motion depends on the wave components the
user chooses, and no mix of components moved it closer to filmed sea than the
swell-plus-chop mix of the gallery views (5 of 11 measures inside, distance
0.53). In every mix 43 to 84% of the motion energy sits at 0.1 to 0.5 Hz,
against 30% in filmed sea (11 to 38%), and the 1/f exponent of motion energy
is near 2.2 against 1.03. A slow modulation of the swell amplitude
(`sea.macros.wave_groups` with a 1/f driver below 0.08 Hz) left the distance
at 0.48 to 0.53.

The sky light of the sea now follows a scored sun (see the changelog).

## Limitations

- The filmed reference has 4 to 10 clips per family. 15 of the 24 Internet
  Archive sources keep peaks of their video codec, which raise the filmed
  shares at 4 to 13 Hz, and filmed clips include camera noise and exposure
  changes that a render lacks.
- The light of the campfire and the candle at 8 to 13 Hz stays just below
  the filmed range (shares of 0.004 against a lower quartile of 0.005).
- All four light measures of the grove stay outside the range of filmed
  foliage, which gives its distance of 3.41. The single tree has 7% of its
  light power at 0.1 to 0.5 Hz, against 22 to 31% in filmed foliage.
- The candle is compared with the fire family, which holds two filmed
  candles among five clips.
- Tuning used one seed and clips of 40 to 60 s.
