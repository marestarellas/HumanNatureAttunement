# Reading the rhythms of a stimulus

A clip is read in two steps, and each step is a separate choice.

1. **A measure** turns every frame into one number.
2. **An analysis** reads the rhythms of that series of numbers.

Optical flow is a measure and a spectrum is an analysis, so the two combine.
The spectrum of the flow speed tells how the motion pulses, and the spectrum
of the brightness tells how the light pulses.

## Step 1, the measure

`HNA.signals.describe(path)` returns every measure as a `Signal`.
`HNA.signals.VIDEO_FAMILIES` groups them by what they respond to.

| Family | Measures | Responds to |
| --- | --- | --- |
| light | `luminance` | the amount of light in the frame |
| colour | `red_mean`, `green_mean`, `blue_mean`, `saturation` | tint and colour strength |
| texture | `spatial_std` (contrast), `edge_density`, `spatial_psd_slope`, `glcm_contrast`, `patch_entropy`, `fractal_dim` | how sharp, fine or busy the image is |
| motion energy | `frame_diff` | how much the image changes from one frame to the next |
| flow | `flow_mag_mean`, `flow_u_mean`, `flow_v_mean`, `flow_dir_entropy`, `flow_curl_abs_mean` | speed, direction and swirl of the movement |
| pattern | `spatial_fft_peak_k`, `spatial_fft_anisotropy` | size and orientation of the dominant spatial pattern |

Motion energy and flow answer different questions. Motion energy rises when
anything changes, including a change of light with nothing moving. Flow
follows displaced structure, and it gives a direction.

## Step 2, the analysis

`HNA.core.rhythm` holds the parts, and each can be swapped.

| Part | Function | Choices |
| --- | --- | --- |
| Spectrum | `spectrum(x, fs, method)` | `periodogram` (finest frequency resolution), `welch` (averaged windows), `multitaper` (steady values on one short signal) |
| 1/f part | `aperiodic(spec, band, method)` | `linear`, `robust` (peaks left out of the fit), `fooof` |
| Peaks | `spectral_peaks(spec, fit)` | peaks above the 1/f part, tested against chi-square noise |
| Known frequencies | `sine_fit(x, fs, freqs)` | amplitude, phase and share of variance at exact frequencies |
| All of the above | `retrieve(x, fs, asked)` | slope from the multitaper spectrum, peaks from the periodogram |

`register_spectrum` and `register_aperiodic` add a method under a name.

```python
from HNA.signals import describe, rhythms, rhythm_table, region_agreement

clip = describe("stream.mp4")
rhythms(clip["luminance"], asked=(0.3,))        # slope, peaks, the asked frequency
rhythm_table(clip, asked=(0.3,))                # the same for every measure, one row each
region_agreement("stream.mp4", asked=(0.3,))    # whole frame against a 3 x 3 grid
```

`profile` and `fingerprint` carry the same keys (`beta_floor`, `n_peaks`,
`peak1_hz`, `peak1_db`, and `at_<hz>.present` with `asked`), so
`describe_folder` puts them in the table of a whole folder.

## Other analyses already in the toolbox

| Question | Tool |
| --- | --- |
| Does the clip follow its driver | `rhythm_table(..., driver=...)` for the correlation and lag, `HNA.couple` for coherence and phase locking, `HNA.core.surrogates` (`frequency_shift`) for the null |
| Does a rhythm exist locally while the frame mean stays flat | the per-pixel spectrum (`pixel.breathing_peak_hz`, `pixel.coherence_index` in the fingerprint) and `region_agreement` |
| How irregular is the series | DFA exponent, multiscale entropy and permutation entropy in `profile` |
| Does the rhythm change over the clip | `peak_stability` and the windowed extractors of `HNA.modalities.video` |

## Whole frame and regions

The whole-frame measures are the default description of a clip.
`region_agreement` is a check on them. It compares the whole frame with the
tiles of a grid and reports, per measure, the share of tiles that hold each
asked frequency, the spread of the 1/f slope across tiles, and `sync`, the
agreement of phase across tiles. A shared pulse of light gives a `sync` near
1. A wave that crosses the frame pulses in every tile with shifted phases,
so `sync` falls and the whole-frame amplitude shrinks.

## How long a clip has to be

Checked on synthetic noise with a known slope, at 24 frames per second, with
the default settings of `retrieve`.

| Duration | SD of the fitted slope | Tones of amplitude 1 and 0.7 on pink noise of SD 1 |
| --- | --- | --- |
| 16 s | 0.15 | 0.3 Hz found in 14 of 30 series, 0.5 Hz in 8 of 30 |
| 60 s | 0.09 | both found in 30 of 30 |
| 180 s | 0.07 | (same) |

The slope band starts at three cycles per clip, so a 16 s clip is fitted from
0.19 Hz and a 60 s clip from 0.05 Hz.

## Limitations

- The peak test starts from a straight 1/f part and raises it where the
  spectrum lies above the line over a decade. A spectrum with a sharper
  bend raises the count of peaks near the bend.
- Noise alone gave up to 0.04 peaks per series at `alpha=0.01`, above the
  nominal rate, because the floor is itself an estimate.
- A measure that responds unevenly to a property adds harmonics and sums of
  the driving frequencies. `retrieve` names them in `extra`.
- Flow is computed on a reduced image (192 pixels on the long side by
  default), so structure finer than about two pixels of that image is read
  as change of brightness.
