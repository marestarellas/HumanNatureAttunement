# Shallow-water caustics in the HNA water renderer

Technical summary of how the HNA toolbox renders clear shallow water over a substrate, with stable caustic networks and refracted, reflecting surfaces. The code is `src/HNA/generation/water/__init__.py` on the `toolbox` branch of `marestarellas/HumanNatureAttunement` (v0.13.0, commit 01c20f3). It is plain numpy and OpenCV on the CPU, one frame at a time, and every step maps directly to a GPU shader.

## Pipeline per frame

1. Surface slopes from a spectral wave field
2. Caustics by forward ray splatting onto the bed
3. Bed seen through the surface (refraction)
4. Absorption and in-scattering with depth
5. Reflection of sky, clouds and canopy (Fresnel), plus sun glints
6. Tone mapping, then downsampling from a 1.5× supersampled grid

## 1. Surface

The surface is a periodic height field built in the Fourier domain (`np.fft.rfft2` half-plane). Only the slopes are ever needed, so the renderer computes them directly as `hx = irfft2(i·kx·c)` and `hy = irfft2(i·ky·c)`.

Four bands of random complex amplitudes `c(k)`:

| band | centre wavenumber | shape | role |
| --- | --- | --- | --- |
| travelling ripples | `kp = 2π / ripple_cm` | log-normal in k (width from `ripple_range`), × k^-1.5, directional spread around the current | the main caustic scale |
| standing ripples | same as above, independent draw | same | the part that stays in place |
| swell | kp / 5 | log-normal, isotropic | slow large undulations that bend the network |
| micro | 4 kp | log-normal, directional | fine capillary trains, only inside drifting zones |

Each band is normalised to unit RMS slope, then scaled by `steepness` and by its own weight (`swell`, `micro`). Wavenumbers above 0.45 π per pixel are zeroed to avoid aliasing on the pixel grid.

**Time evolution.** Each component advances with the capillary–gravity dispersion relation `ω = sqrt((g k + σ k³) tanh(k d))`, with σ = 7.3e-5 m³/s² and d the mean depth. Two changes make it look right on screen.
- A global `tempo` factor (0.08 for granite ripples, 0.15 by default) slows the waves. Free centimetre ripples move near 8 Hz, which reads as flicker at 30–60 fps.
- Above `kp`, ω grows as sqrt(k) instead of k^1.5, so fine trains glide instead of buzzing.

Wave time is integrated (`clock = cumsum(tempo)/fps`), so a tempo that varies over time stays smooth.

**Standing versus travelling.** This mix is the main reason the patterns look solid. A fraction `standing` of the energy (0.65 for granite ripples) keeps its phase in place and only wobbles slowly. Each component gets a phase offset `0.7·sin(2π f t + φ)` with f drawn between 0.05 and 0.3 Hz. The rest travels with phase `exp(-i(±ω·clock + k·u·drift·shift))`, a random sign per component, and a pattern drift of only 5–8% of the current speed. Over a stream bed, the real caustic net stays anchored to the rocks and breathes, which this reproduces.

**Spatial structure.**
- *Patchiness:* calm and rough zones. A 1/f³ noise envelope multiplies the ripple slopes and drifts with the current at 0.35 of its speed.
- *Warp:* the ripple slope field is remapped through a smooth displacement field of about 0.45 stone sizes. That bends the pattern around the stones and ties it to the substrate.
- *Micro zones:* the capillary trains appear only where a second drifting noise exceeds a threshold.
- *Shore damping:* slopes fade to zero where the depth drops below 35% of the mean.

## 2. Caustics

Caustics come from a forward splat of light rays, a light form of photon mapping. Each surface pixel sends 4 jittered rays (offsets ±0.25 px). Under the small-angle approximation of refraction, a ray lands on the bed displaced by

`displacement_px = depth · (1 − 1/n) / pixel_size · slope`,  with n = 1.333.

Each ray deposits weight 1, split bilinearly over the 4 bed pixels around its landing point and accumulated with `np.bincount`. That is 16 scatter passes per frame on a wrapping grid. The result, divided by 4, is the irradiance on the bed with mean 1. Where rays converge it rises above 1 (the bright lines and cusps), and between them it falls below 1.

Then:
- The irradiance map is blurred by `σ = 0.9 px + 0.0045 · mean depth in pixels`. The sun's angular size and the water depth soften the lines, and deeper water gives wider, softer caustics.
- `caustics` sets the strength, `1 + s·(c − 1)`.
- The sun term uses `caustic^1.25`, a slight extra contrast that sharpens the bright filaments.

**Why it looks solid and physical.** Splatting conserves energy, so the network has true focal lines and cusps rather than a scrolling texture. The local depth comes from the substrate's height map, so caustics are sharp and bright over raised stones and wider in hollows. Together with the standing fraction, this keeps the network attached to the bed.

**Equivalent for a shader.** The same irradiance equals the ratio of surface area to bed area, `I = 1 / |det(J)|`, with `J = I + a·∇(hx, hy)` and `a = depth·(1−1/n)`. It can be computed per pixel from the slope derivatives, with no scatter. Alternatively, rasterise the displaced surface grid into a float target with additive blending, which is the GPU version of the splat. The Jacobian form needs clamping near the cusps, where the determinant approaches zero.

## 3. Bed seen through the surface

Each output pixel samples the bed at `(x + a·hx, y + a·hy)`, the same refraction displacement in the viewing direction. The albedo, the caustic map and the depth map are all sampled through this one displacement, so stones stretch and wobble consistently with the light on them.

## 4. Absorption and scattering

- Path length `path = 2.2 · depth / visibility_m`.
- Per-channel transmission `exp(−path · [1.6, 0.75, 0.55])`, so red is absorbed first.
- In-scattered veil `tint · (1 − e^(−path)) · (0.6·sky + 0.7·sun·glow)`, where `glow` is a wide blur of the caustic map. The water column visibly catches the focused light.
- Bed lighting `sky·0.45·sky_colour + sun·sun_colour·caustic^1.25`, where sun means intensity × sin(elevation).

## 5. Reflection and glints

- **Normal and Fresnel.** The normal from the slopes is `(−hx, −hy, 1)/norm`, with the camera tilted by `view_angle_deg`. Fresnel uses Schlick, `0.02 + 0.98·(1 − n·v)^5`.
- **Environment.** The reflected vector picks a sky gradient. Cloud and canopy textures (1/f³ noise, 512²) are looked up at `slope · env_scale`, so the mirrored scene sweeps as the surface tilts. `env_scale` sets how fast it sweeps.
- **Sun glints.** Two specular lobes, `rs^500 · 40 + rs^60 · 0.5`. The first gives sharp sparkles, the second a soft sheen.
- **Composite.** `(1 − F)·below + F·environment + glints`.

## 6. Substrates

The bed is procedural or comes from an image. Each kind gives an albedo and a height map in 0..1, and the height map drives the local depth through `relief`.
- **Pebbles:** jittered Voronoi cells with dome heights and dark gaps.
- **Granite and slate:** layered 1/f³ fBm patches from a palette, plus a fine speckle (granite speckle ×0.65 to ×1.35).
- **Sand:** two-tone fBm with darker large-scale patches.
- **Image:** any photo, its luminance blurred into a height map.

An optional bank raises rock out of the water along one side, wet and dark near the waterline.

## 7. Output

- The renderer works at 1.5× the output resolution ("standard" quality), then downsamples with area averaging. Combined with the 4-ray jitter, this removes speckle from the splat.
- Tone mapping applies a highlight shoulder `x / (1 + 0.35·max(x − 0.8, 0))`, then gamma 2.2, then a mild contrast lift.

## Parameters of the "granite ripples" look

```
Water: depth 0.09 m, ripple 2.8 cm, ripple_range 2.6, steepness 0.19, flow 0.4 m/s at 25°,
       standing 0.65, swell 0.6, micro 0.15, patchiness 0.6, warp 0.8, tempo 0.08, drift 0.05
Light: sun 1.5 (elevation 55°, azimuth 35°), sky 0.16, reflection 1.0, glints 0.6, view tilt 35°
Bottom: granite, stones 5 cm, relief 0.5; frame width 0.42 m
```

The look depends most on these settings:
- **Ripple size against depth.** Caustics focus when `depth·(1−1/n)·slope curvature ≈ 1`. Shallow water with steep short ripples gives tight bright nets, and deeper water gives wide soft ones.
- **The standing fraction:** 0.5–0.75 makes the net hold in place.
- **The tempo:** 0.08–0.15 keeps motion slow and liquid.
- **The warp:** about 0.8 makes the net follow the stones.

## Limitations

- **Small angles.** Refraction uses the small-angle displacement, and the sun direction only scales intensity. Caustics are not offset by a low sun, and there is no shadowing by the relief.
- **One bounce.** Light refracts once onto a single bed layer. There are no secondary caustics on raised rock faces and no light from the bed reaching the surface from below.
- **Painted reflections.** The environment is a procedural sky and noise textures, not a ray-traced scene.
