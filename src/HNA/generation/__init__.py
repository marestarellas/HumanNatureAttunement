"""Parameter-controlled stimulus generation.

A stimulus is a scene, a driver and a channel. The driver is a time series
(``HNA.generation.drivers``: sinusoids, tagging tones, breathing pacers,
1/f^beta noise, wind turbulence, keyframes, recorded signals). A ``Score``
(``HNA.generation.score``) binds drivers to the parameters they move. The
same score renders offline, applies to filmed footage, drives a
presentation loop frame by frame, or exports per-frame values for a game
engine or TouchDesigner.

- ``HNA.generation.sea``: FFT ocean (Tessendorf, Phillips spectrum). The
  peak wave frequency ``f_p_hz`` sets the wave spectrum, scores move light,
  wind-driven waves, foam and camera, and paired audio can be rendered from
  the same wave field. ``sea.macros`` names tracks by what a viewer sees.
- ``HNA.generation.channels``: image tracks (gain, warmth, contrast,
  saturation, whole frame or regional) and playback speed, for rendered
  or filmed video.
- ``HNA.generation.validate``: reads a clip back and checks it against its
  score (correlation with the driver, spectral peaks, 1/f exponent).
- ``HNA.generation.video_io``: ffmpeg writer with playable (H.264) and
  lossless (FFV1, H.264 CRF 0) presets.

Rendering to video needs OpenCV (``pip install humannatureattunement[video]``),
and the ffmpeg presets need ffmpeg on PATH.
"""
from .drivers import (Driver, Constant, Sine, Square, Tones, Chirp, Pacer,
                      PowerLawNoise, WindTurbulence, Keyframes, Recorded,
                      Sum, Product, Affine, Clip, Delay, as_driver,
                      driver_from_dict, ssvep_frequencies, is_frame_locked)
from .score import Track, Score, write_sidecar, read_sidecar

__all__ = [
    "Driver", "Constant", "Sine", "Square", "Tones", "Chirp", "Pacer",
    "PowerLawNoise", "WindTurbulence", "Keyframes", "Recorded",
    "Sum", "Product", "Affine", "Clip", "Delay", "as_driver",
    "driver_from_dict", "ssvep_frequencies", "is_frame_locked",
    "Track", "Score", "write_sidecar", "read_sidecar",
]
