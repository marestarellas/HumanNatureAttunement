"""Parameter-controlled stimulus generation.

Each subpackage renders reproducible clips whose temporal and spatial
properties are set by explicit parameters, so the same quantities can be
measured back with ``HNA.modalities.video`` and coupled to physiology.

- ``HNA.generation.sea``: FFT ocean (Tessendorf) with a Pierson-Moskowitz /
  JONSWAP spectrum. The peak wave frequency ``f_p_hz`` sets the dominant
  temporal rhythm of the clip, and paired audio can be rendered from the
  same wave field.

Rendering to mp4 needs OpenCV (``pip install humannatureattunement[video]``).
"""
