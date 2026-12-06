"""hna_pilot: code specific to the HNA pilot study (n=5, sea-coast field recordings).

Modules
  io          raw-data loaders for the pilot recorder's per-channel CSVs and the TASCAM audio
  triggers    trigger alignment and RS1 / conditions / RS2 annotation
  conditions  condition palette, order and segment extraction

Methods (coupling, features, surrogates, stats, plotting style) come from the
HNA toolbox, installed at the version pinned in pyproject.toml.
"""
from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("hna-pilot")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"
