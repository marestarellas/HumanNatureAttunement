"""HNA toolbox: coupling between nature stimuli and physiology.

Subpackages: coupling, features, modalities, surrogates, stats, viz, io, dsp.
"""
from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("humannatureattunement")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"
