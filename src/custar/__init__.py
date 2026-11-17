"""GPU port of the STAR RNA-seq aligner, with the same output as STAR 2.7.2a."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("custar")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"
