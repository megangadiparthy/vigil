"""Vigil: personal-baseline early warnings from wearable data."""

from .detect import DetectorConfig, detect
from .metrics import METRICS

__all__ = ["DetectorConfig", "detect", "METRICS"]
__version__ = "0.1.0"
