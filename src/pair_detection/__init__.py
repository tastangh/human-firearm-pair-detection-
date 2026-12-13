"""Human-firearm carrier pair geometry, spatial saliency masks, and annotation utilities."""

from pair_detection.annotations import AnnotationStats, PairAnnotationLoader
from pair_detection.config import PairDetectionConfig
from pair_detection.geometry import BoundingBox, PairBoxBuilder

__all__ = [
    "AnnotationStats",
    "BoundingBox",
    "PairAnnotationLoader",
    "PairBoxBuilder",
    "PairDetectionConfig",
]
