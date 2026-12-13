"""Configuration dataclasses for human-firearm pair detection."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PairDetectionConfig:
    """ROI, color space, and detection threshold parameters."""

    train_csv: Path = Path("data/train_annotations_parsed.csv")
    test_csv: Path = Path("data/test_annotations_parsed.csv")
    roi_size: tuple[int, int] = (224, 224)
    color_space: str = "YCbCr"
    human_det_threshold: float = 0.7
    weapon_det_threshold: float = 0.5
    iou_threshold: float = 0.5
    lambda_reconstruction: float = 0.5
