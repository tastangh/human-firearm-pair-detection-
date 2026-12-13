"""Bounding box geometry, union Pair Bounding Box (PBB), IoU, and 2-channel saliency masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def union(self, other: "BoundingBox") -> "BoundingBox":
        return BoundingBox(
            x1=min(self.x1, other.x1),
            y1=min(self.y1, other.y1),
            x2=max(self.x2, other.x2),
            y2=max(self.y2, other.y2),
        )

    def iou(self, other: "BoundingBox") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        denom = self.area + other.area - inter
        return inter / denom if denom > 0.0 else 0.0


class PairBoxBuilder:
    """Constructs normalized union PBB crops and 2-channel binary spatial attention masks."""

    def __init__(self, roi_size: tuple[int, int] = (224, 224)) -> None:
        self.roi_h, self.roi_w = roi_size

    def build_attention_masks(self, human: BoundingBox, weapon: BoundingBox) -> np.ndarray:
        """Return a (2, H, W) float32 tensor marking human (ch 0) and weapon (ch 1) inside the union PBB."""
        pbb = human.union(weapon)
        masks = np.zeros((2, self.roi_h, self.roi_w), dtype=np.float32)
        if pbb.width <= 0.0 or pbb.height <= 0.0:
            return masks

        for ch, box in enumerate((human, weapon)):
            x1 = int(np.clip(np.floor((box.x1 - pbb.x1) / pbb.width * self.roi_w), 0, self.roi_w))
            x2 = int(np.clip(np.ceil((box.x2 - pbb.x1) / pbb.width * self.roi_w), 0, self.roi_w))
            y1 = int(np.clip(np.floor((box.y1 - pbb.y1) / pbb.height * self.roi_h), 0, self.roi_h))
            y2 = int(np.clip(np.ceil((box.y2 - pbb.y1) / pbb.height * self.roi_h), 0, self.roi_h))
            masks[ch, y1:y2, x1:x2] = 1.0
        return masks

    @staticmethod
    def max_out_scores(scores: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
        """Apply per-weapon max-out suppression keeping the highest-scoring carrier per weapon ID."""
        best_per_weapon: dict[int, tuple[int, int, float]] = {}
        for human_id, weapon_id, score in scores:
            prev = best_per_weapon.get(weapon_id)
            if prev is None or score > prev[2]:
                best_per_weapon[weapon_id] = (human_id, weapon_id, score)
        return list(best_per_weapon.values())
