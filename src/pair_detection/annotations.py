"""Annotation CSV loader and dataset summary statistics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pair_detection.geometry import BoundingBox


@dataclass(frozen=True)
class AnnotationStats:
    total_pairs: int
    carriers: int
    not_carriers: int
    mean_hw_iou: float


class PairAnnotationLoader:
    """Loads parsed human-weapon pair annotations from CSV."""

    @staticmethod
    def summarize(csv_path: Path) -> AnnotationStats:
        df = pd.read_csv(csv_path)
        carriers = int((df["label"] == 1).sum())
        not_carriers = int((df["label"] == 0).sum())
        ious = [
            BoundingBox(r.human_x1, r.human_y1, r.human_x2, r.human_y2).iou(
                BoundingBox(r.weapon_x1, r.weapon_y1, r.weapon_x2, r.weapon_y2)
            )
            for r in df.itertuples(index=False)
        ]
        return AnnotationStats(
            total_pairs=len(df),
            carriers=carriers,
            not_carriers=not_carriers,
            mean_hw_iou=sum(ious) / len(ious) if ious else 0.0,
        )
