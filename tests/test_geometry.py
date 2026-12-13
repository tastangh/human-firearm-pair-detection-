"""Unit tests for PBB geometry, spatial masks, max-out suppression, and annotations."""

from pathlib import Path

from pair_detection.annotations import PairAnnotationLoader
from pair_detection.cli import main as cli_main
from pair_detection.geometry import BoundingBox, PairBoxBuilder


def test_union_iou_and_attention_masks() -> None:
    h = BoundingBox(0, 0, 100, 200)
    w = BoundingBox(50, 50, 150, 100)
    pbb = h.union(w)
    assert (pbb.x1, pbb.y1, pbb.x2, pbb.y2) == (0, 0, 150, 200)
    assert 0.1 < h.iou(w) < 0.2

    masks = PairBoxBuilder((100, 150)).build_attention_masks(h, w)
    assert masks.shape == (2, 100, 150)
    assert masks[0].sum() > masks[1].sum() > 0


def test_max_out_keeps_highest_score_per_weapon() -> None:
    kept = PairBoxBuilder.max_out_scores([(0, 10, 0.4), (1, 10, 0.9), (2, 11, 0.7)])
    assert sorted(kept) == [(1, 10, 0.9), (2, 11, 0.7)]


def test_annotation_counts_and_cli() -> None:
    tr = PairAnnotationLoader.summarize(Path("data/train_annotations_parsed.csv"))
    te = PairAnnotationLoader.summarize(Path("data/test_annotations_parsed.csv"))
    assert tr.total_pairs == 5186
    assert te.total_pairs == 1267
    assert cli_main([]) == 0
