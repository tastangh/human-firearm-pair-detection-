"""CLI for auditing parsed human-firearm pair datasets and verifying PBB mask generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from pair_detection.annotations import PairAnnotationLoader
from pair_detection.geometry import BoundingBox, PairBoxBuilder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pair-detection",
        description="Audit human-firearm pair annotations and test PBB spatial attention masks.",
    )
    parser.add_argument("--train-csv", type=Path, default=Path("data/train_annotations_parsed.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test_annotations_parsed.csv"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for split_name, path in [("Train", args.train_csv), ("Test", args.test_csv)]:
        st = PairAnnotationLoader.summarize(path)
        print(
            f"[{split_name:<5}] pairs={st.total_pairs:>4} carriers={st.carriers:>4} "
            f"not_carriers={st.not_carriers:>4} mean_hw_iou={st.mean_hw_iou:.4f}"
        )

    builder = PairBoxBuilder((224, 224))
    masks = builder.build_attention_masks(BoundingBox(10, 20, 110, 220), BoundingBox(80, 90, 140, 130))
    print(f"Sample PBB mask tensor shape={masks.shape}, human_fill={masks[0].mean():.3f}, weapon_fill={masks[1].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
