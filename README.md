# Human-Firearm Pair Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Backbone](https://img.shields.io/badge/Backbone-ResNet--18%20Saliency--CNN-005A9C)
![CI](https://github.com/tastangh/human-firearm-pair-detection-/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)

Saliency-guided ResNet-18 carrier-interaction detector that classifies whether a detected human is carrying a detected firearm using union Pair Bounding Boxes (PBB, `224x224`) fused with 2-channel spatial attention masks (human + firearm) and an auxiliary mask-reconstruction loss (`lambda=0.5`). Evaluates RGB vs. YCbCr color spaces across `5,186` training pairs and `1,267` held-out test pairs (`456 not_carrier`, `811 carrier`) with per-weapon max-out suppression.

## Visual Proof

### RGB vs. YCbCr Benchmark (`n=1,267` Test Pairs, Full-System `AP_hold`)
![RGB vs YCbCr Benchmark](docs/assets/rgb-vs-ycbcr-benchmark.png)

### YCbCr Saliency-CNN Training Curves (Best Full-System `AP_hold = 0.7877`)
![YCbCr Training Curves](docs/assets/training-curves-ycbcr.png)

## System Architecture

```mermaid
flowchart LR
    A["Human & Firearm Detections<br/>Parsed Annotations (5,186 / 1,267)"] --> B["PairBoxBuilder<br/>Union PBB (224x224) + 2-Ch Mask"]
    B --> C["ResNet-18 Saliency-CNN<br/>RGB or YCbCr + Mask Reconstruction"]
    C --> D["Max-Out Suppression<br/>Top Carrier per Firearm"]
    D --> E["Metrics & CLI<br/>Accuracy, F1, AP_hold (mAP@0.50)"]
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── data/
│   ├── test_annotations_parsed.csv       # 1,267 test human-weapon pairs
│   └── train_annotations_parsed.csv      # 5,186 train human-weapon pairs
├── docs/assets/
│   ├── rgb-vs-ycbcr-benchmark.png
│   └── training-curves-ycbcr.png
├── src/pair_detection/
│   ├── __init__.py
│   ├── annotations.py
│   ├── cli.py
│   ├── config.py
│   ├── geometry.py
│   └── torch_model.py
├── tests/
│   └── test_geometry.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -e .
pytest -v

# Audit parsed train/test annotations and verify PBB spatial mask generation
PYTHONPATH=src python3 -m pair_detection.cli

# Optional PyTorch training/evaluation dependencies
pip install -e ".[torch]"
```

## Verified Results & Benchmarks

Evaluated on `1,267` held-out test pairs (`456 not_carrier`, `811 carrier`) with human detection threshold `0.7`, weapon threshold `0.5`, IoU matching `0.5`, and per-weapon max-out suppression:

| Color Space | Checkpoint Epoch | Test Acc | Macro-F1 | Carrier Recall | `AP_hold (mAP@0.50)` | `mAR@100` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGB** | 18 (`val_loss=0.1653`) | **94.40%** | **0.9387** | 96.67% | 0.7677 | 0.9100 |
| **YCbCr** | 11 (`val_loss=0.1768`) | 93.21% | 0.9242 | **98.03%** | **0.7877** | **0.9125** |

## Limitations

- **Ground-Truth Weapon Boxes in Full-System AP:** The archived `AP_hold` runs used Faster R-CNN person detections (`thr=0.7`) paired with ground-truth weapon boxes (`GT Weapons Used: True`), isolating interaction-pairing accuracy from upstream weapon-detector recall.
- **Image Corpus & Weights Excluded:** Raw dataset images and `.pth` checkpoints are excluded from git; CI validates PBB union geometry, 2-channel spatial mask generation, max-out suppression, and annotation CSV integrity.

## License

No `LICENSE` file is currently present in this repository. All rights remain with the author unless an open-source license is added.
