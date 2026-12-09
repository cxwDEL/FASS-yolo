# FASS-yolo (Anonymous Code Release for Peer Review)

> **Double-Blind Review Notice**: This repository has been anonymized for peer review. Author names, affiliations, contact details, and non-anonymous links will be added upon acceptance.

This repository provides the official PyTorch implementation of **FASS-yolo** built upon the Ultralytics YOLO11 framework for UAV aerial object detection.

## Core Modules & Architecture

The full **FASS-yolo** architecture is defined in [`ultralytics/cfg/models/11/FASS-yolo.yaml`](ultralytics/cfg/models/11/FASS-yolo.yaml) and integrates four custom modules:

| Module | Description | Implementation |
| :--- | :--- | :--- |
| **SSF** (`SSF_3`, `SSF_2`, `SSF_1`, `SSF`) | Scale-Sensitive Feature extraction with channel & spatial attention | `ultralytics/nn/modules/conv.py` |
| **PRFB** | Progressive Receptive Field Block | `ultralytics/nn/modules/conv.py` |
| **GCD** | Grouped Convolution Downsampling (deep semantic stage) | `ultralytics/nn/modules/conv.py` |
| **FAD** | Frequency-Aware Downsampling (shallow/mid stages) | `ultralytics/nn/modules/block.py` |

All custom modules are registered in `ultralytics/nn/modules/__init__.py` and `ultralytics/nn/tasks.py`.

### Ablation Configurations

To facilitate full reproducibility of the ablation study, all model configurations are included under `ultralytics/cfg/models/11/`:

| Configuration | Base | FAD | GCD | PRFB | SSF | YAML File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline (YOLO11m) | ✓ | ✗ | ✗ | ✗ | ✗ | `ultralytics/cfg/models/11/yolo11m.yaml` |
| + FAD | ✓ | ✓ | ✗ | ✗ | ✗ | `ultralytics/cfg/models/11/yolo11m-fad.yaml` |
| + FAD + GCD | ✓ | ✓ | ✓ | ✗ | ✗ | `ultralytics/cfg/models/11/yolo11m-fad-gcd.yaml` |
| + FAD + GCD + PRFB | ✓ | ✓ | ✓ | ✓ | ✗ | `ultralytics/cfg/models/11/yolo11m-fad-gcd-prfb.yaml` |
| **Full Model (FASS-yolo)** | ✓ | ✓ | ✓ | ✓ | ✓ | `ultralytics/cfg/models/11/FASS-yolo.yaml` |

## Installation

Please follow the standard Ultralytics YOLO11 environment setup (Python >= 3.9, PyTorch with CUDA):

```bash
conda create -n fass-yolo python=3.10 -y
conda activate fass-yolo
pip install -r requirements.txt
pip install -e . --no-deps
```

## Dataset Preparation

### 1. VisDrone2019-DET
Place the VisDrone2019-DET splits under `./datasets/VisDrone2019-DET/`:

```text
datasets/VisDrone2019-DET/
├── VisDrone2019-DET-train/
│   ├── images/
│   └── annotations/
├── VisDrone2019-DET-val/
│   ├── images/
│   └── annotations/
└── VisDrone2019-DET-test-dev/
    ├── images/
    └── annotations/
```

Convert annotations to YOLO format:
```bash
python scripts/visdrone2yolo.py --root ./datasets/VisDrone2019-DET
```

### 2. UAVVaste
Place the raw UAVVaste dataset under `./datasets/UAVVaste/` and convert it to YOLO format:
```bash
python scripts/convert_uavvaste_to_yolo.py
```

Update `path` in `ultralytics/cfg/datasets/VisDrone.yaml` or `ultralytics/cfg/datasets/UAVVaste.yaml` if your datasets are stored in a different location.

## Training

Download the official `yolo11m.pt` pretrained weights (or pass `--weights ""` to train from scratch), then run:

```bash
# Train FASS-yolo on VisDrone2019-DET
python train.py \
  --model ultralytics/cfg/models/11/FASS-yolo.yaml \
  --data ultralytics/cfg/datasets/VisDrone.yaml \
  --weights yolo11m.pt \
  --epochs 300 --batch 8 --imgsz 640 --patience 40 --device 0 --name FASS-yolo_visdrone

# Train FASS-yolo on UAVVaste
python train.py \
  --model ultralytics/cfg/models/11/FASS-yolo.yaml \
  --data ultralytics/cfg/datasets/UAVVaste.yaml \
  --weights yolo11m.pt \
  --epochs 300 --batch 8 --imgsz 640 --patience 40 --device 0 --name FASS-yolo_uavvaste
```

To run any ablation variant, replace `--model` with the corresponding YAML file from the ablation table above.

## Evaluation & Analysis

```bash
# Standard validation / testing
python val.py --weights runs/detect/FASS-yolo_visdrone/weights/best.pt --data ultralytics/cfg/datasets/VisDrone.yaml --split test

# Evaluate mAP@0.5, mAP@0.5:0.95, Params (M), and GFLOPs
python analyze_model.py --weights runs/detect/FASS-yolo_visdrone/weights/best.pt --data ultralytics/cfg/datasets/VisDrone.yaml --split test

# Per-class AP50 comparison (Baseline vs. FASS-yolo)
python scripts/analyze_per_class.py

# FP32 inference latency & FPS benchmark
python scripts/benchmark_speed.py

# Frequency-domain spectrum visualization for FAD
python scripts/visualize_fad_spectrum.py
```

## Checkpoints

Trained model weights (`best.pt`) are excluded from the source repository due to file-size limits and will be provided via an external link (e.g., anonymous release / cloud drive) upon publication.

## Acknowledgements

This codebase is built upon [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics). We thank the authors for making their framework publicly available.
