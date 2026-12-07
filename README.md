# Graph Neural Networks for Mangrove Canopy Disturbance Mapping (`cangio_graphnn`)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An open-source PyTorch implementation of **Graph Neural Network (GNN) architectures and Bi-temporal Foundation Models** for high-resolution mangrove canopy disturbance mapping, blowdown corridor delineation, and ecological degradation monitoring in the UNESCO Can Gio Biosphere Reserve.

---

## 🌟 Key Features & Architectures

This repository implements, standardizes, and benchmarks **6 Graph Neural Network and Foundation architectures** adapted for multi-spectral Earth Observation (Landsat-5 TM and Landsat-8 OLI):

1. **BiG-SAM v2 (Graph-Augmented Foundation Model)**:
   - Fuses Segment Anything (SAM) foundation visual priors with remote sensing graph reasoning.
   - Combines Synergistic Parcel Characterization (SPC), Multi-Relational Knowledge Graphs (spatial, semantic, corridor veins), Dynamic Dilated KNN Max-Relative differencing, and Dense Multi-Scale Boundary Refinement.

2. **HRSEI-GNN** (*KareemJebur et al., J. Hazard. Mater. Adv. 2026*):
   - Biophysical Polarity Normalization separating positive and negative degradation indicators.
   - 4/8-nearest neighbor distance-weighted spatial grid message passing and ecological index estimation.

3. **Venagnosis PF-GNN** (*Hu & Wu, IEEE Access 2026*):
   - Multi-modal spectral and morphological curvature gradient extraction.
   - Multi-Relational Knowledge Graph Builder and Progressive Fusion Graph Network (PF-GNN) with GATv2 attention and hierarchical dynamic gating.

4. **GSRI-Net** (*Liu et al., ACM ICMR 2026*):
   - Graph-based Semantic Rerouting Interaction with Dynamic Dilated KNN Max-Relative Graph Convolutions.
   - Dual-PE (Sinusoidal + Relative) Supervised Cross-Attention for rotation-robust canopy corridor delineation.

5. **CGMN Multi-Branch** (*Shao et al., GIScience & Remote Sensing 2026*):
   - Tri-branch architecture: reciprocal spatial distance graph convolutions ($w_{ij} = 1 / d_{ij}$), pointwise nonlinear static MLP branch, and multi-scale/temporal GRU sequential branch.

6. **BiG-SAM v1**:
   - Baseline bipartite spatial-temporal graph segment anything network with prompt-guided token learner.

---

## 📁 Repository Structure

```
cangio_graphnn/
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration dataclass (default: 50 epochs)
│   ├── dataset.py                # Landsat calibration, spectral indices, bi-temporal pairing
│   ├── evaluate.py               # IoU, Dice/F1, Precision, Recall, Accuracy, Boundary IoU
│   ├── indices.py                # Normalized Difference Vegetation/Moisture Indices (NDVI, NBR, NDWI)
│   ├── models.py                 # Unified model builder & bi-temporal wrapper
│   └── nets/                     # Self-contained model implementations (no external model library)
│       ├── big_sam_v2.py / big_sam_v2_modules.py    # Proposed BiG-SAM (v2) + loss
│       ├── big_sam.py / big_sam_modules.py          # BiG-SAM v1
│       ├── graph_models.py / graph_modules.py       # HRSEI-GNN, Venagnosis PF-GNN, GSRI-Net, CGMN
│       ├── losses.py                                # Dice, Focal, Venagnosis and CGMN losses
│       └── base.py / registry.py                    # BaseModel, ModelConfig, model/loss registries
├── scripts/
│   ├── prepare_dataset.py        # Dataset discovery, calibration check, and pair verification
│   ├── run_revision_multiseed_benchmark.py  # 5-seed leak-free benchmark (2011 Val -> 2014 Test + fixed tau=0.50)
│   ├── run_ablation_benchmark.py            # 5-seed progressive (M0-M6) & leave-one-out ablations
│   ├── run_graph_benchmark.py    # Single-seed benchmark for single-date graph models (50 epochs)
│   ├── run_all_models_bitemporal_benchmark.py  # Single-seed bi-temporal benchmark (50 epochs)
│   ├── run_big_sam_v2_benchmark.py             # Single-seed BiG-SAM v2 benchmark (50 epochs)
│   ├── run_big_sam_benchmark.py                # BiG-SAM v1 benchmark (50 epochs)
│   └── run_improved_singledate_benchmark.py    # Single-seed single-date improved benchmark (50 epochs)
├── train.py                      # Unified CLI training entry point (epochs=50 default)
├── evaluate.py                   # Unified CLI evaluation & threshold sweep entry point
├── requirements.txt              # Python package requirements
├── setup.py                      # Package installation script
├── pyproject.toml                # Modern build system configuration
├── LICENSE                       # MIT License
└── README.md
```

> **Note**: This repository contains exclusively source code for data preparation, model training, evaluation, and benchmarking. All manuscript writing, LaTeX/Word generation, and figure plotting code have been strictly omitted.

---

## 🧩 Model Source Code & Checkpoints

All six architectures are implemented in `src/nets/` and registered by name; `src/models.py` exposes `build_model(name, in_channels=9, num_classes=1)`.

| Registry name | Class | Role |
|---|---|---|
| `big_sam_v2` | `BiGSAMNetV2` | Proposed model |
| `venagnosis_pfgnn` | `VenagnosisPFGNNNet` | Baseline |
| `cgmn_net` | `CGMNMultiBranchNet` | Baseline |
| `hrsei_gnn` | `HRSEIGNNNet` | Baseline |
| `gsri_net` | `GSRIRotationRobustNet` | Baseline |
| `big_sam` | `BiGSAMNet` | BiG-SAM v1 (not in the manuscript tables) |

```python
from src.models import build_model
model = build_model("venagnosis_pfgnn", in_channels=9, num_classes=1)
```

**SAM prior (BiG-SAM).** The pretrained BiG-SAM variants use a frozen SAM ViT-B image encoder. Install `segment-anything`, download `sam_vit_b_01ec64.pth`, and point to it with `SAM_CHECKPOINT=/path/to/sam_vit_b_01ec64.pth` (default: `results/models/sam_vit_b_01ec64.pth`). If the file is missing the model warns and falls back to a scratch patch encoder, whose weights are not compatible with the pretrained checkpoints.

Trained checkpoints are not stored in git (`results/models/` is ignored). Check that a checkpoint matches the code with `model.load_state_dict(state, strict=True)`.

---

## 🚀 Installation

### 1. Clone the repository
```bash
git clone https://github.com/haile493/cangio-graphnn.git
cd cangio-graphnn
```

### 2. Create and activate a Python environment
```bash
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

---

## 🛰️ Dataset Preparation

The pipeline expects calibrated surface reflectance GeoTIFF scenes (USGS Collection 2 Level-2, **WRS-2 Path 124, Row 53**) cropped to the `124 × 124` pixel (`3.72 × 3.72 km`) Can Gio benchmark tile and organized by acquisition year in `data/`:

```
data/
├── Cut_2006_2007/       # 5 LT05 scenes + reference mask (Train)
├── Cut_2008/            # 1 LT05 scene + reference mask (Train)
├── Cut_2010/            # 2 LT05 scenes + reference mask (Train)
├── Cut_2011/            # 2 LT05 scenes + reference mask (Validation: checkpoint & tau* selection)
├── Cut_2013/            # 1 unlabeled LC08 scene (Excluded from supervised splits)
└── Cut_2014/            # 4 LC08 scenes + reference mask (Strictly Held-Out Test)
```

Each labeled scene includes multi-spectral bands (`B1` through `B7`) and corresponding binary disturbance reference rasters (`*vunggaydo*.tif`).

### Radiometric Calibration & Spatial Alignment:
- **Physical Scale Factor**: Landsat Collection 2 Level-2 Surface Reflectance ($DN \times 0.0000275 - 0.2$), clipped to $[0.0, 1.0]$.
- **Target Coordinate System**: WGS 84 / UTM Zone 48N (`EPSG:32648`).
- **Spectral Bands**: Blue, Green, Red, Near-Infrared (NIR), Shortwave Infrared 1 (SWIR1), Shortwave Infrared 2 (SWIR2).
- **Spectral Indices**: NDVI `(NIR - Red)/(NIR + Red)`, NBR `(NIR - SWIR2)/(NIR + SWIR2)`, and NDWI `(Green - NIR)/(Green + NIR)` (*McFeeters, 1996*), rescaled to $[0.0, 1.0]$ to form 9 input channels.

### Verify Dataset Integrity:
Run the preparation script to verify scene discovery, band calibration, and leak-free split:
```bash
python scripts/prepare_dataset.py --data-dir data --source anhgoc
```

---

## 🏋️ Model Training

All models default to **50 epochs** with the AdamW optimizer and Cosine Annealing learning rate schedule.

### 1. Train Bi-Temporal BiG-SAM v2 (Recommended)
```bash
python train.py --model big_sam_v2 --mode bitemporal --epochs 50 --lr 3e-4
```

### 2. Train Single-Date Graph Architectures
```bash
# Train HRSEI-GNN
python train.py --model hrsei_gnn --mode single --epochs 50 --lr 1.5e-3

# Train Venagnosis PF-GNN
python train.py --model venagnosis_pfgnn --mode single --epochs 50 --lr 1.5e-3

# Train GSRI-Net
python train.py --model gsri_net --mode single --epochs 50 --lr 1.5e-3

# Train CGMN Multi-Branch
python train.py --model cgmn_net --mode single --epochs 50 --lr 1.5e-3
```

### 3. Run Full Multi-Seed & Ablation Benchmark Suites (Manuscript Tables 2–6)
```bash
# 5-seed strictly leak-free benchmark (2006-2010 Train -> 2011 Val -> 2014 Held-Out Test + fixed tau=0.50)
python scripts/run_revision_multiseed_benchmark.py

# 5-seed progressive (M0-M6) and leave-one-out component ablations
python scripts/run_ablation_benchmark.py
```

---

## 📊 Model Evaluation

Evaluate any trained checkpoint or initialized model across validation scenes (`Cut_2011` and `Cut_2014`):

```bash
python evaluate.py \
    --model big_sam_v2 \
    --mode bitemporal \
    --checkpoint results/models/best_big_sam_v2_bitemp.pth
```

### Evaluated Metrics:
- **Dice Coefficient / F1 Score**: Harmonic mean of Precision and Recall.
- **Intersection over Union (IoU)**: Jaccard index measuring canopy disturbance overlap.
- **Precision & Recall**: Quantifying false alarms and missed canopy gaps.
- **Boundary IoU**: Boundary delineation sharpness metric (*Cheng et al., CVPR 2021*) at `dilation_ratio = 0.02` ($d = 4$ pixels = 120 m at 30 m/px on 124×124 tiles).
- **Strict Validation-Test Separation**: Optimal decision threshold sweep $\tau^* \in [0.15, 0.85]$ (35 steps) performed exclusively on 2011 validation, then frozen for blind evaluation on held-out 2014 test scenes (plus zero-tuning epoch-50 fixed $\tau = 0.50$ audit).

---

## 📜 Benchmark Results

Five-seed Mean ± SD performance (`seeds = [42, 123, 456, 789, 2024]`, batch size 1, 50 epochs, `L = 3`, `k = 4`) on the **strictly held-out 2014 test split** (`results/tables/revision_multiseed_benchmark.json`):

| Model Architecture | Input Mode | Trainable / Total Params | IoU (Mean ± SD) | F1 / Dice (Mean ± SD) | Boundary IoU (`d=4 px`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BiG-SAM (Pretrained SAM ViT-B)** | Bi-Temporal | 446,158 / 90,117,070 (0.495%) | **0.3937 ± 0.1729** | **0.5445 ± 0.2062** | **0.4308 ± 0.1106** |
| **BiG-SAM (Scratch)** | Bi-Temporal | 475,840 / 475,840 | 0.3504 ± 0.0749 | 0.5151 ± 0.0873 | 0.3716 ± 0.0505 |
| **CGMN Multi-Branch** | Bi-Temporal | 100,801 / 100,801 | 0.1449 ± 0.0465 | 0.2508 ± 0.0709 | 0.1488 ± 0.0739 |
| **Venagnosis PF-GNN** | Bi-Temporal | 256,523 / 256,523 | 0.1250 ± 0.0716 | 0.2165 ± 0.1115 | 0.1433 ± 0.0478 |
| **GSRI-Net** | Bi-Temporal | 288,146 / 288,146 | 0.0871 ± 0.0350 | 0.1588 ± 0.0586 | 0.0981 ± 0.0371 |
| **HRSEI-GNN** | Bi-Temporal | 46,701 / 46,701 | 0.0304 ± 0.0141 | 0.0587 ± 0.0265 | 0.0526 ± 0.0192 |
| **BiG-SAM (Pretrained SAM ViT-B)** | Single-Date | 446,158 / 90,117,070 (0.495%) | **0.4283 ± 0.2085** | **0.5697 ± 0.2577** | **0.4523 ± 0.1104** |
| **BiG-SAM (Scratch)** | Single-Date | 475,840 / 475,840 | 0.4055 ± 0.1248 | 0.5676 ± 0.1325 | 0.3970 ± 0.0528 |
| **GSRI-Net** | Single-Date | 288,146 / 288,146 | 0.3931 ± 0.0924 | 0.5592 ± 0.0971 | 0.3426 ± 0.0843 |
| **Venagnosis PF-GNN** | Single-Date | 256,523 / 256,523 | 0.3912 ± 0.1217 | 0.5529 ± 0.1361 | 0.4025 ± 0.0653 |
| **CGMN Multi-Branch** | Single-Date | 100,801 / 100,801 | 0.2990 ± 0.0963 | 0.4538 ± 0.1114 | 0.2849 ± 0.0927 |
| **HRSEI-GNN** | Single-Date | 46,701 / 46,701 | 0.2360 ± 0.1113 | 0.3715 ± 0.1452 | 0.2269 ± 0.0883 |

---

## ⚖️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📚 References

- KareemJebur et al. (2026). *A graph neural network hybrid index for environmental quality assessment and hazard risk prediction*. Journal of Hazardous Materials Advances.
- Hu & Wu (2026). *A knowledge-guided graph reasoning framework for multi-modal detection of land degradation*. IEEE Access.
- Liu et al. (2026). *Graph-based rotation-robust semantic modeling for oriented object detection in remote sensing*. ACM International Conference on Multimedia Retrieval (ICMR).
- Shao et al. (2026). *Mapping Chinese urban carbon emissions with a graph-based multi-branch deep learning framework*. GIScience & Remote Sensing.
- Cheng et al. (2021). *Boundary IoU: Improving Object-Centric Image Segmentation Evaluation*. IEEE/CVF CVPR.
