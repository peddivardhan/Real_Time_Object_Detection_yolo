# Real-Time Object Detection Using Lightweight YOLO Architectures

A research-oriented comparative evaluation of lightweight YOLO architectures for real-time edge detection and companion classification under a standardized experimental protocol.

---

## 1. Project Overview & Objectives

Deploying computer vision models on resource-constrained edge devices (such as robotic platforms, embedded IoT systems, and mobile processors) requires a deliberate balance between detection accuracy and computational overhead. Large object detection models provide high precision but often suffer from elevated latency, excessive memory bandwidth usage, and high thermal footprints.

This repository provides an empirical, reproducible comparative study evaluating four lightweight YOLO variants:
- **YOLO11n** (Nano variant, baseline capacity)
- **YOLO11s** (Small variant, scaled capacity)
- **YOLO26n** (Nano variant, next-generation architecture)
- **YOLO26s** (Small variant, scaled next-generation capacity)

The study addresses three core research questions:
1. **Architecture Evolution (RQ1):** How does the newer YOLO26 architecture perform relative to YOLO11 under identical experimental conditions?
2. **Capacity Scaling (RQ2):** What is the exact performance and latency delta when scaling capacity from Nano (`n`) to Small (`s`) within each generation?
3. **Accuracy–Efficiency Trade-offs (RQ3):** How do parameters, GFLOPs, and per-frame latency correlate with mAP across different object classes?

In addition to object detection, the repository includes controlled **image classification experiments** using **ResNet-50** and **MobileViT-XXS** trained on isolated object crops to highlight the structural and behavioral differences between spatial detection and categorical classification.

---

## 2. Object Detection vs. Image Classification

It is essential to understand the distinct roles and problem formulations of the models in this repository:

| Characteristic | Object Detection (YOLO) | Image Classification (ResNet-50 / MobileViT-XXS) |
| :--- | :--- | :--- |
| **Input** | Full uncropped frame / scene ($640 \times 640$) | Single cropped bounding box ($224 \times 224$) |
| **Output** | Multiple bounding box coordinates `[x, y, w, h]` + class labels + confidence scores | Single class probability distribution over the 6 categories |
| **Object Count** | Detects 0, 1, or multiple co-occurring objects simultaneously | Assumes exactly one dominant object per crop |
| **Spatial Awareness**| Fully localizes objects in the coordinate space of the image | Invariant to location; no coordinate or bounding box prediction |
| **Core Models** | `models/yolo/yolo11n_best.pt`, `yolo11s_best.pt`, `yolo26n_best.pt`, `yolo26s_best.pt` | `models/classification/resnet50/best_resnet50.pt`, `mobilevit_xxs/best_mobilevit_xxs.pt` |
| **Inference Script** | `python inference/webcam.py --model yolo11n` | `python inference/resnet_camera.py` |

---

## 3. Repository Architecture

```text
real-time-object-detection/
├── README.md                           # Comprehensive documentation & evaluation results
├── requirements.txt                    # Project dependency specification
├── .gitignore                          # Git tracking rules & exclusion policies
├── resnet_camera.py                    # Root entrypoint for ResNet-50 live camera classification
├── configs/
│   └── data.yaml                       # Primary portable dataset configuration
├── dataset/
│   ├── data.yaml                       # Secondary / local dataset configuration
│   ├── train_image_ids.json            # Deterministic COCO train image IDs (seed 42)
│   ├── val_image_ids.json              # Deterministic COCO val image IDs (seed 42)
│   ├── test_image_ids.json             # Deterministic COCO test image IDs (seed 42)
│   ├── images/                         # 3,000 YOLO images (train: 2400, val: 300, test: 300)
│   └── labels/                         # 3,000 YOLO annotation files (.txt)
├── models/
│   ├── README.md                       # Comprehensive model checkpoint inventory & specs
│   ├── yolo/                           # Trained lightweight YOLO object detection weights
│   │   ├── yolo11n_best.pt             # Trained YOLO11n weights (6 classes)
│   │   ├── yolo11s_best.pt             # Trained YOLO11s weights (6 classes)
│   │   ├── yolo26n_best.pt             # Trained YOLO26n weights (6 classes)
│   │   └── yolo26s_best.pt             # Trained YOLO26s weights (6 classes)
│   └── classification/                 # Trained classification model checkpoints
│       ├── resnet50/
│       │   └── best_resnet50.pt        # Trained ResNet-50 classification weights
│       └── mobilevit_xxs/
│           └── best_mobilevit_xxs.pt   # Trained MobileViT-XXS classification weights
├── inference/
│   ├── webcam.py                       # Real-time multi-model YOLO webcam inference
│   └── resnet_camera.py                # Cross-platform live camera ResNet-50 classification
├── training/
│   ├── train.py                        # Standardized training CLI entrypoint
│   └── train_model.py                  # Training pipeline implementation
├── evaluation/
│   ├── evaluate_yolo.py                # Quantitative test-split benchmark evaluation
│   └── real_world_evaluation.py        # Qualitative batch inference on real-world test images
├── evaluation_results/
│   ├── test_comparison.csv             # Quantitative test set comparison across all 4 YOLO models
│   ├── yolo11n_best/                   # PR curves, F1 curves, confusion matrices, batch predictions
│   ├── yolo11s_best/                   # PR curves, F1 curves, confusion matrices, batch predictions
│   ├── yolo26n_best/                   # PR curves, F1 curves, confusion matrices, batch predictions
│   └── yolo26s_best/                   # PR curves, F1 curves, confusion matrices, batch predictions
├── classifier_experiments/
│   ├── README.md                       # Classifier experiments directory overview
│   ├── benchmark_classifiers.py        # Classifier efficiency benchmarking script
│   ├── classifier_benchmark.json       # Measured latency, params & throughput
│   ├── dataset_split_counts.json       # Machine-readable per-class image counts across splits
│   ├── dataset_split_counts.csv        # Tabular per-class count summary (train/val/test/total)
│   ├── resnet50/
│   │   ├── train_resnet50.py           # PyTorch ResNet-50 training & evaluation pipeline
│   │   ├── test_metrics.json           # Comprehensive test metrics, confusion matrix, per-class F1
│   │   └── training_history.json       # Epoch-by-epoch loss, val accuracy, and val macro F1
│   ├── mobilevit_xxs/
│   │   ├── model.py                    # Pure PyTorch MobileViT-XXS architecture implementation
│   │   └── test_metrics.json           # Comprehensive test metrics for MobileViT-XXS
│   └── shared_dataset/                 # Bounding-box crops (24,247 images) & COCO source
│       ├── crops/                      # 224x224 object crops (train: 19572, val: 2442, test: 2233)
│       └── coco_source/                # Original full-scene COCO images and annotation JSONs
├── results/
│   ├── model_comparison/               # Presentation-ready dashboard & multi-model benchmark
│   │   ├── model_comparison_dashboard.png # 300 DPI high-res 6-panel visual comparison
│   │   ├── detection_metrics.csv       # Formatted YOLO detection test metrics
│   │   ├── classification_metrics.csv  # ResNet-50 vs MobileViT-XXS test metrics
│   │   ├── per_class_metrics.csv       # Class-by-class AP50 and F1 breakdown
│   │   ├── efficiency_metrics.csv      # Parameter count, GFLOPs, and latency table
│   │   └── comparison_summary.json     # Complete benchmark JSON summary
│   ├── tables/                         # Quantitative results CSVs (mAP, latency, per-class AP)
│   ├── figures/                        # Publication figures (mAP, latency, trade-off, samples)
│   └── real_world/                     # Qualitative evaluation test images and predictions
└── scripts/
    ├── compare_models.py               # Reproducible benchmarking & dashboard generation pipeline
    ├── check_dataset.py                # Dataset integrity and class instance verification
    ├── visualize_dataset.py            # Dataset sample visualizer with bounding box rendering
    ├── select_coco_images.py           # Split selection from source COCO dataset
    ├── prepare_coco_dataset.py         # Remote COCO subset download and label converter
    ├── prepare_coco_dataset_local.py   # Local offline COCO dataset builder
    └── fix_val_test_split.py           # Validation/test split distribution validator
```

---

## 4. Dataset Specification

The object detection dataset is derived from the **COCO 2017** benchmark, filtered to six specific classes relevant to urban scene perception and personal device detection:

| Class ID | Project Class Name | COCO Category | Train Instances | Val Instances | Test Instances | Total Instances |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **0** | `person` | `person` | 11,991 | 1,472 | 1,373 | 14,836 |
| **1** | `bicycle` | `bicycle` | 1,201 | 124 | 139 | 1,464 |
| **2** | `car` | `car` | 3,411 | 492 | 422 | 4,325 |
| **3** | `mobile` | `cell phone` | 780 | 92 | 84 | 956 |
| **4** | `bus` | `bus` | 846 | 110 | 95 | 1,051 |
| **5** | `motorcycle` | `motorcycle` | 1,370 | 154 | 123 | 1,647 |
| **Total** | — | — | **19,599** | **2,444** | **2,236** | **24,279** |

### Image Split Summary

A fixed random seed of `42` was used for deterministic dataset partitioning:
- **Training Set:** 2,400 images
- **Validation Set:** 300 images
- **Test Set (Held-Out):** 300 images
- **Total Images:** 3,000 images (zero split overlap verified)

### Classification Crop Dataset & Filtering Breakdown

For classifier experiments (`ResNet-50` and `MobileViT-XXS`), each annotated object bounding box from the detection dataset was cropped and saved at $224 \times 224$ resolution in `classifier_experiments/shared_dataset/crops/`:
- **Train Crops:** 19,572 images
- **Val Crops:** 2,442 images
- **Test Crops:** 2,233 images
- **Total Crops:** 24,247 images

#### Per-Class Counts Before vs. After Removing the 32 Invalid Bounding Boxes:

| Class | Train Det | Train Crop | Diff | Val Det | Val Crop | Diff | Test Det | Test Crop | Diff | Total Det (Before) | Total Crop (After) | Removed ($\Delta$) | Filtered Nature |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **person** | 11,991 | 11,987 | 4 | 1,472 | 1,471 | 1 | 1,373 | 1,370 | 3 | 14,836 | 14,828 | **8** | Sub-pixel background pedestrians ($w < 2$ px) |
| **bicycle** | 1,201 | 1,199 | 2 | 124 | 124 | 0 | 139 | 139 | 0 | 1,464 | 1,462 | **2** | Distant, occluded cycles |
| **car** | 3,411 | 3,411 | 0 | 492 | 492 | 0 | 422 | 422 | 0 | 4,325 | 4,325 | **0** | **Exact match across all splits** |
| **mobile** | 780 | 760 | 20 | 92 | 91 | 1 | 84 | 84 | 0 | 956 | 935 | **21** | Tiny distant devices ($< 2$ px width) |
| **bus** | 846 | 846 | 0 | 110 | 110 | 0 | 95 | 95 | 0 | 1,051 | 1,051 | **0** | **Exact match across all splits** |
| **motorcycle**| 1,370 | 1,369 | 1 | 154 | 154 | 0 | 123 | 123 | 0 | 1,647 | 1,646 | **1** | Distant background instance |
| **Total** | **19,599** | **19,572** | **27** | **2,444** | **2,442** | **2** | **2,236** | **2,233** | **3** | **24,279** | **24,247** | **32** | **Zero split leakage; identical image IDs** |

---

## 5. Environment Setup & Installation

> [!NOTE]
> Virtual environments (`.venv`, `.venv_mac`) contain machine-specific absolute symlinks and precompiled native binaries; they should never be committed to Git or copied across operating systems. Each developer should recreate their local environment directly from [`requirements.txt`](requirements.txt).

### Option A: macOS (Apple Silicon MPS Acceleration)

Tested on macOS Sonoma / Sequoia (Apple M4):

```bash
# 1. Create a clean local virtual environment
python3 -m venv .venv_mac
source .venv_mac/bin/activate

# 2. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Linux / Windows (CUDA / CPU)

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux / Bash
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on Acceleration:** All scripts automatically detect and utilize the fastest available backend:
> - Apple Silicon GPU via Metal Performance Shaders (`mps`)
> - NVIDIA GPU via CUDA (`cuda` / `0`)
> - Multi-threaded CPU fallback (`cpu`)

---

## 6. Live Inference & Demonstration

### 6.1 Real-Time Webcam Object Detection (YOLO)

The webcam script supports all four trained YOLO models with automatic hardware acceleration, live FPS overlay, and optional snapshot capture.

```bash
# Run YOLO11n (Fastest baseline, ~10.6 ms latency)
python inference/webcam.py --model yolo11n

# Run YOLO11s (Balanced baseline capacity)
python inference/webcam.py --model yolo11s

# Run YOLO26n (High-efficiency next-gen nano)
python inference/webcam.py --model yolo26n

# Run YOLO26s (Highest mAP model, 62.7% mAP@50)
python inference/webcam.py --model yolo26s
```

**Interactive Controls:**
- Press `Q` to exit the live window.
- Press `S` to save an annotated snapshot to `results/real_world/webcam_<model>.jpg`.

**Optional Arguments:**
- `--source 0` : Specify camera index or path to a local MP4 video file.
- `--conf 0.25` : Set base detection confidence threshold.
- `--device auto` : Manually override device (`mps`, `cuda`, or `cpu`).

### 6.2 Live Camera Classification (ResNet-50)

Runs live categorical image classification using the trained ResNet-50 classifier checkpoint.

```bash
# Run via inference folder
python inference/resnet_camera.py

# Or via backward-compatible root entrypoint
python resnet_camera.py
```

**Controls:** Press `Q` to quit; press `S` to capture a classified frame snapshot.

---

## 7. Quantitative Benchmark Results

All quantitative object detection results below were obtained on the **untouched 300-image held-out test set** under identical evaluation parameters ($640 \times 640$ resolution, batch size 16).

### 7.1 Overall Detection Performance & Computational Cost

| Model | Parameters | GFLOPs | Precision | Recall | mAP@50 | mAP@50–95 | Inference Latency (Apple M4) | Throughput (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11n** | 2.58M | 6.4 | 0.6417 | 0.4905 | 0.5381 | 0.3365 | 10.6 ms | ~94.3 FPS |
| **YOLO11s** | 9.42M | 21.4 | 0.6498 | 0.5486 | 0.5840 | 0.3677 | 15.4 ms | ~64.9 FPS |
| **YOLO26n** | 2.38M | 5.3 | 0.6892 | 0.5195 | 0.5813 | 0.3684 | 10.8 ms | ~92.6 FPS |
| **YOLO26s** | 9.47M | 20.8 | 0.6970 | 0.5570 | 0.6270 | 0.4070 | 16.8 ms | ~59.5 FPS |

### 7.2 Per-Class Detection Accuracy (AP@50)

| Object Class | YOLO11n | YOLO11s | YOLO26n | YOLO26s | Class Characteristics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Person** | 0.654 | 0.696 | 0.686 | **0.733** | High instance count, varied scales & poses |
| **Bicycle** | 0.413 | 0.490 | 0.461 | **0.501** | Thin structural elements, background clutter |
| **Car** | 0.529 | 0.592 | 0.579 | **0.633** | Moderate scale, frequent occlusions |
| **Mobile** | 0.310 | 0.374 | 0.439 | **0.492** | Small physical size, high aspect ratio variation |
| **Bus** | 0.646 | 0.658 | 0.683 | **0.687** | Large visual footprint, distinct profile |
| **Motorcycle** | 0.677 | 0.695 | 0.640 | **0.718** | Distinct silhouettes, co-occurs with riders |

### 7.3 Classifier Experiment Results (ResNet-50 vs. MobileViT-XXS)

Evaluated on 2,233 held-out test crops ($224 \times 224$) across the six target classes:

| Metric | ResNet-50 | MobileViT-XXS | Delta / Comparison |
| :--- | :---: | :---: | :--- |
| **Top-1 Accuracy** | **91.98%** | 90.28% | -1.70% (ResNet-50 leads) |
| **Macro Precision** | **86.87%** | 86.66% | -0.21% (Virtually identical) |
| **Macro Recall** | **86.07%** | 80.36% | -5.71% (ResNet captures rare classes better) |
| **Macro F1-Score** | **86.17%** | 82.87% | -3.30% |
| **Weighted F1-Score** | **92.00%** | 90.17% | -1.83% |
| **Parameters** | 23.52M | **0.95M** | **24.7x fewer parameters in MobileViT-XXS** |
| **Checkpoint Size** | 90.02 MB | **3.77 MB** | **23.9x smaller checkpoint** |

Per-class F1-scores on test crops:

| Class | ResNet-50 F1 | MobileViT-XXS F1 | Test Support |
| :--- | :---: | :---: | :---: |
| **person** | **0.9572** | 0.9488 | 1,370 |
| **car** | **0.9011** | 0.8787 | 422 |
| **bus** | **0.8889** | 0.8623 | 95 |
| **mobile** | **0.8333** | 0.8098 | 84 |
| **motorcycle**| **0.7957** | 0.7317 | 123 |
| **bicycle** | **0.7939** | 0.7407 | 139 |

---

## 8. Presentation-Ready Model Comparison Dashboard

A comprehensive 6-panel graphical dashboard is generated directly from empirical test measurements at 300 DPI:

![Model Comparison Dashboard](results/model_comparison/model_comparison_dashboard.png)

The dashboard files are organized in `results/model_comparison/`:
- `results/model_comparison/model_comparison_dashboard.png`: High-resolution comparison figure.
- `results/model_comparison/detection_metrics.csv`: Detailed detection metric table.
- `results/model_comparison/classification_metrics.csv`: Detailed classification metric table.
- `results/model_comparison/per_class_metrics.csv`: Per-class AP50 and F1 breakdown.
- `results/model_comparison/efficiency_metrics.csv`: Computational complexity and footprint table.
- `results/model_comparison/comparison_summary.json`: Complete benchmark JSON report.
- `results/model_comparison/README.md`: Metric explanations and methodology notes.

### Regenerating the Dashboard

To regenerate the comparison dashboard, tables, and JSON summaries from scratch:

```bash
python scripts/compare_models.py
```

---

## 9. Qualitative Evaluation & Real-World Testing

A batch evaluation on six unseen real-world test images (`person.jpg`, `bicycle.jpg`, `car.jpg`, `mobile.jpg`, `bus.jpg`, `motorcycle.jpg`) is implemented in `evaluation/real_world_evaluation.py`:

```bash
# Run qualitative evaluation across all models
python evaluation/real_world_evaluation.py --model all

# Or run for a specific model
python evaluation/real_world_evaluation.py --model yolo26s
```

Outputs are written to `results/tables/real_world_results.csv` and annotated images are saved in `results/real_world/predictions/`.

---

## 10. Training & Reproducibility Pipeline

### 10.1 Dataset Verification

Verify the integrity of the 3,000 images, annotations, and split counts:

```bash
python scripts/check_dataset.py
```

### 10.2 YOLO Model Training

All models were trained using a standardized configuration:
- Resolution: $640 \times 640$
- Optimizer: AdamW (`lr0=0.001`, `seed=42`)
- Batch size: 4
- Epochs: 30

To retrain any model variant from scratch:

```bash
# Standard training invocation
python training/train.py --model yolo11n --epochs 30 --batch 4

# Target other architectures
python training/train.py --model yolo26s --epochs 30 --batch 4
```

### 10.3 Quantitative Test Set Evaluation

To run test-set evaluation and regenerate summary metrics:

```bash
python evaluation/evaluate_yolo.py --model all --split test
```

### 10.4 Research Figure & Dashboard Generation

Regenerate the publication-quality vector (`.pdf`) and raster (`.png`) plots or the comprehensive comparison dashboard:

```bash
# Generate the multi-model comparison dashboard & metric tables
python scripts/compare_models.py

# Generate individual research figures
python results/figures/plot_map_comparison.py
python results/figures/plot_accuracy_efficiency.py
python results/figures/plot_latency.py
python results/figures/plot_per_class_ap50.py
```

---

## 11. Key Research Findings & Conclusions

1. **YOLO26 Architectural Advantage:** Under identical training schedules and dataset conditions, **YOLO26n outperforms YOLO11n by +4.32% mAP@50** (0.5813 vs. 0.5381) while utilizing **8.0% fewer parameters** (2.38M vs. 2.58M) and **17.2% fewer GFLOPs** (5.3 vs. 6.4) with virtually identical latency (~10.8 ms vs. 10.6 ms).
2. **Capacity Scaling Trade-offs:** Scaling from Nano to Small delivers significant accuracy improvements (+4.59% mAP@50 in YOLO11, +4.57% mAP@50 in YOLO26) at the expense of a ~3.6x increase in parameters, ~3.9x increase in GFLOPs, and a ~5.0 ms increase in inference latency.
3. **Small-Object Sensitivity:** Across all four architectures, the `mobile` category was the most challenging to detect ($31.0\%$ to $49.2\%$ AP@50) due to low pixel coverage and diverse orientations. In contrast, `person` and `motorcycle` maintained high AP@50 ($>65\%$) across all variants.
4. **Edge Deployment Recommendation:** For extreme latency-critical applications ($>90$ FPS on Apple Silicon or embedded GPUs), **YOLO26n** provides the optimal Pareto frontier. Where maximum precision is paramount and $\sim 60$ FPS is acceptable, **YOLO26s** achieves the highest overall accuracy ($62.70\%$ mAP@50).
