# Model Comparison & Empirical Benchmark Dashboard

This directory contains the comparative evaluation and presentation-ready visual dashboard across all six trained deep learning models in the **Real-Time Object Detection Using Lightweight YOLO Architectures** project.

---

## 1. Directory Contents

- **`model_comparison_dashboard.png`**: High-resolution (300 DPI) 6-panel visualization dashboard comparing detection accuracy, strict IoU precision, F1-scores, classification performance, Pareto trade-offs, and parameter footprints.
- **`detection_metrics.csv`**: Complete quantitative evaluation metrics for all 4 YOLO models on the 300 held-out test images ($640 \times 640$).
- **`classification_metrics.csv`**: Complete quantitative evaluation metrics for ResNet-50 and MobileViT-XXS on the 2,233 held-out test crops ($224 \times 224$).
- **`per_class_metrics.csv`**: Disaggregated per-class AP@50 (YOLO) and F1-score (Classifiers) across the six target categories.
- **`efficiency_metrics.csv`**: Computational efficiency, model parameter counts, GFLOPs, latency, and checkpoint sizes.
- **`comparison_summary.json`**: Machine-readable JSON summary containing environment specs, transparent rankings, and full metric dictionaries.

---

## 2. Benchmark Methodology & Provenance

### Task Separation
Object detection and image classification solve fundamentally different computer vision problems and are evaluated on their respective domain-specific metrics:
- **Object Detection (YOLO):** Evaluated on full $640 \times 640$ frames containing zero, one, or multiple instances. Ranked primarily on **mAP@50–95** and **mAP@50**.
- **Image Classification (ResNet-50 / MobileViT-XXS):** Evaluated on isolated $224 \times 224$ object crops containing exactly one centered target instance. Ranked primarily on **Macro F1-Score** and **Top-1 Accuracy**.

### Dataset Protocol
- All YOLO models were evaluated on the exact same 300 held-out test images from the project's deterministic COCO 2017 subset (`dataset/images/test`).
- Both classifiers were evaluated on the exact same 2,233 held-out test crops (`classifier_experiments/shared_dataset/crops/test`).
- Random seed: `42`. Zero split overlap across train, validation, and test.

### Hardware & Acceleration
- **Evaluation Environment:** Apple Silicon M4 (MacBook Air)
- **Acceleration Backend:** Metal Performance Shaders (MPS)
- **Batch Size:** 16 (validation batching) | Single-image latency measured on warm inference loops.

---

## 3. Executive Rankings & Summary

### 3.1 Object Detection Ranking

| Rank | Model | Parameters | GFLOPs | Latency (M4) | Precision | Recall | F1-Score | mAP@50 | mAP@50–95 | Key Architectural Insight |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **YOLO26s** | 9.47M | 20.8 | 16.8 ms | 0.6970 | 0.5570 | **0.6191** | **62.70%** | **40.70%** | **Highest overall accuracy.** Best for accuracy-critical edge applications where ~60 FPS is sufficient. |
| **2** | **YOLO26n** | 2.38M | 5.3 | 10.8 ms | 0.6892 | 0.5195 | **0.5925** | **58.13%** | **36.84%** | **Optimal Pareto frontier.** Matches YOLO11s accuracy with 75% fewer parameters and 42% faster latency. |
| **3** | **YOLO11s** | 9.42M | 21.4 | 15.4 ms | 0.6498 | 0.5486 | **0.5949** | **58.40%** | **36.77%** | Strong capacity scaling over 11n, but matched by next-gen nano (26n). |
| **4** | **YOLO11n** | 2.58M | 6.4 | 10.6 ms | 0.6417 | 0.4905 | **0.5558** | **53.81%** | **33.65%** | Ultra-fast baseline (~94 FPS), but superseded by YOLO26n in parameter efficiency. |

### 3.2 Image Classification Ranking

| Rank | Model | Parameters | Checkpoint | Top-1 Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1 | Key Architectural Insight |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **ResNet-50** | 23.52M | 90.02 MB | **91.98%** | 0.8687 | 0.8607 | **86.17%** | **92.00%** | **Highest accuracy & macro F1.** Superior representation on difficult classes (motorcycle, bus). |
| **2** | **MobileViT-XXS** | 0.95M | 3.77 MB | **90.28%** | 0.8666 | 0.8036 | **82.87%** | **90.17%** | **Exceptional efficiency.** 24.7x fewer parameters and 23.9x smaller checkpoint with only -1.7% accuracy delta. |

---

## 4. How to Reproduce

To regenerate the comparison dashboard, tables, and JSON summaries from scratch:

```bash
python scripts/compare_models.py
```
