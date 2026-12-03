#!/usr/bin/env python3
"""
MobileViT-XXS Training Pipeline for 6-Class Real-Time Edge Vision.

This script trains the lightweight hybrid CNN-Transformer architecture
(MobileViT-XXS) on cropped object instances using PyTorch MPS/CUDA/CPU.

Key Features:
- Model Architecture: MobileViT-XXS (952,950 parameters)
- Class Balancing: WeightedRandomSampler based on inverse class frequency
- Augmentation: Horizontal flip, color jitter, ImageNet normalization
- Optimizer: AdamW with weight decay
- Learning Rate Schedule: ReduceLROnPlateau tracking Validation Macro F1
- Early Stopping: Configurable patience (default: 3 epochs)
- Evaluation: Top-1 Accuracy, Macro Precision, Macro Recall, Macro F1
"""

import sys
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# Resolve project roots
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classifier_experiments.mobilevit_xxs.model import MobileViT_XXS

# Paths
EXPERIMENT_DIR = ROOT / "classifier_experiments"
DATA_DIR = EXPERIMENT_DIR / "shared_dataset" / "crops"
OUT_DIR = EXPERIMENT_DIR / "mobilevit_xxs"
MODEL_SAVE_DIR = ROOT / "models" / "classification" / "mobilevit_xxs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Training Hyperparameters
SEED = 42
BATCH_SIZE = 16
EPOCHS = 8
PATIENCE = 3
IMAGE_SIZE = 224
NUM_WORKERS = 0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def get_optimal_device() -> torch.device:
    """Detect available compute backend (MPS on macOS, CUDA on Linux/Windows, CPU fallback)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_data_transforms():
    """Return training and evaluation image transformations."""
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def build_data_loaders(train_tf, eval_tf):
    """Build datasets and loaders with WeightedRandomSampler for class balance."""
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)

    classes = train_ds.classes
    if val_ds.classes != classes or test_ds.classes != classes:
        raise RuntimeError(f"Class folder mismatch: train={classes}, val={val_ds.classes}, test={test_ds.classes}")

    # Inverse class frequency weighting
    class_counts = np.bincount(train_ds.targets, minlength=len(classes))
    sample_weights = [1.0 / max(class_counts[target], 1) for target in train_ds.targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    return train_loader, val_loader, test_loader, classes, len(train_ds), len(val_ds), len(test_ds)


def evaluate(model, loader, criterion, device):
    """Evaluate model loss, accuracy, and macro F1 on a given data loader."""
    model.eval()
    y_true, y_pred = [], []
    total_loss, total_seen = 0.0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_seen += labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    mean_loss = total_loss / max(total_seen, 1)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return mean_loss, acc, f1, y_true, y_pred


def train():
    device = get_optimal_device()
    print("=" * 65)
    print("MOBILEVIT-XXS TRAINING PIPELINE")
    print("=" * 65)
    print(f"Device        : {device}")
    print(f"Dataset Dir   : {DATA_DIR.relative_to(ROOT)}")
    print(f"Batch Size    : {BATCH_SIZE}")
    print(f"Max Epochs    : {EPOCHS}")
    print(f"Patience      : {PATIENCE}")
    print(f"Image Size    : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Learning Rate : {LEARNING_RATE}")
    print(f"Weight Decay  : {WEIGHT_DECAY}")
    print("=" * 65)

    train_tf, eval_tf = get_data_transforms()
    (train_loader, val_loader, test_loader,
     classes, n_train, n_val, n_test) = build_data_loaders(train_tf, eval_tf)

    print(f"Classes ({len(classes)}): {classes}")
    print(f"Samples      : Train={n_train:,} | Val={n_val:,} | Test={n_test:,}")

    model = MobileViT_XXS(num_classes=len(classes)).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model Params : {param_count:,} ({param_count / 1e6:.3f}M)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []
    best_ckpt_path = MODEL_SAVE_DIR / "best_mobilevit_xxs.pt"

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, total_seen = 0.0, 0
        epoch_start = time.time()

        for step, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            total_seen += labels.size(0)

            if step % 200 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}")

        train_loss = running_loss / max(total_seen, 1)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_f1)

        epoch_duration = time.time() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "seconds": epoch_duration,
        }
        history.append(row)
        print(f"--> Epoch {epoch} Result: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | "
              f"Val Acc={val_acc * 100:.2f}% | Val Macro F1={val_f1 * 100:.2f}% ({epoch_duration:.1f}s)")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "image_size": IMAGE_SIZE,
                "epoch": epoch,
                "val_macro_f1": val_f1,
                "parameters": param_count,
            }, best_ckpt_path)
            print(f"    * Saved new best checkpoint to {best_ckpt_path.relative_to(ROOT)} (Val F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n[INFO] Early stopping triggered after {patience_counter} epochs without improvement.")
                break

    # Save training history
    history_file = OUT_DIR / "training_history.json"
    history_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nSaved training history to: {history_file.relative_to(ROOT)}")

    # Load best checkpoint for final evaluation on held-out test split
    print("\nLoading best checkpoint for held-out test evaluation...")
    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0
    )

    test_results = {
        "model": "MobileViT-XXS",
        "device": str(device),
        "classes": classes,
        "test_images": n_test,
        "test_accuracy": test_acc,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "test_macro_f1": test_f1,
        "weighted_f1": report["weighted avg"]["f1-score"],
        "parameters": param_count,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(classes)))
        ).tolist(),
        "elapsed_seconds": time.time() - start_time,
    }

    metrics_file = OUT_DIR / "test_metrics.json"
    metrics_file.write_text(json.dumps(test_results, indent=2), encoding="utf-8")

    print("\n" + "=" * 65)
    print("FINAL TEST EVALUATION RESULTS")
    print("=" * 65)
    print(f"Test Top-1 Accuracy : {test_acc * 100:.2f}%")
    print(f"Test Macro F1-Score : {test_f1 * 100:.2f}%")
    print(f"Best Training Epoch : {best_epoch} (Val F1: {best_f1 * 100:.2f}%)")
    print(f"Detailed Metrics    : {metrics_file.relative_to(ROOT)}")
    print("=" * 65)


if __name__ == "__main__":
    train()

