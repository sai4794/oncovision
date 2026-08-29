"""
train_qcnn.py
Two-phase training for the QCNN model.
Combines BUSI + BUS-BRA + BUSI-GT (mask-guided crops) automatically.

FIX: Uses src/preprocessing.py (same pipeline as the API) — no mismatch.

Phase 1: Backbone frozen  — only quantum layers + classifier train
Phase 2: Full fine-tuning — backbone unfrozen at lower LR

Usage:
    python train_qcnn.py

    # Point to each dataset (any subset works — missing folders are skipped):
    set BUSI_DIR=C:/path/to/Dataset_BUSI_with_GT
    set BUSBRA_DIR=C:/path/to/busbra
    set BUSI_GT_DIR=C:/path/to/Dataset_BUSI_with_GT   (can be same as BUSI_DIR)
"""

import os
import json
import time
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.improved_training_config import CONFIG, dataset_summary
from src.qcnn_model import QCNNModel, FocalQuantumLoss, QuantumLoss, save_model
from src.preprocessing import preprocess_from_file, preprocess_image, load_image
from src.utils import set_seed, get_device, compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

VALID_EXTS   = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_TO_IDX = CONFIG["class_to_idx"]
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
CLASS_NAMES  = CONFIG["class_names"]


# ─────────────────────────────────────────────────────────────────────────────
# Multi-dataset scanner
# ─────────────────────────────────────────────────────────────────────────────

def _scan_class_subfolders(root: Path, skip_masks: bool) -> list:
    """
    Scan a root with benign/ malignant/ normal/ subfolders.
    Returns list of (image_path_str, label_int) tuples.
    """
    samples = []
    for cls_name, idx in CLASS_TO_IDX.items():
        cls_dir = root / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() not in VALID_EXTS:
                continue
            if skip_masks and "mask" in p.stem.lower():
                continue
            samples.append((str(p), idx))
    return samples


def _scan_class_subfolders_with_masks(
    root: Path,
    min_mask_area_frac: float,
) -> list:
    """
    For BUSI-GT: read each image + its *_mask.png, crop the image to the
    bounding box of the mask, and yield the cropped patch as an extra sample.
    Returns list of (image_path_str, label_int, crop_box_or_None) tuples
    using a special 3-tuple format so BUSIDataset knows to crop.
    """
    samples = []
    for cls_name, idx in CLASS_TO_IDX.items():
        cls_dir = root / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() not in VALID_EXTS:
                continue
            if "mask" in p.stem.lower():
                continue

            # Look for corresponding mask file
            mask_path = cls_dir / (p.stem + "_mask" + p.suffix)
            if not mask_path.exists():
                # Try common BUSI naming: image(1)_mask.png
                candidates = list(cls_dir.glob(p.stem + "_mask*"))
                mask_path = candidates[0] if candidates else None

            if mask_path is None:
                continue

            # Load mask and compute bounding box
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue

            total_pixels = mask.shape[0] * mask.shape[1]
            mask_pixels  = int((mask > 127).sum())
            if mask_pixels / total_pixels < min_mask_area_frac:
                continue  # mask too small — skip artefact

            coords = cv2.findNonZero((mask > 127).astype(np.uint8))
            if coords is None:
                continue
            x, y, w, h = cv2.boundingRect(coords)

            # Add 8% padding around the lesion
            pad_x = max(2, int(w * 0.08))
            pad_y = max(2, int(h * 0.08))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(mask.shape[1], x + w + pad_x)
            y2 = min(mask.shape[0], y + h + pad_y)

            # Store as 3-tuple: (path, label, crop_box)
            samples.append((str(p), idx, (x1, y1, x2, y2)))

    return samples


def scan_all_datasets() -> list:
    """
    Scan all enabled datasets from CONFIG["datasets"].
    Returns a unified list of sample tuples:
      (path, label_int)              — for normal images
      (path, label_int, crop_box)    — for mask-guided crops (busi_gt)

    Deduplicates full-image paths across datasets (keeps first occurrence).
    Per-dataset sampling weights are embedded by repeating samples accordingly.
    """
    all_samples   = []
    seen_paths    = set()          # for deduplication of full images
    deduplicate   = CONFIG.get("deduplicate_paths", True)

    for ds_name, ds_cfg in CONFIG["datasets"].items():
        if not ds_cfg.get("enabled", True):
            continue

        root = Path(ds_cfg["root"])
        if not root.exists():
            print(f"[dataset] Skipping {ds_name!r} — path not found: {root}")
            continue

        fmt    = ds_cfg.get("format", "class_subfolders")
        weight = ds_cfg.get("weight", 1.0)

        print(f"[dataset] Scanning {ds_name!r} ({ds_cfg['description']}) …")

        if fmt == "class_subfolders":
            raw = _scan_class_subfolders(root, skip_masks=ds_cfg.get("skip_masks", True))
            new = []
            for s in raw:
                path = s[0]
                if deduplicate and path in seen_paths:
                    continue
                seen_paths.add(path)
                new.append(s)

        elif fmt == "class_subfolders_with_masks":
            raw = _scan_class_subfolders_with_masks(
                root,
                min_mask_area_frac=ds_cfg.get("min_mask_area_frac", 0.01),
            )
            # Mask-guided crops always get through — they are distinct samples
            new = raw

        else:
            print(f"[dataset] Unknown format {fmt!r} for {ds_name!r}, skipping")
            continue

        # Apply per-dataset weight via integer repetition + fractional chance
        weighted = []
        full_reps   = int(weight)
        frac_chance = weight - full_reps
        for s in new:
            for _ in range(full_reps):
                weighted.append(s)
            if frac_chance > 0 and np.random.rand() < frac_chance:
                weighted.append(s)

        print(f"[dataset]   → {len(new)} images (×{weight:.1f} = {len(weighted)} weighted)")
        all_samples.extend(weighted)

    return all_samples


def _stratified_split(samples, train_frac, val_frac, seed=42):
    """Stratified split into train / val / test preserving class balance."""
    import random
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)
    train, val, test = [], [], []
    for lbl, items in by_class.items():
        rng.shuffle(items)
        n       = len(items)
        n_train = int(n * train_frac)
        n_val   = int(n * val_frac)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class — handles both normal and mask-cropped samples
# ─────────────────────────────────────────────────────────────────────────────

class BUSIDataset(Dataset):
    """
    Unified dataset supporting:
      - Normal samples:        (path, label)
      - Mask-guided crop:      (path, label, (x1,y1,x2,y2))

    Both go through the unified preprocessing pipeline.
    """

    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        path   = sample[0]
        label  = sample[1]
        # 3-tuple means mask-guided crop: (path, label, (x1,y1,x2,y2))
        crop_box = sample[2] if len(sample) == 3 else None

        # ── Load raw image ────────────────────────────────────────────────────
        raw = load_image(path)   # grayscale uint8

        # ── Apply mask crop BEFORE the preprocessing pipeline ─────────────────
        if crop_box is not None:
            x1, y1, x2, y2 = crop_box
            # Clamp to image bounds (mask coords might be slightly off)
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(raw.shape[1], x2); y2 = min(raw.shape[0], y2)
            if x2 > x1 and y2 > y1:
                raw = raw[y1:y2, x1:x2]

        # ── Unified preprocessing (same as API) ───────────────────────────────
        img = preprocess_image(raw, augment=self.augment)
        # img: float32 [0,1], shape (224, 224)

        # ── Convert to 3-channel tensor for EfficientNet ──────────────────────
        tensor = torch.from_numpy(img).float().unsqueeze(0).repeat(3, 1, 1)

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        return tensor, label


def get_dataloaders(batch_size, seed=42):
    """
    Scan all enabled datasets, combine, stratified-split, return DataLoaders.
    Replaces the old single-dataset get_dataloaders(busi_root, ...).
    """
    # ── Scan & combine ────────────────────────────────────────────────────────
    dataset_summary()
    samples = scan_all_datasets()

    if not samples:
        raise RuntimeError(
            "No images found across any enabled dataset.\n"
            "Set BUSI_DIR / BUSBRA_DIR / BUSI_GT_DIR env vars and check\n"
            "that each folder has benign/ malignant/ normal/ subfolders."
        )

    counts = Counter(s[1] for s in samples)
    total  = len(samples)
    print(f"\n[dataset] Combined total: {total} samples")
    for k, v in sorted(counts.items()):
        pct = v / total * 100
        print(f"  {CLASS_NAMES[k]:<12} {v:>5} ({pct:.1f}%)")

    # ── Stratified split ──────────────────────────────────────────────────────
    train_s, val_s, test_s = _stratified_split(
        samples, CONFIG["train_split"], CONFIG["val_split"], seed
    )
    print(f"\n[dataset] Split → train: {len(train_s)} | val: {len(val_s)} | test: {len(test_s)}")

    train_ds = BUSIDataset(train_s, augment=True)
    val_ds   = BUSIDataset(val_s,   augment=False)
    test_ds  = BUSIDataset(test_s,  augment=False)

    # ── WeightedRandomSampler (handles class imbalance) ───────────────────────
    label_counts = Counter(s[1] for s in train_s)
    n_train      = len(train_s)
    class_wts    = {lbl: n_train / cnt for lbl, cnt in label_counts.items()}
    sample_wts   = [class_wts[s[1]] for s in train_s]
    sampler      = WeightedRandomSampler(sample_wts, len(sample_wts), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)

    # CrossEntropy class weights (inverse frequency, for QuantumLoss)
    ce_weights = torch.tensor(
        [n_train / label_counts[i] for i in range(len(CLASS_NAMES))],
        dtype=torch.float32,
    )
    ce_weights /= ce_weights.sum()

    return train_loader, val_loader, test_loader, ce_weights


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device,
              train=True, grad_accum=1):
    model.train() if train else model.eval()
    total_loss, all_labels, all_preds = 0.0, [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        if train:
            optimizer.zero_grad()
        for step, (imgs, labels) in enumerate(tqdm(loader, leave=False)):
            imgs   = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)

            if hasattr(criterion, "forward") and "model" in criterion.forward.__code__.co_varnames:
                loss = criterion(logits, labels, model) / grad_accum
            else:
                loss = criterion(logits, labels) / grad_accum

            if train:
                loss.backward()
                if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                    # Tighter clip for quantum weights (noisy parameter-shift gradients)
                    quantum_params = [p for n,p in model.named_parameters()
                                      if p.grad is not None and "quantum_weights" in n]
                    classical_params = [p for n,p in model.named_parameters()
                                        if p.grad is not None and "quantum_weights" not in n]
                    if quantum_params:
                        nn.utils.clip_grad_norm_(quantum_params,   max_norm=0.5)
                    if classical_params:
                        nn.utils.clip_grad_norm_(classical_params, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            total_loss += loss.item() * grad_accum
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(logits.argmax(1).cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds, class_names=CLASS_NAMES)
    return total_loss / len(loader), metrics["accuracy"], metrics["f1_macro"]


def plot_history(history, save_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, key, title in zip(axes,
        ["loss", "acc", "f1"],
        ["Loss", "Accuracy", "Macro F1"]):
        ax.plot(epochs, history[f"train_{key}"], label="Train", linewidth=2)
        ax.plot(epochs, history[f"val_{key}"],   label="Val",   linewidth=2, ls="--")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

    plt.suptitle("QCNN Training History", y=1.02, fontsize=14)
    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[train] History plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def train():
    set_seed(CONFIG["seed"])
    device = get_device()
    print(f"[train] Device: {device}")

    os.makedirs(CONFIG["results_dir"], exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_loader, val_loader, test_loader, ce_weights = get_dataloaders(
        CONFIG["batch_size"], CONFIG["seed"]
    )

    model = QCNNModel(pretrained=CONFIG["pretrained"]).to(device)

    # FIX 5: Focal loss — per-class alpha to handle malignant imbalance
    # alpha = [benign, malignant, normal] — upweight malignant
    criterion = FocalQuantumLoss(
        gamma           = 2.0,
        alpha           = [1.0, 2.0, 1.0],   # malignant gets 2x weight
        quantum_reg     = CONFIG["quantum_reg"],
        label_smoothing = CONFIG["label_smoothing"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    q_params = sum(p.numel() for n, p in model.named_parameters()
                   if p.requires_grad and "quantum_weights" in n)
    print(f"[train] Total trainable params : {n_params:,}")
    print(f"[train] Quantum circuit params : {q_params:,}")

    history = {k: [] for k in
               ["train_loss","val_loss","train_acc","val_acc","train_f1","val_f1"]}
    best_val_acc = 0.0

    # ── Phase 1: Frozen backbone ──────────────────────────────────────────────
    print("\n" + "="*60)
    print(" Phase 1 — Frozen backbone (quantum layers + classifier only)")
    print("="*60)
    model.freeze_backbone()

    # FIX 5: separate quantum optimizer with higher LR + tighter gradient clip
    quantum_params   = [p for n, p in model.named_parameters()
                        if p.requires_grad and "quantum_weights" in n]
    classical_params = [p for n, p in model.named_parameters()
                        if p.requires_grad and "quantum_weights" not in n]

    optimizer1 = AdamW([
        {"params": classical_params, "lr": CONFIG["phase1_lr"],      "weight_decay": 1e-4},
        {"params": quantum_params,   "lr": CONFIG["phase1_lr"] * 3,  "weight_decay": 0.0},
    ])
    scheduler1 = CosineAnnealingWarmRestarts(
        optimizer1, T_0=CONFIG["scheduler_T0"]
    )

    no_improve = 0
    for epoch in range(1, CONFIG["phase1_epochs"] + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, optimizer1, device,
            train=True, grad_accum=CONFIG["grad_accum_steps"]
        )
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, optimizer1, device, train=False
        )
        scheduler1.step(epoch)

        for k, v in zip(["train_loss","val_loss","train_acc","val_acc","train_f1","val_f1"],
                        [tr_loss, va_loss, tr_acc, va_acc, tr_f1, va_f1]):
            history[k].append(v)

        print(f"  P1 Ep {epoch:02d}/{CONFIG['phase1_epochs']} | "
              f"Loss {tr_loss:.4f}/{va_loss:.4f} | "
              f"Acc {tr_acc:.4f}/{va_acc:.4f} | F1 {va_f1:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            no_improve   = 0
            save_model(model, CONFIG["model_save_path"],
                       {"epoch": epoch, "val_acc": va_acc, "phase": 1})
            print(f"  ✓ Best model saved (val_acc={va_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= CONFIG["early_stopping_patience"]:
                print("  Early stopping (Phase 1)")
                break

    # ── Phase 2: Full fine-tuning ─────────────────────────────────────────────
    print("\n" + "="*60)
    print(" Phase 2 — Full fine-tuning (backbone + quantum layers)")
    print("="*60)
    model.unfreeze_backbone()

    # FIX 5: three param groups -- backbone / classical / quantum
    q_params_p2  = [p for n, p in model.named_parameters()
                    if p.requires_grad and "quantum_weights" in n]
    cl_params_p2 = [p for n, p in model.named_parameters()
                    if p.requires_grad and "backbone" not in n
                    and "quantum_weights" not in n]
    bb_params_p2 = list(model.backbone.parameters())

    optimizer2 = AdamW([
        {"params": bb_params_p2,  "lr": CONFIG["phase2_lr_backbone"], "weight_decay": 1e-4},
        {"params": cl_params_p2,  "lr": CONFIG["phase2_lr_quantum"],  "weight_decay": 1e-4},
        {"params": q_params_p2,   "lr": CONFIG["phase2_lr_quantum"] * 3, "weight_decay": 0.0},
    ])
    scheduler2 = CosineAnnealingWarmRestarts(
        optimizer2, T_0=CONFIG["scheduler_T0"]
    )

    no_improve = 0
    for epoch in range(1, CONFIG["phase2_epochs"] + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, optimizer2, device,
            train=True, grad_accum=CONFIG["grad_accum_steps"]
        )
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, optimizer2, device, train=False
        )
        scheduler2.step(epoch)

        for k, v in zip(["train_loss","val_loss","train_acc","val_acc","train_f1","val_f1"],
                        [tr_loss, va_loss, tr_acc, va_acc, tr_f1, va_f1]):
            history[k].append(v)

        print(f"  P2 Ep {epoch:02d}/{CONFIG['phase2_epochs']} | "
              f"Loss {tr_loss:.4f}/{va_loss:.4f} | "
              f"Acc {tr_acc:.4f}/{va_acc:.4f} | F1 {va_f1:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            no_improve   = 0
            save_model(model, CONFIG["model_save_path"],
                       {"epoch": epoch + CONFIG["phase1_epochs"],
                        "val_acc": va_acc, "phase": 2})
            # Also save as best_resnet18_busi.pth for API compatibility
            save_model(model, "models/best_resnet18_busi.pth",
                       {"val_acc": va_acc})
            print(f"  ✓ Best model saved (val_acc={va_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= CONFIG["early_stopping_patience"]:
                print("  Early stopping (Phase 2)")
                break

    # ── Test evaluation ───────────────────────────────────────────────────────
    print("\nEvaluating on test set …")
    from src.qcnn_model import load_model
    best_model = load_model(CONFIG["model_save_path"], device)
    _, test_acc, test_f1 = run_epoch(
        best_model, test_loader, criterion, optimizer2, device, train=False
    )
    print(f"\nTest Accuracy : {test_acc:.4f}")
    print(f"Test Macro F1 : {test_f1:.4f}")

    # Save history
    history_path = os.path.join(CONFIG["results_dir"], "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    plot_history(history, CONFIG["results_dir"])
    print(f"\n✓ Training complete. Best val accuracy: {best_val_acc:.4f}")
    return history


if __name__ == "__main__":
    train()
