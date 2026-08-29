"""
src/utils.py — Shared utility helpers.
"""

import os
import random
import csv
from typing import Dict, List

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    cohen_kappa_score, matthews_corrcoef,
    confusion_matrix,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_metrics(
    labels: List[int],
    preds:  List[int],
    probs:  np.ndarray = None,
    class_names: List[str] = None,
) -> Dict:
    """
    Returns accuracy, macro F1, AUC (if probs given), MCC, kappa,
    per-class precision/recall/F1, and confusion matrix.
    """
    from sklearn.metrics import classification_report
    labels_np = np.array(labels)
    preds_np  = np.array(preds)

    acc    = float(accuracy_score(labels_np, preds_np))
    f1     = float(f1_score(labels_np, preds_np, average="macro", zero_division=0))
    mcc    = float(matthews_corrcoef(labels_np, preds_np))
    kappa  = float(cohen_kappa_score(labels_np, preds_np))
    cm     = confusion_matrix(labels_np, preds_np).tolist()

    auc = None
    if probs is not None and probs.shape[1] > 1:
        try:
            from sklearn.preprocessing import label_binarize
            n_cls = probs.shape[1]
            y_bin = label_binarize(labels_np, classes=list(range(n_cls)))
            auc   = float(roc_auc_score(y_bin, probs, multi_class="ovr", average="macro"))
        except Exception:
            auc = None

    report = classification_report(
        labels_np, preds_np,
        target_names=class_names or [str(i) for i in range(max(preds_np) + 1)],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy":  acc,
        "f1_macro":  f1,
        "auc_roc":   auc,
        "mcc":       mcc,
        "kappa":     kappa,
        "confusion": cm,
        "report":    report,
    }


def save_results_csv(results: List[Dict], path: str):
    if not results:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"[utils] Results saved → {path}")


def plot_sample_predictions(model, loader, device, class_names, save_path, n=8):
    """Save a grid of n sample predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    imgs_shown, labels_shown, preds_shown = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            for i in range(imgs.shape[0]):
                if len(imgs_shown) >= n:
                    break
                logits = model(imgs[i:i+1].to(device))
                pred   = logits.argmax(dim=1).item()
                imgs_shown.append(imgs[i])
                labels_shown.append(labels[i].item())
                preds_shown.append(pred)
            if len(imgs_shown) >= n:
                break

    fig, axes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 6))
    axes = axes.flatten()
    for i, (img, lbl, pred) in enumerate(zip(imgs_shown, labels_shown, preds_shown)):
        # img is (3, H, W) — take first channel
        ax = axes[i]
        ax.imshow(img[0].numpy(), cmap="gray")
        color = "green" if lbl == pred else "red"
        ax.set_title(
            f"GT: {class_names[lbl]}\nPred: {class_names[pred]}",
            color=color, fontsize=9,
        )
        ax.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[utils] Sample predictions → {save_path}")
