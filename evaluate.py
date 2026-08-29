"""
evaluate.py
Run this ONCE after training to generate the full evaluation report.
Saves results/evaluation_report.json which the Dashboard reads.

Usage:
    python evaluate.py
"""

import os
import sys
import json
import numpy as np
import torch
from collections import defaultdict
from pathlib import Path

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from src.improved_training_config import CONFIG
from src.qcnn_model import load_model
from src.utils import set_seed, get_device, compute_metrics

# Reuse dataset scanner from train_qcnn
from train_qcnn import scan_all_datasets, _stratified_split, BUSIDataset

from torch.utils.data import DataLoader

CLASS_NAMES  = CONFIG["class_names"]
RESULTS_DIR  = CONFIG["results_dir"]
MODEL_PATH   = CONFIG["model_save_path"]


def evaluate():
    set_seed(CONFIG["seed"])
    device = get_device()
    print(f"[evaluate] Device: {device}")
    print(f"[evaluate] Loading model from {MODEL_PATH} ...")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Run train_qcnn.py first.")
        return

    model = load_model(MODEL_PATH, device)
    model.eval()
    print("[evaluate] Model loaded.")

    # ── Rebuild test split (same seed = same split as training) ───────────────
    samples = scan_all_datasets()
    _, _, test_s = _stratified_split(
        samples, CONFIG["train_split"], CONFIG["val_split"], CONFIG["seed"]
    )
    print(f"[evaluate] Test set: {len(test_s)} samples")

    test_ds     = BUSIDataset(test_s, augment=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    # ── Run inference on test set ─────────────────────────────────────────────
    all_labels = []
    all_preds  = []
    all_probs  = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs   = imgs.to(device)
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = np.argmax(probs, axis=1)

            all_labels.extend(labels.tolist())
            all_preds.extend(preds.tolist())
            all_probs.append(probs)

    all_probs = np.vstack(all_probs)

    # ── Compute full metrics ──────────────────────────────────────────────────
    metrics = compute_metrics(
        all_labels, all_preds,
        probs      = all_probs,
        class_names = CLASS_NAMES,
    )

    # ── Load training history ─────────────────────────────────────────────────
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    history      = {}
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        print(f"[evaluate] Loaded training history ({len(history.get('train_acc',[]))} epochs)")

    # ── Build per-class list ──────────────────────────────────────────────────
    report   = metrics["report"]
    per_class = []
    for cls in CLASS_NAMES:
        if cls in report:
            per_class.append({
                "name":      cls,
                "precision": round(report[cls]["precision"], 4),
                "recall":    round(report[cls]["recall"],    4),
                "f1":        round(report[cls]["f1-score"],  4),
                "support":   int(report[cls]["support"]),
            })

    # ── Build final report ────────────────────────────────────────────────────
    evaluation_report = {
        # Core metrics
        "accuracy":    round(metrics["accuracy"],  4),
        "f1_macro":    round(metrics["f1_macro"],  4),
        "auc_roc":     round(metrics["auc_roc"],   4) if metrics["auc_roc"] else None,
        "mcc":         round(metrics["mcc"],        4),
        "kappa":       round(metrics["kappa"],      4),

        # Classes
        "class_names": CLASS_NAMES,

        # Confusion matrix
        "confusion":   metrics["confusion"],

        # Per-class breakdown
        "per_class":   per_class,

        # Training curves (for charts)
        "train_acc":   [round(v, 4) for v in history.get("train_acc", [])],
        "val_acc":     [round(v, 4) for v in history.get("val_acc",   [])],
        "train_loss":  [round(v, 4) for v in history.get("train_loss",[])],
        "val_loss":    [round(v, 4) for v in history.get("val_loss",  [])],
        "train_f1":    [round(v, 4) for v in history.get("train_f1",  [])],
        "val_f1":      [round(v, 4) for v in history.get("val_f1",    [])],

        # Model info
        "model_path":  MODEL_PATH,
        "test_samples": len(test_s),
        "dataset":     "BUSI + BUSI-GT",
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    report_path = os.path.join(RESULTS_DIR, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(evaluation_report, f, indent=2)

    print(f"\n[evaluate] Report saved → {report_path}")

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "="*50)
    print(" EVALUATION RESULTS")
    print("="*50)
    print(f"  Test Accuracy  : {evaluation_report['accuracy']*100:.2f}%")
    print(f"  Test F1 Macro  : {evaluation_report['f1_macro']:.4f}")
    print(f"  AUC-ROC        : {evaluation_report['auc_roc']:.4f}" if evaluation_report['auc_roc'] else "  AUC-ROC        : N/A")
    print(f"  MCC            : {evaluation_report['mcc']:.4f}")
    print(f"  Cohen's Kappa  : {evaluation_report['kappa']:.4f}")
    print()
    print("  Per-class:")
    for c in per_class:
        print(f"    {c['name']:<12} P={c['precision']:.3f}  R={c['recall']:.3f}  F1={c['f1']:.3f}  (n={c['support']})")
    print()
    print("  Confusion Matrix:")
    header = "              " + "  ".join(f"{n[:6]:>6}" for n in CLASS_NAMES)
    print(header)
    for i, row in enumerate(evaluation_report["confusion"]):
        label = f"  {CLASS_NAMES[i]:<12}"
        vals  = "  ".join(f"{v:>6}" for v in row)
        print(label + vals)
    print("="*50)
    print("\n✓ Dashboard will now show real metrics.")
    print("  Refresh http://localhost:5173/dashboard")


if __name__ == "__main__":
    evaluate()
