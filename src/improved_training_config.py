"""
src/improved_training_config.py
Central configuration for the QCNN Breast Cancer Detection system.
All hyperparameters and paths live here. Import CONFIG from this file.

Multi-dataset support: BUSI + BUS-BRA + BUSI-with-GT (mask-guided)
Set env vars to point to each dataset root. Any combination works —
the scanner skips datasets whose path doesn't exist.
"""

import os

# ── Resolve dataset roots from env vars (fall back to sensible defaults) ──────
_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))


def _env(var, default):
    return os.environ.get(var, os.path.join(_ROOT, default))


CONFIG = {
    # ── Classes ───────────────────────────────────────────────────────────────
    "class_names":  ["benign", "malignant", "normal"],
    "class_to_idx": {"benign": 0, "malignant": 1, "normal": 2},
    "num_classes":  3,

    # ─────────────────────────────────────────────────────────────────────────
    # Multi-dataset paths
    # Set the corresponding env var to where you extracted each dataset.
    # Any dataset whose folder does not exist is silently skipped.
    # ─────────────────────────────────────────────────────────────────────────

    "datasets": {

        # ── Dataset 1: Original BUSI ─────────────────────────────────────────
        # Kaggle: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
        # Expected structure:
        #   Dataset_BUSI_with_GT/
        #       benign/      ← images + *_mask.png files (masks are skipped)
        #       malignant/
        #       normal/
        "busi": {
            "enabled":    True,
            "root":       _env("BUSI_DIR", r"C:\Users\saite\Downloads\archive (2)\Dataset_BUSI_with_GT"),
            "format":     "class_subfolders",   # benign/ malignant/ normal/
            "skip_masks": True,                 # skip files containing "_mask"
            "weight":     1.0,                  # sampling weight multiplier
            "description": "Original BUSI dataset (~780 images)",
        },

        # ── Dataset 2: BUS-BRA ───────────────────────────────────────────────
        # Kaggle: https://www.kaggle.com/datasets/luciorunning/busbra-breast-ultrasound
        # Expected structure:
        #   busbra/
        #       benign/
        #       malignant/
        #       normal/        ← may be absent; handled gracefully
        "busbra": {
            "enabled":    False,  # disabled -- BUS-BRA not available
            "root":       _env("BUSBRA_DIR", "busbra"),
            "format":     "class_subfolders",
            "skip_masks": True,
            "weight":     1.0,
            "description": "BUS-BRA dataset (~1,875 images, higher resolution)",
        },

        # ── Dataset 3: BUSI with GT (mask-guided) ────────────────────────────
        # Same Kaggle source as BUSI but we USE the masks here to generate
        # tightly-cropped lesion patches — fed in addition to the full images.
        # Set BUSI_GT_DIR to the same folder as BUSI_DIR, or a separate copy.
        # If it points to the same root as busi.root the scanner deduplicates.
        "busi_gt": {
            "enabled":       True,
            "root":          _env("BUSI_GT_DIR", r"C:\Users\saite\Downloads\archive (2)\Dataset_BUSI_with_GT"),
            "format":        "class_subfolders_with_masks",  # uses *_mask.png
            "skip_masks":    False,   # masks are READ, not skipped
            "weight":        0.5,     # half-weight: extra signal without overfitting
            "description":   "BUSI-GT mask-guided crops (~780 lesion patches)",
            # Minimum mask coverage to accept a crop (avoids tiny artefact masks)
            "min_mask_area_frac": 0.01,
        },
    },

    # ── Deduplication ─────────────────────────────────────────────────────────
    # If busi and busi_gt point to the same folder, the full images come from
    # busi and busi_gt only contributes the mask-cropped variants.
    # The scanner handles this automatically via path fingerprinting.
    "deduplicate_paths": True,

    # ── Image ─────────────────────────────────────────────────────────────────
    "image_size": 224,

    # ── Preprocessing (shared between training & inference) ───────────────────
    "clahe_clip_limit":      3.0,
    "clahe_tile_grid":       (8, 8),
    "denoise_h":             10,
    "bilateral_d":           9,
    "bilateral_sigma_color": 75,
    "bilateral_sigma_space": 75,

    # ── Augmentation (training only) ──────────────────────────────────────────
    "augment_hflip":      True,
    "augment_vflip":      False,
    "augment_rotation":   15,
    "augment_brightness": 0.2,
    "augment_contrast":   0.2,

    # ── Quantum ───────────────────────────────────────────────────────────────
    "n_qubits":        6,   # FIX 1: 4->6 qubits
    "n_layers":        3,   # FIX 1: must be 3 — circuit has 3 re-uploading iterations
    "quanv_channels":  6,   # matches n_qubits
    "backend":         "default.qubit",

    # ── Model ─────────────────────────────────────────────────────────────────
    "backbone":   "efficientnet_b0",
    "pretrained": True,

    # ── Training ──────────────────────────────────────────────────────────────
    "batch_size":       32,  # GPU can handle larger batch
    "grad_accum_steps": 2,   # effective batch 64, fewer steps needed on GPU
    "label_smoothing":  0.05, # FIX 5: focal loss handles this
    "quantum_reg":      0.005, # FIX 5: focal loss already regularises

    "phase1_lr":         5e-4,
    "phase1_epochs":     15,  # more epochs for 6-qubit circuit to settle

    "phase2_lr_backbone": 2e-5,
    "phase2_lr_quantum":  5e-4,
    "phase2_epochs":      30,  # deeper circuit needs more fine-tuning

    "early_stopping_patience": 15,  # patient with deeper quantum circuit
    "scheduler":    "cosine_warm_restarts",
    "scheduler_T0": 5,

    # ── Splits ────────────────────────────────────────────────────────────────
    "train_split": 0.70,
    "val_split":   0.15,
    "test_split":  0.15,
    "seed":        42,

    # ── Paths ─────────────────────────────────────────────────────────────────
    "model_save_path": "models/best_qcnn.pth",
    "results_dir":     "results",

    # ── API ───────────────────────────────────────────────────────────────────
    "predict_cache_size": int(os.environ.get("PREDICT_CACHE_SIZE", 64)),
    "max_upload_mb":      int(os.environ.get("MAX_UPLOAD_MB", 25)),
    "rate_limit_per_min": int(os.environ.get("RATE_LIMIT_PER_MIN", 0)),
    "allowed_origins": [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
}


# ── Convenience accessors ──────────────────────────────────────────────────────

def enabled_datasets():
    """Return list of dataset config dicts that are enabled."""
    return [d for d in CONFIG["datasets"].values() if d.get("enabled", True)]


def dataset_summary():
    """Print which datasets are enabled and whether their paths exist."""
    print("\n" + "="*60)
    print(" Dataset Configuration")
    print("="*60)
    for name, d in CONFIG["datasets"].items():
        exists = os.path.exists(d["root"])
        status = "✓ found" if exists else "✗ NOT FOUND (will skip)"
        flag   = "" if d["enabled"] else " [disabled]"
        print(f"  {name:<12} {status}{flag}")
        print(f"             {d['root']}")
        print(f"             {d['description']}")
    print("="*60)
    print(" Set env vars to override paths:")
    print("   BUSI_DIR    — original BUSI dataset root")
    print("   BUSBRA_DIR  — BUS-BRA dataset root")
    print("   BUSI_GT_DIR — BUSI-with-GT root (can equal BUSI_DIR)")
    print("="*60 + "\n")
