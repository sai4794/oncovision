"""
api/model_loader.py
Singleton model loader — loads the QCNN model once at startup.

FIX: Uses the SAME preprocess_from_bytes() from src/preprocessing.py
     as training, eliminating the train/inference preprocessing mismatch.
"""

import os
import logging
import numpy as np
import torch

from src.qcnn_model import QCNNModel, load_model
from src.preprocessing import preprocess_from_bytes
from src.improved_training_config import CONFIG

logger = logging.getLogger(__name__)

CLASS_NAMES  = CONFIG["class_names"]          # ["benign", "malignant", "normal"]
MODEL_PATH   = os.environ.get("MODEL_PATH", CONFIG["model_save_path"])
IMG_SIZE     = CONFIG["image_size"]


class ModelLoader:
    """Singleton: call ModelLoader.get_instance() everywhere."""

    _instance = None

    def __init__(self):
        self.device = self._get_device()
        self.model  = None
        self._load()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load(self):
        if not os.path.exists(MODEL_PATH):
            logger.warning(
                f"Model file not found at {MODEL_PATH}. "
                "Using random-weight model — predictions will be garbage. "
                "Run train_qcnn.py first."
            )
            self.model = QCNNModel(pretrained=False).to(self.device)
            self.model.eval()
            return

        try:
            self.model = load_model(MODEL_PATH, self.device)
            logger.info(f"Model loaded from {MODEL_PATH} on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load model from {MODEL_PATH}: {e}")
            logger.warning("Falling back to random-weight model.")
            self.model = QCNNModel(pretrained=False).to(self.device)
            self.model.eval()

    def predict(self, image_bytes: bytes, filename: str = "") -> dict:
        """
        Run inference on raw image bytes.
        Uses the unified preprocessing pipeline (same as training).

        Returns:
            {
              "label":         str,
              "label_index":   int,
              "probabilities": [float, float, float],   # [benign, malignant, normal]
              "confidence":    float,
            }
        """
        # ── Unified preprocessing ─────────────────────────────────────────────
        img = preprocess_from_bytes(image_bytes, filename, augment=False)
        # img: float32 [0,1], shape (224, 224)

        # Convert to 3-channel tensor
        tensor = torch.from_numpy(img).float().unsqueeze(0).repeat(3, 1, 1)

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        tensor = tensor.unsqueeze(0).to(self.device)   # (1, 3, 224, 224)

        with torch.no_grad():
            logits = self.model(tensor)
            probs  = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        label_idx = int(np.argmax(probs))

        return {
            "label":         CLASS_NAMES[label_idx],
            "label_index":   label_idx,
            "probabilities": [round(p, 4) for p in probs],
            "confidence":    round(float(probs[label_idx]), 4),
        }

    def predict_batch(self, image_list: list) -> list:
        """
        Predict on a list of (bytes, filename) tuples.
        Returns list of prediction dicts.
        """
        results = []
        for img_bytes, filename in image_list:
            try:
                result = self.predict(img_bytes, filename)
                result["filename"] = filename
                result["error"]    = None
            except Exception as e:
                result = {
                    "filename":     filename,
                    "label":        "error",
                    "label_index":  -1,
                    "probabilities": [0, 0, 0],
                    "confidence":   0.0,
                    "error":        str(e),
                }
            results.append(result)
        return results
