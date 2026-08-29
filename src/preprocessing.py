"""
src/preprocessing.py
Unified preprocessing pipeline used by BOTH training AND inference.

FIX: Previously, training used a separate preprocessing inside BUSIDataset
     while the API used this file — causing a train/inference mismatch that
     hurt accuracy. Now both paths call preprocess_image() from here.
"""

import cv2
import numpy as np
from PIL import Image
import io
from src.improved_training_config import CONFIG


# ─────────────────────────────────────────────────────────────────────────────
# Core steps
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """Read image from disk → grayscale uint8. Flips if inverted."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    img = _fix_inversion(img)
    return img


def load_image_from_bytes(data: bytes, filename: str = "") -> np.ndarray:
    """Read image from raw bytes → grayscale uint8."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "png"

    if ext == "dcm":
        return _load_dicom_bytes(data)

    nparr = np.frombuffer(data, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Fallback via PIL
        pil = Image.open(io.BytesIO(data)).convert("L")
        img = np.array(pil, dtype=np.uint8)
    img = _fix_inversion(img)
    return img


def _load_dicom_bytes(data: bytes) -> np.ndarray:
    try:
        import pydicom
        ds  = pydicom.dcmread(io.BytesIO(data))
        arr = ds.pixel_array.astype(np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
        img = arr.astype(np.uint8)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return _fix_inversion(img)
    except ImportError:
        raise RuntimeError("pydicom not installed. Run: pip install pydicom")


def _fix_inversion(img: np.ndarray) -> np.ndarray:
    """Some ultrasound machines save white-on-black. Detect and flip."""
    mean = img.mean()
    if mean > 200:          # mostly bright → probably inverted
        img = 255 - img
    return img


def remove_artifacts(img: np.ndarray) -> np.ndarray:
    """
    Find the largest connected component (actual ultrasound cone) and
    mask out scanner labels, text overlays, and small bright spots.
    """
    _, binary = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return img
    # Largest component (skip background label 0)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask    = (labels == largest).astype(np.uint8) * 255
    return cv2.bitwise_and(img, img, mask=mask)


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE: improves local contrast without blowing out bright regions."""
    clahe = cv2.createCLAHE(
        clipLimit  = CONFIG["clahe_clip_limit"],
        tileGridSize = CONFIG["clahe_tile_grid"],
    )
    return clahe.apply(img)


def denoise(img: np.ndarray) -> np.ndarray:
    """Remove ultrasound speckle noise while preserving structure."""
    return cv2.fastNlMeansDenoising(img, h=CONFIG["denoise_h"])


def bilateral_filter(img: np.ndarray) -> np.ndarray:
    """Smooth while keeping edges sharp — ideal for tumor boundaries."""
    return cv2.bilateralFilter(
        img,
        CONFIG["bilateral_d"],
        CONFIG["bilateral_sigma_color"],
        CONFIG["bilateral_sigma_space"],
    )


def content_aware_crop(img: np.ndarray) -> np.ndarray:
    """
    Crop to the bounding box of the ultrasound content area.
    Removes empty black borders common in BUSI scans.
    """
    _, binary = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    # Add 2% padding
    pad_x = max(1, int(w * 0.02))
    pad_y = max(1, int(h * 0.02))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img.shape[1], x + w + pad_x)
    y2 = min(img.shape[0], y + h + pad_y)
    return img[y1:y2, x1:x2]


def aspect_ratio_resize(img: np.ndarray, target: int) -> np.ndarray:
    """
    Resize keeping aspect ratio, then pad to target×target square.
    Avoids distorting ultrasound cones.
    """
    h, w = img.shape[:2]
    scale = target / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    # Pad to square
    pad_top    = (target - new_h) // 2
    pad_bottom = target - new_h - pad_top
    pad_left   = (target - new_w) // 2
    pad_right  = target - new_w - pad_left

    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=0,
    )
    return padded


def normalize(img: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1] float32."""
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi - lo > 1e-8:
        img = (img - lo) / (hi - lo)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Unified pipeline (used by BOTH train_qcnn.py and api/main.py)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(
    img: np.ndarray,
    target_size: int = None,
    augment: bool = False,
) -> np.ndarray:
    """
    Full preprocessing pipeline → float32 [0,1] array of shape (target_size, target_size).

    Steps:
        artifact removal → CLAHE → denoise → bilateral filter
        → content-aware crop → aspect-ratio resize → pad → normalize

    Args:
        img        : grayscale uint8 numpy array
        target_size: output spatial size (default: CONFIG["image_size"])
        augment    : if True, apply random training augmentations

    Returns:
        float32 numpy array of shape (target_size, target_size)
    """
    if target_size is None:
        target_size = CONFIG["image_size"]

    img = remove_artifacts(img)
    img = apply_clahe(img)
    img = denoise(img)
    img = bilateral_filter(img)
    img = content_aware_crop(img)
    img = aspect_ratio_resize(img, target_size)

    if augment:
        img = _apply_augmentation(img)

    img = normalize(img)
    return img


def _apply_augmentation(img: np.ndarray) -> np.ndarray:
    """Random augmentation applied only during training."""
    # Horizontal flip
    if CONFIG["augment_hflip"] and np.random.rand() > 0.5:
        img = cv2.flip(img, 1)

    # Vertical flip
    if CONFIG["augment_vflip"] and np.random.rand() > 0.5:
        img = cv2.flip(img, 0)

    # Random rotation
    max_angle = CONFIG["augment_rotation"]
    if max_angle > 0:
        angle = np.random.uniform(-max_angle, max_angle)
        h, w  = img.shape
        M     = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img   = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Brightness jitter
    b = CONFIG["augment_brightness"]
    if b > 0:
        delta = np.random.uniform(-b * 255, b * 255)
        img   = np.clip(img.astype(np.float32) + delta, 0, 255).astype(np.uint8)

    # Contrast jitter
    c = CONFIG["augment_contrast"]
    if c > 0:
        factor = np.random.uniform(1 - c, 1 + c)
        mean   = img.mean()
        img    = np.clip(mean + factor * (img.astype(np.float32) - mean), 0, 255).astype(np.uint8)

    return img


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrappers
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_from_file(path: str, augment: bool = False) -> np.ndarray:
    img = load_image(path)
    return preprocess_image(img, augment=augment)


def preprocess_from_bytes(
    data: bytes,
    filename: str = "",
    augment: bool = False,
) -> np.ndarray:
    img = load_image_from_bytes(data, filename)
    return preprocess_image(img, augment=augment)
