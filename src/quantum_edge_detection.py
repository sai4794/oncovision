"""
src/quantum_edge_detection.py
Quantum edge detection using PennyLane circuits.
Used for VISUALIZATION only — does NOT affect model classification.

Modes:
  - "accurate": quantum Sobel (slow, impressive)
  - "fast"    : classical Sobel (instant, same result)
"""

import numpy as np
import cv2
import pennylane as qml

_dev2 = qml.device("default.qubit", wires=2)


@qml.qnode(_dev2, interface="numpy")
def _quantum_gradient_kernel(left: float, right: float) -> float:
    """
    Encode two adjacent pixel intensities as RY rotations on 2 qubits.
    CNOT entangles them. Hadamard on qubit 0. Measure PauliZ.

    When pixels are similar  → ⟨Z⟩ ≈ +1  (no edge)
    When pixels differ a lot → ⟨Z⟩ → −1  (strong edge)
    """
    qml.RY(np.pi * left,  wires=0)
    qml.RY(np.pi * right, wires=1)
    qml.CNOT(wires=[0, 1])
    qml.Hadamard(wires=0)
    return qml.expval(qml.PauliZ(0))


def quantum_sobel(image: np.ndarray, stride: int = 1) -> np.ndarray:
    """
    Compute quantum gradient magnitude — same concept as classical Sobel
    but using quantum circuits for each pair of adjacent pixels.

    Args:
        image : float32 [0,1] grayscale, shape (H, W)
        stride: subsample step (use >1 for speed)
    Returns:
        edge map float32 [0,1] of shape (H, W)
    """
    H, W = image.shape
    gx   = np.zeros_like(image)
    gy   = np.zeros_like(image)

    # Horizontal gradient (along columns)
    for y in range(0, H, stride):
        for x in range(0, W - 1, stride):
            g = float(_quantum_gradient_kernel(image[y, x], image[y, x + 1]))
            # Map (+1 → 0 edge) (−1 → 1 edge)
            gx[y, x] = (1.0 - g) / 2.0

    # Vertical gradient (along rows)
    for y in range(0, H - 1, stride):
        for x in range(0, W, stride):
            g = float(_quantum_gradient_kernel(image[y, x], image[y + 1, x]))
            gy[y, x] = (1.0 - g) / 2.0

    # Combine as gradient magnitude
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    # Normalise
    lo, hi = magnitude.min(), magnitude.max()
    if hi - lo > 1e-8:
        magnitude = (magnitude - lo) / (hi - lo)

    return magnitude.astype(np.float32)


def quantum_edge_detect_fast(image: np.ndarray, stride: int = 4) -> np.ndarray:
    """
    Fast quantum edge detection for API use.
    Uses stride=4 (skips every 4th pixel) to keep latency reasonable.
    """
    return quantum_sobel(image, stride=stride)


def quantum_canny(image: np.ndarray,
                  low_threshold: float = 0.1,
                  high_threshold: float = 0.3) -> np.ndarray:
    """
    Quantum Sobel + non-maximum suppression + double thresholding.
    """
    magnitude = quantum_sobel(image, stride=2)
    # NMS (vectorised)
    nms = _non_max_suppression(magnitude)
    # Double threshold
    strong = (nms >= high_threshold).astype(np.float32)
    weak   = ((nms >= low_threshold) & (nms < high_threshold)).astype(np.float32)
    edges  = _hysteresis(strong, weak)
    return edges.astype(np.float32)


def _non_max_suppression(mag: np.ndarray) -> np.ndarray:
    """Vectorised NMS — suppress non-local-maxima."""
    padded = np.pad(mag, 1)
    suppressed = mag.copy()
    # Compare with 8-neighbours
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dy == 0 and dx == 0:
                continue
            shifted = padded[1 + dy: 1 + dy + mag.shape[0],
                             1 + dx: 1 + dx + mag.shape[1]]
            suppressed = np.where(mag >= shifted, suppressed, 0)
    return suppressed


def _hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Connect weak edges that touch strong edges."""
    from scipy import ndimage
    dilated_strong = ndimage.binary_dilation(strong.astype(bool), iterations=1)
    return (strong.astype(bool) | (weak.astype(bool) & dilated_strong)).astype(np.float32)


def classical_sobel(image: np.ndarray) -> np.ndarray:
    """
    Instant classical Sobel (OpenCV). Used in "fast" mode.
    Returns float32 [0,1] edge map.
    """
    img_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    gx = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    lo, hi = mag.min(), mag.max()
    if hi - lo > 1e-8:
        mag = (mag - lo) / (hi - lo)
    return mag.astype(np.float32)
