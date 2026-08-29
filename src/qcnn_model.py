"""
src/qcnn_model.py  —  UPGRADED v3
Hybrid Quantum-Classical Neural Network for breast ultrasound classification.

5 accuracy improvements over v2:
  FIX 1 — 6 qubits + 3 layers + data re-uploading  (24 -> 54 trainable Q params)
  FIX 2 — SE-Attention gradual compression 1280->6  (320x -> smooth funnel)
  FIX 3 — Multi-basis measurement Z+X+Y             (3x richer quantum output)
  FIX 4 — Residual bypass classical -> quantum      (anti barren-plateau skip)
  FIX 5 — Focal loss + separate quantum optimiser   (targets hard samples)

Architecture:
    EfficientNet-B0 backbone
    -> SEAttentionCompressor  (1280 -> SE(1280) -> 256 -> 64 -> N_QUBITS)
    -> QuantumResidualBlock   (6 qubits, 3 layers, re-uploading, multi-basis)
    -> MultiScaleClassifier   (Z+X+Y measurements -> dual-head -> 3 classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pennylane as qml
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from src.improved_training_config import CONFIG

N_QUBITS       = CONFIG["n_qubits"]
N_LAYERS       = CONFIG["n_layers"]
QUANV_CHANNELS = CONFIG["quanv_channels"]
BACKEND        = CONFIG["backend"]
NUM_CLASSES    = CONFIG["num_classes"]

_dev_quanv = qml.device(BACKEND, wires=N_QUBITS)


# -----------------------------------------------------------------------------
# FIX 2 -- SE-Attention Gradual Compressor
# -----------------------------------------------------------------------------

class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.excite(self.squeeze(x))
        return x * scale.view(scale.shape[0], -1, 1, 1)


class SEAttentionCompressor(nn.Module):
    """
    Gradual compression: 1280 -> SE(1280) -> 256 -> 64 -> N_QUBITS angles.
    Exposes intermediate 64-dim tensor for the residual bypass.
    """
    def __init__(self, in_channels=1280):
        super().__init__()
        self.se = SEBlock(in_channels, reduction=16)
        self.conv_compress = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.angle_proj = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, N_QUBITS),
            nn.Tanh(),
        )

    def forward(self, x):
        x      = self.se(x)
        feat64 = self.conv_compress(x)
        angles = self.angle_proj(feat64) * np.pi
        return feat64, angles


# -----------------------------------------------------------------------------
# FIX 1 + FIX 3 -- Data Re-uploading VQC with Multi-Basis Measurement
# -----------------------------------------------------------------------------

@qml.qnode(_dev_quanv, interface="torch", diff_method="parameter-shift")
def _reuploading_circuit(inputs, weights):
    """
    Re-uploading VQC: classical data is re-encoded before every variational layer.
    Proven to dramatically increase expressiveness of shallow circuits.
    (Perez-Salinas et al. 2020 -- Data re-uploading for a universal quantum classifier)

    Multi-basis output: measures PauliZ + PauliX + PauliY on all qubits.
    Returns 3 * N_QUBITS values instead of N_QUBITS.
    """
    for layer in range(N_LAYERS):
        # Re-upload classical features at every layer
        for i in range(N_QUBITS):
            qml.RY(inputs[i], wires=i)
            qml.RZ(inputs[i], wires=i)
        # Trainable entangling layer
        qml.StronglyEntanglingLayers(weights[layer:layer+1], wires=range(N_QUBITS))

    # FIX 3: measure in all three Pauli bases
    meas_z = [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    meas_x = [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]
    meas_y = [qml.expval(qml.PauliY(i)) for i in range(N_QUBITS)]
    return meas_z + meas_x + meas_y


class DataReuploadingQuanv(nn.Module):
    """
    Runs the re-uploading VQC per sample.
    Input:  (B, N_QUBITS)
    Output: (B, 3*N_QUBITS)
    Quantum weights always on CPU.
    """
    def __init__(self):
        super().__init__()
        # Init near zero -- avoids barren plateau at start of training
        self.quantum_weights = nn.Parameter(
            torch.Tensor(N_LAYERS, N_QUBITS, 3).uniform_(-np.pi / 4, np.pi / 4)
        )

    def _apply(self, fn):
        for name, module in self._modules.items():
            if module is not None:
                module._apply(fn)
        for key, buf in self._buffers.items():
            if buf is not None:
                self._buffers[key] = fn(buf)
        return self  # intentionally skip quantum_weights

    def forward(self, x):
        B   = x.shape[0]
        q_w = self.quantum_weights  # always CPU
        results = []
        for i in range(B):
            inp = x[i].detach().cpu()
            out = _reuploading_circuit(inp, q_w)
            results.append(torch.stack(out).float())
        return torch.stack(results).to(x.device)  # (B, 3*N_QUBITS)


# -----------------------------------------------------------------------------
# FIX 4 -- Quantum Residual Block
# -----------------------------------------------------------------------------

class QuantumResidualBlock(nn.Module):
    """
    FIX 4: output = quantum_out + |alpha| * classical_bypass

    Ensures gradients always flow even when quantum circuit is in barren plateau.
    alpha is learnable -- starts at 0.1, model decides the blend over training.
    """
    def __init__(self, classical_dim, quantum_out_dim):
        super().__init__()
        self.quantum    = DataReuploadingQuanv()
        self.shortcut   = nn.Linear(classical_dim, quantum_out_dim)
        self.alpha      = nn.Parameter(torch.tensor(0.1))
        self.layer_norm = nn.LayerNorm(quantum_out_dim)

    def forward(self, angles, classical_feats):
        q_out    = self.quantum(angles)
        bypass   = self.shortcut(classical_feats)
        combined = q_out + torch.abs(self.alpha) * bypass
        return self.layer_norm(combined)


# -----------------------------------------------------------------------------
# FIX 5 -- Focal Loss
# -----------------------------------------------------------------------------

class FocalQuantumLoss(nn.Module):
    """
    FIX 5: Focal Loss focuses training on hard/uncertain samples.
    FL(p) = -alpha * (1-p)^gamma * log(p)

    gamma=2 is standard. Per-class alpha handles class imbalance.
    Keeps quantum L2 regularisation to prevent barren plateaus.
    """
    def __init__(self, gamma=2.0, alpha=None, quantum_reg=0.005, label_smoothing=0.05):
        super().__init__()
        self.gamma           = gamma
        self.quantum_reg     = quantum_reg
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, targets, model):
        B, C = logits.shape
        # Label smoothing
        with torch.no_grad():
            smooth = torch.full_like(logits, self.label_smoothing / (C - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_probs = F.log_softmax(logits, dim=1)
        probs     = torch.exp(log_probs)
        p_t       = (probs * smooth).sum(dim=1)
        focal_w   = (1.0 - p_t) ** self.gamma
        ce        = -(smooth * log_probs).sum(dim=1)

        if self.alpha is not None:
            loss = (self.alpha[targets] * focal_w * ce).mean()
        else:
            loss = (focal_w * ce).mean()

        # Quantum L2 regularisation
        q_norm = sum(p.pow(2).sum() for n, p in model.named_parameters() if "quantum_weights" in n)
        return loss + self.quantum_reg * q_norm


# Keep QuantumLoss as alias for backward compatibility
QuantumLoss = FocalQuantumLoss


# -----------------------------------------------------------------------------
# Multi-Scale Classifier
# -----------------------------------------------------------------------------

class MultiScaleClassifier(nn.Module):
    """
    Two parallel heads (deep + shallow) whose outputs are blended.
    Ensemble effect within a single forward pass.
    """
    def __init__(self, in_features, num_classes=3):
        super().__init__()
        mid = max(16, in_features // 2)
        self.head_deep = nn.Sequential(
            nn.Linear(in_features, mid),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(mid, num_classes),
        )
        self.head_shallow = nn.Linear(in_features, num_classes)
        self.blend = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        w = torch.sigmoid(self.blend)
        return w * self.head_deep(x) + (1.0 - w) * self.head_shallow(x)


# -----------------------------------------------------------------------------
# Full Upgraded QCNNModel v3
# -----------------------------------------------------------------------------

class QCNNModel(nn.Module):
    """
    QCNNModel v3:
        EfficientNet-B0 backbone
        -> SEAttentionCompressor   [FIX 2]
        -> QuantumResidualBlock    [FIX 1, 3, 4]
        -> MultiScaleClassifier    [FIX 3]
    """

    def __init__(self, pretrained=True):
        super().__init__()

        weights       = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        eff           = efficientnet_b0(weights=weights)
        self.backbone = eff.features                  # (B, 1280, 7, 7)

        self.compressor = SEAttentionCompressor(1280)

        quantum_out_dim = 3 * N_QUBITS
        self.q_block    = QuantumResidualBlock(
            classical_dim   = 64,
            quantum_out_dim = quantum_out_dim,
        )

        self.dropout    = nn.Dropout(0.4)
        self.classifier = MultiScaleClassifier(quantum_out_dim, NUM_CLASSES)

    def quantum_parameters(self):
        for name, p in self.named_parameters():
            if "quantum_weights" in name or "q_block" in name:
                yield p

    def classical_non_backbone_parameters(self):
        for name, p in self.named_parameters():
            if "backbone" not in name and "quantum_weights" not in name:
                yield p

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, x):
        """x: (B, 3, 224, 224)  Returns logits: (B, 3)"""
        feats              = self.backbone(x)                  # (B, 1280, 7, 7)
        feat64, angles     = self.compressor(feats)            # (B,64), (B,N_QUBITS)
        q_out              = self.q_block(angles, feat64)      # (B, 3*N_QUBITS)
        logits             = self.classifier(self.dropout(q_out))
        return logits


# -----------------------------------------------------------------------------
# Save / Load
# -----------------------------------------------------------------------------

def save_model(model, path, extra=None):
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[save] Model saved -> {path}")


def load_model(path, device="cpu"):
    model = QCNNModel(pretrained=False)
    ckpt  = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model
