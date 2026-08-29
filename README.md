# OncoVision — Quantum-Classical CNN for Breast Cancer Detection

Hybrid quantum-classical neural network that classifies breast **ultrasound** images into
**benign / malignant / normal**, deployed as a full-stack app (FastAPI + React) with
quantum edge-map visualisation and live circuit simulation.

> Research context: *Early Detection of Breast Cancer Cells Using Quantum Image Processing* — Dept. of CSE (AI & ML).
> Dataset: [BUSI (Breast Ultrasound Images)](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) + BUSI-GT masks.

## Results (BUSI test set)

| Metric | Value |
|---|---|
| Accuracy | **81.99 %** |
| Macro-F1 | 0.8112 |
| AUC-ROC | **0.9469** |
| MCC | 0.7174 |

Per-class: benign F1 0.845 · malignant F1 0.789 (recall 0.891) · normal F1 0.952.
Full report in [`results/evaluation_report.json`](results/evaluation_report.json);
training curves in [`results/`](results/).

## Architecture (v3)

```
Ultrasound image (224×224)
  → unified preprocessing (CLAHE → denoise → bilateral → content-aware crop)   train == inference
  → EfficientNet-B0 backbone                          (B, 1280, 7, 7)
  → SE-Attention gradual compressor                   1280 → SE(1280) → 256 → 64 → 6
  → QuantumResidualBlock                              6 qubits · 3 layers · data re-uploading
                                                      multi-basis measurement (Z+X+Y)
                                                      residual bypass (anti barren-plateau)
  → MultiScaleClassifier                              dual-head → 3 classes
  → [Benign, Malignant, Normal]
```

Five accuracy improvements over v2 (`src/qcnn_model.py` header):
1. 6 qubits + 3 layers + data re-uploading (24 → 54 trainable quantum params)
2. SE-Attention gradual compression 1280 → 6 (replaces abrupt 1×1-conv squeeze)
3. Multi-basis measurement Z+X+Y (3× richer quantum output)
4. Residual bypass classical → quantum (anti barren-plateau skip)
5. Focal loss + separate quantum optimiser (targets hard samples)

Training: two-phase (10 epochs frozen backbone → 20 epochs fine-tune, lower LR).

## Repository layout

```
├── train_qcnn.py                # two-phase training entry point
├── evaluate.py                  # test-set evaluation → results/evaluation_report.json
├── src/
│   ├── improved_training_config.py   # all hyperparameters
│   ├── preprocessing.py              # unified pipeline (train == API)
│   ├── qcnn_model.py                 # EfficientNet + SE-Attention + quantum layers
│   ├── quantum_edge_detection.py      # quantum + classical Sobel edge maps
│   └── utils.py                      # metrics, seeding, helpers
├── api/
│   ├── main.py                       # FastAPI: /predict /batch_predict /pipeline_run …
│   └── model_loader.py               # singleton model + unified inference
├── frontend/                         # React + Vite + Tailwind
│   └── src/pages/                    # Home, Detect, Dashboard, Simulation, About
├── results/                          # evaluation_report.json, training history + plot
└── requirements.txt
```

## Quick start

```bash
# 1. Backend
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Dataset — download BUSI from Kaggle (link above), then:
export BUSI_ARCHIVE_DIR=/path/to/Dataset_BUSI_with_GT

# 3. Train (~5–15 min/epoch on CPU; quantum circuits are slow by design)
python train_qcnn.py

# 4. Serve the API
uvicorn api.main:app --reload --port 8000

# 5. Frontend
cd frontend && npm install --legacy-peer-deps && npm run dev
# → http://localhost:5173
```

Weights: `models/best_qcnn.pth` is produced by training (not committed — run training
or place your checkpoint there; `MODEL_PATH` env var overrides).

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | status, device, cache info |
| POST | `/predict` | single image → classification + quantum edge map |
| POST | `/batch_predict` | ZIP → CSV download |
| POST | `/pipeline_run` | ZIP → JSON summary |
| POST | `/pipeline_run_sse` | ZIP → SSE streaming progress |
| GET | `/metrics` | training metrics JSON |

`/predict` accepts PNG/JPG/BMP/TIFF/DICOM, `mode: "fast"` (classical Sobel) or
`"accurate"` (quantum Sobel). Response includes probabilities, confidence,
base64 edge image, and quantum circuit info (qubits, layers, params, entanglement).

## Tech stack

PyTorch 2.1 · PennyLane 0.35 (default.qubit simulator) · torchvision EfficientNet-B0 ·
FastAPI · Uvicorn · React 18 · Vite · Tailwind CSS · Framer Motion

## License

MIT
