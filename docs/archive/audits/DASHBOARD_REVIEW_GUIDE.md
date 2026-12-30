# CryptoViT Reviewer Dashboard Launch Guide

## Active baseline and metric handling (updated 24 October 2026)

The API loads only the checkpoint selected by `baseline.checkpoint` in `configs/base.yaml`, or `CRYPTOVIT_BASELINE_CHECKPOINT`. The Dashboard reads training and test artifacts from the experiment directory containing that active checkpoint. The earlier five-epoch baseline remains available under `experiments/review_baseline_20261022_211230/` and is not automatically selected when the configured path is changed.

The current selection is `experiments/standard_vit_cifar10_improvement_20261024/checkpoints/checkpoint_epoch0054_acc0.6990.pt`. It was selected at 69.90% validation accuracy and measured 69.11% accuracy on the official CIFAR-10 test set. Macro precision, recall and F1 were 69.04%, 69.11% and 68.98%. See `experiments/standard_vit_cifar10_improvement_20261024/EXPERIMENT_REPORT.md` for the complete comparison, per-class results and experiment limitations. Restart any already-running API process after changing the configured checkpoint; a running process keeps its startup-loaded model.

The training command for the full-data `vit_tiny` baseline is:

```powershell
.venv\Scripts\python.exe scripts\train_review_baseline.py --epochs 30 --batch-size 64 --train-samples 45000 --val-samples 5000 --seed 42
```

This uses the official 50,000 CIFAR-10 training examples split into seeded, stratified 45,000 training and 5,000 validation examples. The official test set is evaluated after selecting the checkpoint by validation accuracy. Training uses 96×96 RGB images, CIFAR-10 normalization, random crop padding 4 and horizontal flip. Evaluation preprocessing is deterministic resize and normalization and matches the API.

Encryption statistics are returned alongside the specific encryption result. “Changed values” and mean intensity difference compare plaintext to the transformed image; they are not controlled NPCR/UACI cryptanalysis or evidence of cryptographic security. The API no longer serves metrics from a process-global last-request cache or returns a key hash. CryptoViT has one completed fixed-key run on encrypted inputs; multi-key and unseen-key claims remain pending.

**Document Purpose:** Reviewer guide for evaluating the **CryptoViT** demonstration interface and the verified standard Vision Transformer (`vit_tiny`) baseline.  
**Project:** CryptoViT — Chaos-Assisted Vision Transformer for Privacy-Preserving Classification  
**Target Review Date:** Monday, 26 October 2026  
**Institution:** VIT Bhopal University (B.Tech Capstone)

---

## 1. System Overview & Implementation Status

| Component | Status | Key Metrics / Evidence |
| :--- | :--- | :--- |
| **Standard ViT Baseline** | ✅ **Trained & Audited** | `vit_tiny` (525,994 params), **69.11% accuracy** on the 10,000-image official CIFAR-10 test set |
| **Unit Test Suite** | ✅ **Passed** | **170/170 collected tests passed in the latest verification (2026-11-14)**, including CryptoViT keyed-forward, encrypted-dataset, trainer, API and dashboard tests |
| **Hyperchaotic Transformation Module** | ✅ **Functional Reversibility Verified** | Reversible 4D hyperchaotic map + pixel permutation + DNA dynamic diffusion (exact round-trip on tested inputs) |
| **FastAPI Backend (`api/main.py`)** | ✅ **Operational** | Strict checkpoint loading; blocks untrained model inference |
| **Streamlit Dashboard (`dashboard/app.py`)** | ✅ **Operational** | 5 comprehensive review tabs with live backend integration |
| **CryptoViT Encrypted Model** | ✅ **One fixed-key run completed** | **32.79%** encrypted official-test accuracy (chance 10%, plaintext baseline 69.11%); see the [fixed-key report](experiments/cryptovit_cifar10_fixedkey_20261114/EXPERIMENT_REPORT.md). Mismatched-key accuracy 33.46% — key conditioning not demonstrated |
| **Multi-key / unseen-key evaluation** | ⏳ **Protocol prepared, not run** | Smoke-tested machinery only; no generalization claim |

---

## 2. Verified Baseline Artifact Locations

All baseline assets reside in an isolated, git-ignored directory:
`experiments/review_baseline_20261022_211230/`

- **Trained Model Checkpoint:**  
  `experiments/review_baseline_20261022_211230/checkpoints/checkpoint_epoch0005_acc0.3110.pt` (6,384,302 bytes, approx. 6.38 MB decimal / 6.09 MiB binary)
- **Detailed Audit Reports:**  
  - `CRYPTOVIT_EXISTING_IMPLEMENTATION_AUDIT.md` (Initial system audit)  
  - `BASELINE_TRAINING_AUDIT.md` (Independent verification of checkpoint & metrics)  
  - `experiments/review_baseline_20261022_211230/REVIEW_BASELINE_REPORT.md` (Training execution report)
- **Training Progression & Test Metrics:**  
  - `history.json` (Per-epoch train/val loss & accuracy)  
  - `test_metrics.json` (Held-out 10,000-image evaluation metrics)  
  - `run_metadata.json` (Environment, seed, parameter configuration)  
  - `loss_acc_curves.png` & `confusion_matrix.png` (Visualizations)

---

## 3. Environment & Hardware Prerequisites

- **Python Version:** Python 3.11 (Windows)
- **Virtual Environment:** `.\.venv`
- **PyTorch Build:** `torch 2.5.1+cu121`, `torchvision 0.20.1+cu121`
- **Acceleration:** CUDA enabled (tested on NVIDIA GeForce RTX 2050 GPU; CPU fallback supported)

---

## 4. How to Launch the Application (Step-by-Step)

The application requires running the **FastAPI backend** and the **Streamlit frontend** in two separate PowerShell terminals opened at your repository root directory:

### Terminal 1: Start the FastAPI Backend
From your repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

*Expected console output:*
```
INFO:     CryptoViT API starting up on device: cuda
INFO:     Successfully loaded trained baseline model from .../checkpoint_epoch0054_acc0.6990.pt (strict=True)
INFO:     Loaded validated CryptoViT from .../cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt (strict=True, key policy=fixed_key)
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

---

### Terminal 2: Start the Streamlit Dashboard
From your repository root, in a second terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

*Expected console output:*
```
  You can now view your Streamlit app in your browser.
  Local URL: http://127.0.0.1:8501
```

Access the interface in your browser at:  
👉 **`http://127.0.0.1:8501`**

---

## 5. Reviewer Demonstration Workflow

The dashboard contains 5 dedicated tabs tailored for the project review:

### Tab 1: Project Overview
- Explains the core privacy challenge in cloud computer vision.
- Displays an ASCII system architecture flowchart showing the parallel roles of the Standard ViT baseline vs. CryptoViT.
- Discloses the current project milestone status.

### Tab 2: Hyperchaotic Encryption Demonstration
- **Upload Image or Load CIFAR-10 Sample**: Click *"Load Local CIFAR-10 Test Sample"* or upload an image.
- **Encrypt**: Set a secret key and click *"🔒 Encrypt Image"*. The interface renders the ciphertext representation and reports available statistical metrics (information entropy, NPCR, UACI, and horizontal correlation).
- **Decrypt**: Click *"🔓 Decrypt Image"*. The interface recovers the original pixels and programmatically verifies **exact mathematical invertibility** (`Array difference = 0`).
- **Scope Qualification**: The round-trip test verifies functional reversibility for the tested inputs and matching keys. It does not establish cryptographic security or independently validate the statistical and dynamical properties of the hyperchaotic generator.

### Tab 3: Standard ViT Baseline Classification
- Evaluates the **trained `vit_tiny` baseline checkpoint** on plaintext images.
- Preprocesses images using the exact 96×96 resolution and CIFAR-10 empirical normalization used during training.
- Displays verified ground truth only for built-in CIFAR-10 samples; uploads remain unknown. Shows the predicted class, top-five softmax scores and match status.
- Explains that softmax scores are model outputs and are not necessarily calibrated probabilities of correctness.
- Inspects real finite logit values.

### Tab 4: Baseline Training Results
- Dynamically loads and plots the saved experiment artifacts (`history.json`, `test_metrics.json`).
- Displays the training & validation loss/accuracy curves.
- Renders the normalized confusion matrix across all 10 CIFAR-10 classes on the 10,000-image official test set.
- Highlights the active checkpoint's held-out test accuracy of **69.11%** and selected validation accuracy of **69.90%**.
- Loads plots and metrics from the experiment directory associated with the checkpoint reported by the API.

### Tab 5: CryptoViT Development Status
- Demonstrates the full encrypted workflow: plaintext → 96×96 resize → encryption → **ciphertext + matching key** → CryptoViT prediction, with top-five output and no decryption before classification.
- Offers separate decryption only to demonstrate reversibility, and shows encryption statistics for the produced ciphertext.
- States the fixed-key limitation, the measured 32.79% encrypted-test accuracy, and that key conditioning is not demonstrated by that run.
- Proves that the API refuses to serve fake or randomly initialized weights for CryptoViT (HTTP 503 when no validated checkpoint, HTTP 400 for a non-matching key).

---

## 6. Privacy & Trust Boundary Disclosure

1. **Client-Server Privacy Boundary**: In this prototype demonstration, image bytes are sent over `http://127.0.0.1:8000` to the local API. The host receives the image and key to perform encryption. This is an algorithmic proof-of-concept; it does not yet provide end-to-end client-side sandboxing or hardware-enclave guarantees.
2. **Statistical vs Cryptographic Security**: Entropy (~7.80) and NPCR (~99.6%) metrics measure visual dispersion and diffusion. They demonstrate transformation efficacy for neural networks, but do not replace formal cryptographic security proofs.

---

## 7. Troubleshooting & FAQ

- **"API Backend Offline" in Dashboard sidebar**: Ensure Terminal 1 is running `uvicorn api.main:app --port 8000`. Verify `http://127.0.0.1:8000/health` returns `{"status": "ok"}`.
- **"Baseline ViT Checkpoint Not Loaded"**: Verify `baseline.checkpoint` in `configs/base.yaml` points to an existing compatible checkpoint. Restart any already-running API process after changing this setting.
- **Port 8000 or 8501 already in use**: Use a different port (e.g., `--port 8001`) and update the "FastAPI Backend URL" field in the dashboard sidebar.
- **Test validation**: To re-run the full project test suite:
  ```powershell
  $env:PYTHONDONTWRITEBYTECODE = "1"
  .\.venv\Scripts\python.exe -m pytest tests -v
  ```
