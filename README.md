# CryptoViT

Chaos-assisted Vision Transformer for privacy-preserving classification of encrypted images.

A skin-lesion image is scrambled with a secret key and the scrambled image is classified by a Vision
Transformer (ViT) without ever being decrypted. The project measures how much classification accuracy
survives encryption and how the choice of encryption scheme changes that.

> **Research prototype. Not a medical device and not for clinical use.** The encryption must not be
> used to protect real patient data. All experiments use the public DermaMNIST benchmark.

## Unified branch

This repository is the unified integration of two studies: the CIFAR-10
cipher study (`v1`, `v2`, `block<N>`, `cv_chaos_v3` schemes and encrypted-image
variants `A`-`D` at 96x96) and the MedMNIST medical study described below. The
FastAPI backend exposes model availability, encryption, decryption, plaintext
and ciphertext classification, key-condition experiments, provenance and saved
results. See [docs/UNIFIED_README.md](docs/UNIFIED_README.md) for the unified
architecture, checkpoint availability and backend workflow guide.

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Development](#development)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Limitations](#limitations)

## How it works

```
image (28x28 RGB) --encrypt(key)--> encrypted image --enlarge to 224x224--> normalise
      --> 196 patches of 16x16 --> Vision Transformer --> one of 7 lesion classes
```

Decryption exists only to show that encryption is lossless: with the right key the original image is
restored exactly; with a wrong key a scrambled image is returned.

### Encryption schemes (`encryption.scheme`)

| Scheme | What it does | Protection | Learnable by the ViT |
|---|---|---|---|
| `v1` (default) | 4D hyperchaotic key stream: pixel permutation, DNA-XOR substitution, chained XOR | Strong scrambling of every pixel, weak diffusion (one changed pixel changes only part of the output) | Poor (see Results) |
| `v2` | `v1` with an independent permutation and key stream per colour channel and a uniform shuffle | Removes the colour-channel leak and the non-uniform permutation of `v1`; diffusion still weak | Not evaluated |
| `block<B>` (e.g. `block2`) | Shuffles whole BxB blocks, plus a keyed channel order, per-block inversion and a pixel shuffle inside every block | Visual protection only: no diffusion, palette kept up to inversion, one scrambling per key | Good: for B=2 on 28x28 images enlarged to 224, one block is exactly one 16x16 ViT patch |

All schemes are exact bijections (`decrypt(encrypt(x)) == x`). Statistical checks (entropy, correlation,
key and plaintext sensitivity) are in `cryptovit.evaluation.security_metrics` and `docs/SECURITY.md`;
they are not a security proof. The key in the code is a public research key.

### Models compared

| Variant | Model | Input |
|---|---|---|
| A | Plain ViT | plaintext image |
| B | Plain ViT | encrypted image |
| C | ViT with `CryptoPatchEmbedding` (3x3 convolutional front end) | encrypted image |
| D | `CryptoViT`: C plus a key-aware positional encoding fed with an embedding of the key | encrypted image |

All variants share the data split, training settings and seed. The test set is used once, after
training, with the checkpoint selected on the validation set (best balanced accuracy). C and D train
with micro-batches of 32 and gradient accumulation (effective batch 128) to fit a 4 GB GPU.

### Dataset

[DermaMNIST](https://medmnist.com) (from HAM10000): 7 skin-lesion classes, 28x28 RGB images, official
split of 7,007 / 1,003 / 2,005 images. 67% of the training images are one class (melanocytic nevi), so
the loss is class-weighted and results are reported as balanced accuracy, per-class sensitivity and
AUC. License: CC BY-NC 4.0. MedMNIST is for research benchmarking and not for clinical use.

## Results

Measured once on the held-out test set (2,005 images), one training run per row (seed 42). Generated
from the saved results by `scripts/summarize_results.py`; full table with per-class sensitivity in
`docs/RESULTS.md`. Chance level is 14.3% balanced accuracy.

| Encryption | Variant | Model | Accuracy | Balanced accuracy | Macro AUC | Melanoma sensitivity | Epochs | Train time (min) |
|---|---|---|---|---|---|---|---|---|
| none (plaintext) | A | Plain ViT, plaintext image | 52.2% | 53.3% | 0.788 | 64.1% | 58 | 34 |
| per-pixel (v1) | B | Plain ViT, encrypted image | 12.9% | 19.4% | 0.573 | 48.0% | 51 | 36 |
| per-pixel (v1) | C | CryptoPatchEmbedding, encrypted image | 31.8% | 23.9% | 0.581 | 45.7% | 54 | 53 |
| per-pixel (v1) | D | CryptoViT (patch embedding + key-aware positions), encrypted image | 9.1% | 23.0% | 0.627 | 25.6% | 34 | 42 |
| block2 | B | Plain ViT, encrypted image | 46.5% | 53.6% | 0.809 | 65.0% | 60 | 41 |
| block2 | C | CryptoPatchEmbedding, encrypted image | 49.1% | 53.0% | 0.839 | 61.9% | 50 | 62 |
| block2 | D | CryptoViT (patch embedding + key-aware positions), encrypted image | 56.1% | 54.9% | 0.815 | 71.3% | 54 | 68 |

- The encryption scheme decides whether classifying encrypted images works: per-pixel scrambling leaves
  the models at 19-24% balanced accuracy, block-wise scrambling gives 53-55%, comparable to the
  plaintext model's 53.3%.
- The custom components (variants C and D) show no measurable accuracy gain over a plain ViT on
  block-encrypted images. Differences of a few points are within noise: single seed, and the rarest
  classes have only 23-29 test images.
- The block scheme is the weaker cipher. Changing one pixel changes about 20.5% of the output for the
  per-pixel scheme and exactly one pixel for the block scheme, against about 99.6% for a good cipher.

### One model for nine medical image types (MedMix)

`config=medmix` trains a single model on nine single-label 28x28 MedMNIST sets at once: skin
(DermaMNIST), blood, colon pathology, chest X-ray (pneumonia), retina OCT, breast ultrasound,
abdominal CT (OrganA), kidney tissue and fundus (RetinaMNIST), 56 classes in one label space. Up to
10,000 training images per set (63,341 in total, a fixed seeded subset), 30 epochs, block2
encryption, tested on the full official test sets (79,844 images). One run (seed 42) per row.

| Variant | Input | Accuracy | Balanced accuracy | Macro AUC | Macro F1 | Train time (min) |
|---|---|---|---|---|---|---|
| A | plaintext | 61.1% | 70.4% | 0.976 | 0.672 | 34 |
| B | block2-encrypted | 57.8% | 66.1% | 0.969 | 0.623 | 34 |
| D | block2-encrypted | 59.3% | 67.9% | 0.968 | 0.652 | 95 |

Balanced accuracy per dataset:

| Dataset | A | B | D |
|---|---|---|---|
| blood | 93.8% | 92.7% | 91.9% |
| chest X-ray (pneumonia) | 87.7% | 82.6% | 84.2% |
| abdominal CT (OrganA) | 84.9% | 76.8% | 83.4% |
| breast ultrasound | 81.4% | 78.6% | 74.8% |
| colon pathology | 78.6% | 78.5% | 77.5% |
| retina OCT | 71.3% | 59.7% | 64.3% |
| skin (DermaMNIST) | 57.4% | 56.2% | 57.9% |
| kidney tissue | 41.6% | 34.4% | 36.9% |
| fundus (RetinaMNIST) | 38.6% | 35.8% | 35.4% |

- Every model tells which of the nine image types it is looking at for at least 98.8% of test images.
- Encryption costs 4.3 (B) and 2.5 (D) points of balanced accuracy on average; most of the loss is
  on retina OCT, abdominal CT and kidney tissue.
- On skin the combined models match or beat the skin-only models above (57.4% vs 53.3% plaintext,
  57.9% vs 54.9% encrypted): training on the other image types does not hurt.

## Installation

Python 3.10 or newer. A CUDA build of PyTorch is recommended for training.

```bash
pip install -e ".[dev,api,dashboard]"
```

## Usage

```bash
# train and evaluate the variants on DermaMNIST (downloads the ~19 MB dataset on first use)
python scripts/run_ablation.py config=dermamnist ablation.variants=A,B,C,D \
    training.epochs=60 paths.experiments_dir=experiments/dermamnist

# the same with the block scheme (copy variant_A and result_A.json from the first run to reuse A)
python scripts/run_ablation.py config=dermamnist config=block2 ablation.variants=B,D,C \
    training.epochs=60 paths.experiments_dir=experiments/dermamnist_block2

# results table and security report from the saved measurements
python scripts/summarize_results.py
python scripts/security_report.py

# sample pictures for a demo (writes demo_images/ and presentation/)
python scripts/make_demo_pack.py --block 2 --variant D --replace-demo-images

# API (port 8000) and dashboard (port 8501); add --block 2 for the block-scheme models
python scripts/start_demo.py

# one model for nine medical image types; stops after ~4 h and resumes on the next run
python scripts/compute_medmix_stats.py
python scripts/run_ablation.py config=medmix config=block2 ablation.variants=A,B,D \
    ablation.max_hours=4 training.epochs=30 paths.experiments_dir=experiments/medmix

# hospital/cloud demo: the client encrypts locally, the server only sees the encrypted image
python scripts/start_demo.py --dataset-config medmix --block 2 --experiments experiments/medmix
python scripts/client_demo.py demo_images/1_safe_melanoma_test846.png

# known-plaintext attack and key binding (writes docs/ATTACKS.md)
python scripts/attack_analysis.py config=medmix config=block2 \
    paths.experiments_dir=experiments/medmix --key-binding
```

Training is resumable: state is saved after every epoch and rerunning a command continues where it
stopped; finished variants are skipped. In the dashboard, upload a 28x28 test image (the files in
`demo_images/` can be used) to see it encrypted, classified and decrypted with a right and a wrong key.

### API

`GET /health`, `GET /model_info`, `GET /schemes`, `GET /experiments`,
`GET /experiments/{name}`, `GET /results`, `GET /metrics`,
`POST /encrypt`, `POST /decrypt`, `POST /predict_plaintext`,
`POST /predict_ciphertext`, `POST /predict` (compatibility alias,
`encrypt_first` defaults to `false`) and `POST /compare`.

- `POST /encrypt` returns JSON by default (`image_png_base64`, `metrics`,
  `image_shape`, `key_hash`, `scheme`); `?raw=true` returns `image/png`.
- `CRYPTOVIT_PRIVACY_MODE` selects `ciphertext_only` (default) or
  `server_encrypts`. In `ciphertext_only`, `/predict` refuses
  `encrypt_first=true`; key-conditioned variant `D` still needs the request key
  for conditioning.
- The API never substitutes a key, model variant or encryption scheme. Keys
  and full key hashes are never logged or returned; responses carry at most the
  16-hex key fingerprint.
- Ciphertext is never resized; wrong sizes, blank keys and unknown schemes
  return `400`, missing model variants return `503`.
- Prediction responses include `provenance_verified` and `warnings`. An
  untrained model or a checkpoint without a verified provenance sidecar is
  clearly marked; the API does not present it as a validated result.

Full route, schema, privacy-mode and limitation documentation: [docs/API.md](docs/API.md).
Interactive docs at `/docs`.

## Configuration

- `configs/base.yaml` holds the defaults. `config=<name>` on the command line merges
  `configs/<name>.yaml` (`dermamnist`, `block2`, `cifar100`) and `key=value` overrides anything, for
  example `training.epochs=30` or `encryption.scheme=block2`.
- `training.class_weights` (`none` / `balanced`) and `training.select_metric` (`accuracy` /
  `balanced_accuracy`) are set for DermaMNIST in `configs/dermamnist.yaml`.
- The API reads `CRYPTOVIT_CONFIG` (comma separated, e.g. `dermamnist,block2`), `CRYPTOVIT_EXPERIMENTS`,
  `CRYPTOVIT_DEVICE`, `CRYPTOVIT_VARIANT` and `CRYPTOVIT_PRIVACY_MODE`; `scripts/start_demo.py` sets some
  of them. See [docs/API.md](docs/API.md).

Two optional Windows helpers protect a laptop during long runs: `scripts/thermal_guard.py` pauses a job
above a temperature limit and can pace it to a duty cycle, and `scripts/emergency_pause.py` freezes it
at a hard limit until a person resumes it. They only suspend and resume the training process.

## Development

```bash
ruff check .          # lint
ruff format .         # format
pytest                # tests (offline, no dataset download)
```

The same checks run in CI (`.github/workflows/ci.yml`) on Linux and Windows.

## Project structure

```
.github/workflows/   CI
api/                 FastAPI backend
configs/             YAML configs (base, dermamnist, block2, cifar100)
dashboard/           Streamlit demo
demo_images/         sample 28x28 test images to upload in the dashboard
docs/                results, security report, review guide, work log
presentation/        enlarged pictures of the samples (original, per-pixel, block)
scripts/             training, evaluation, reporting and demo entry points
src/cryptovit/
  datasets/          CIFAR and MedMNIST loading, encrypted datasets, shared splits
  encryption/        key streams, v1/v2 schemes, block scheme
  evaluation/        accuracy, balanced accuracy, sensitivity/specificity, AUC, security metrics
  inference/         service that loads the trained variants
  models/            ViT, CryptoPatchEmbedding, key-aware positional encoding, CryptoViT
  training/          trainer (mixed precision, cosine schedule, resumable), class weights
  utils/             config, logging, seeding
tests/               unit tests
```

## Documentation

- `docs/UNIFIED_README.md` - unified branch architecture, backend workflow guide and checkpoint availability
- `docs/API.md` - API routes, schemas, privacy modes and limitations
- `docs/RESULTS.md` - every result row with per-class sensitivity
- `docs/SECURITY.md` - measured security properties of the schemes
- `docs/ATTACKS.md` - known-plaintext attack and key binding of the trained models
- `docs/REVIEW_GUIDE.md` - talk track, demo script and likely questions
- `docs/TRAINING_LOG.md` - timestamped log of how the project was built and trained

## Limitations

- The encryption is a research prototype: the per-pixel schemes have weak diffusion and the block scheme
  gives visual protection only. Neither replaces a standard cipher such as AES.
- Models only know this dataset's image type; photos of anything else get a meaningless answer.
- One training run per row and small rare classes: no claim of statistical significance.
- Images are 28x28; higher-resolution MedMNIST versions were not used.
- A model only works with the key it was trained with and must be retrained for another key.
