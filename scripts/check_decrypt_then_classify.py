#!/usr/bin/env python
"""Sanity check: decrypt test ciphertext, then classify with the Standard ViT.

The transform must be reversible and must not destroy class information. For a
sample of the official test split this script:

1. loads stored ciphertext and the corresponding plaintext source index,
2. decrypts the ciphertext with the fixed key,
3. classifies both the 96x96 plaintext and the decrypted array with the active
   Standard ViT checkpoint,
4. reports whether the two prediction vectors are identical and the accuracy of
   the decrypt-then-classify path.

This is a pipeline-consistency check, not a CryptoViT result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptovit.crypto.streams import EncryptionStreams
from cryptovit.datasets.precomputed_encrypted import PrecomputedEncryptedCIFAR
from cryptovit.models import build_model
from cryptovit.utils.config import get_device, load_config
from cryptovit.utils.logging_setup import setup_logging

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 HWC -> normalised float CHW, exactly as the training pipeline."""
    tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).div_(255.0)
    return (tensor - MEAN) / STD


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    setup_logging(level="INFO")
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    cfg = load_config()
    device = get_device(cfg)

    checkpoint = Path(cfg.baseline.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    # Rebuild the exact architecture from the checkpoint's own metadata.
    meta_path = checkpoint.parents[1] / "run_metadata.json"
    with meta_path.open("r", encoding="utf-8") as handle:
        model_meta = json.load(handle)["config"]["model"]
    for key in (
        "name",
        "image_size",
        "patch_size",
        "embed_dim",
        "depth",
        "num_heads",
        "num_classes",
    ):
        if key in model_meta:
            setattr(cfg.model, key, model_meta[key])
    cfg.dataset.image_size = int(cfg.model.image_size)
    model = build_model(cfg).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    dataset = PrecomputedEncryptedCIFAR(data_dir, "test", with_key=False)
    n = min(args.samples, len(dataset))
    indices = list(range(n))

    streams = EncryptionStreams(args.key, (96, 96, 3))

    from torchvision import datasets

    raw_test = datasets.CIFAR10(
        root=str(PROJECT_ROOT / "data" / "raw"),
        train=False,
        transform=None,
        download=False,
    )

    sources = dataset.source_indices
    plain_batches, dec_batches, labels = [], [], []
    for start in range(0, n, args.batch_size):
        chunk = indices[start : start + args.batch_size]
        plain_list, dec_list, label_list = [], [], []
        for position in chunk:
            label = int(dataset.labels[position])
            source_index = int(sources[position])
            image, _ = raw_test[source_index]
            plain_np = np.asarray(
                image.convert("RGB").resize((96, 96), Image.BILINEAR), dtype=np.uint8
            )
            decrypted = streams.decrypt(dataset.raw_ciphertext(position))
            plain_list.append(to_tensor(plain_np))
            dec_list.append(to_tensor(decrypted))
            label_list.append(label)
        plain_batches.append(torch.stack(plain_list).to(device))
        dec_batches.append(torch.stack(dec_list).to(device))
        labels.extend(label_list)

    predictions_plain, predictions_dec = [], []
    with torch.no_grad():
        for plain, dec in zip(plain_batches, dec_batches):
            predictions_plain.extend(model(plain).argmax(1).cpu().tolist())
            predictions_dec.extend(model(dec).argmax(1).cpu().tolist())

    labels_arr = np.asarray(labels)
    plain_arr = np.asarray(predictions_plain)
    dec_arr = np.asarray(predictions_dec)

    result = {
        "samples": n,
        "identical_predictions": int((plain_arr == dec_arr).sum()),
        "prediction_agreement": float((plain_arr == dec_arr).mean()),
        "decrypt_then_classify_accuracy": float((dec_arr == labels_arr).mean()),
        "plaintext_accuracy": float((plain_arr == labels_arr).mean()),
        "key_policy": "fixed research key (fingerprint not recorded here)",
        "interpretation": (
            "Decrypt-then-classify must reproduce the plaintext classification "
            "path exactly; this validates transform reversibility and preprocessing, "
            "not CryptoViT."
        ),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
