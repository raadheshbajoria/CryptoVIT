#!/usr/bin/env python
"""Diagnostic comparisons for the fixed-key CryptoViT experiment.

Produces ``diagnostics.json`` next to the trained CryptoViT artifacts:

1. ``standard_vit_on_ciphertext``
   The plaintext-trained Standard ViT (vit_tiny) evaluated directly on the
   encrypted official test split, without any key. This is a diagnostic only:
   the model was never trained on ciphertext.

2. ``cryptovit_correct_key``
   CryptoViT re-loaded strictly and evaluated on ciphertext with the embedding
   of the key that produced it. Must reproduce the recorded test accuracy.

3. ``cryptovit_wrong_key``
   The same ciphertext with an embedding derived from a *different* key. This
   measures how much the model's output depends on the key conditioning; it is
   not a security claim.

Nothing here decrypts the input or passes plaintext to CryptoViT.

Usage::

    python scripts/evaluate_ciphertext_diagnostic.py \
        --data-dir data/encrypted/cryptovit_cifar10_v1 \
        --key "CryptoViT-2026-fixedkey-experiment-A" \
        --experiment-dir experiments/cryptovit_cifar10_fixedkey_20261114
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from cryptovit.datasets.precomputed_encrypted import (  # noqa: E402
    PrecomputedEncryptedCIFAR,
    load_manifest,
)
from cryptovit.models import build_model  # noqa: E402
from cryptovit.models.positional_encoding import KeyAwarePositionalEncoding  # noqa: E402
from cryptovit.utils.config import get_device, load_config  # noqa: E402
from cryptovit.utils.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("cryptovit.diagnostics")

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

# Deliberately not a training key: only used to derive a mismatched embedding.
WRONG_KEY = "CryptoViT-2026-diagnostic-mismatched-key-B"


def build_baseline(cfg, device):
    """Strictly load the audited plaintext Standard ViT baseline."""
    ckpt = PROJECT_ROOT / cfg.baseline.checkpoint
    if not ckpt.is_file():
        raise FileNotFoundError(f"Baseline checkpoint missing: {ckpt}")
    meta = json.loads((ckpt.parents[1] / "run_metadata.json").read_text(encoding="utf-8"))
    model_cfg = meta.get("config", {}).get("model", {})
    if meta.get("test_metrics", {}).get("class_names") != CIFAR10_CLASSES:
        raise ValueError("Baseline class mapping does not match CIFAR-10")

    base_cfg = load_config()
    for key in (
        "name",
        "image_size",
        "patch_size",
        "embed_dim",
        "depth",
        "num_heads",
        "num_classes",
    ):
        base_cfg.model[key] = model_cfg.get(key, base_cfg.model.get(key))
    model = build_model(base_cfg).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


def build_cryptovit(exp_dir: Path, device):
    """Strictly rebuild CryptoViT from the experiment's recorded metadata."""
    meta = json.loads((exp_dir / "run_metadata.json").read_text(encoding="utf-8"))
    arch = meta["model"]
    base_cfg = load_config()
    base_cfg.model.name = "cryptovit"
    for key in (
        "image_size",
        "patch_size",
        "embed_dim",
        "depth",
        "num_heads",
        "num_classes",
        "hidden_dim",
        "key_embed_dim",
    ):
        base_cfg.model[key] = arch[key]
    model = build_model(base_cfg).to(device)

    ckpt = PROJECT_ROOT / meta["best_checkpoint"]
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, meta, ckpt


@torch.no_grad()
def predict(model, loader, device, key_embedding=None) -> List[int]:
    preds: List[int] = []
    for batch in loader:
        images, _labels = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        if key_embedding is not None:
            emb = key_embedding.expand(images.size(0), -1).to(device)
            logits = model(images, key_embedding=emb)
        else:
            logits = model(images)
        preds.extend(logits.argmax(dim=1).cpu().tolist())
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--key", required=True, help="Training key of the fixed-key run")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    exp_dir = Path(args.experiment_dir)
    if not exp_dir.is_absolute():
        exp_dir = PROJECT_ROOT / exp_dir

    setup_logging(level="INFO", log_file=exp_dir / "diagnostics.log")
    device = get_device(load_config())

    manifest = load_manifest(data_dir)
    labels = np.load(data_dir / args.split / "labels.npy")
    loader_plain = DataLoader(
        PrecomputedEncryptedCIFAR(data_dir, args.split, with_key=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    loader_keyed = DataLoader(
        PrecomputedEncryptedCIFAR(data_dir, args.split, keys_by_id={0: args.key}, with_key=True),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    results: Dict[str, Dict] = {
        "split": args.split,
        "num_samples": int(len(labels)),
        "key_policy_mode": manifest["key_policy"]["mode"],
        "note": (
            "Ciphertext-only diagnostics. Standard ViT was trained on plaintext and "
            "is shown for reference, not as an encrypted-image classifier."
        ),
    }

    # 1. Plaintext-trained Standard ViT on ciphertext.
    baseline, baseline_ckpt = build_baseline(load_config(), device)
    base_preds = predict(baseline, loader_plain, device)
    results["standard_vit_on_ciphertext"] = {
        "model": "Standard ViT (vit_tiny, plaintext-trained)",
        "checkpoint": baseline_ckpt.relative_to(PROJECT_ROOT).as_posix(),
        "accuracy": float(accuracy_score(labels, base_preds)),
        "interprets": "Ciphertext is out-of-distribution for this model; a near-chance score is expected.",
    }
    logger.info(
        "Standard ViT on ciphertext: acc=%.4f", results["standard_vit_on_ciphertext"]["accuracy"]
    )

    # 2/3. CryptoViT with the correct and a mismatched key embedding.
    cryptovit, meta, cv_ckpt = build_cryptovit(exp_dir, device)
    key_dim = int(meta["model"]["key_embed_dim"])
    correct_emb = KeyAwarePositionalEncoding.key_to_embedding(args.key, embed_dim=key_dim)
    wrong_emb = KeyAwarePositionalEncoding.key_to_embedding(WRONG_KEY, embed_dim=key_dim)

    correct_preds = predict(cryptovit, loader_keyed, device, correct_emb)
    wrong_preds = predict(cryptovit, loader_plain, device, wrong_emb)

    correct_acc = float(accuracy_score(labels, correct_preds))
    wrong_acc = float(accuracy_score(labels, wrong_preds))
    agreement = float(np.mean(np.array(correct_preds) == np.array(wrong_preds)))

    recorded = float(meta.get("test_metrics", {}).get("accuracy", -1))
    results["cryptovit_correct_key"] = {
        "checkpoint": cv_ckpt.relative_to(PROJECT_ROOT).as_posix(),
        "accuracy": correct_acc,
        "recorded_test_accuracy": recorded,
        "absolute_delta": abs(correct_acc - recorded),
        "reproduces_recorded_run_within_0.005": abs(correct_acc - recorded) <= 0.005,
        "note": (
            "The recorded accuracy was measured with AMP inference; this diagnostic runs "
            "fp32 with a different batch size, so tiny numeric differences are expected. "
            "Anything beyond 0.5 percentage points would indicate a broken reload path."
        ),
    }
    results["cryptovit_wrong_key"] = {
        "accuracy": wrong_acc,
        "accuracy_delta_vs_correct_key": wrong_acc - correct_acc,
        "prediction_agreement_with_correct_key": agreement,
        "interprets": (
            "If accuracy under a mismatched key stays close to the correct-key accuracy and "
            "agreement is high, this checkpoint is largely key-agnostic: the key branch "
            "receives gradients but is not what the decision relies on. Not a security claim."
        ),
    }
    near_chance = results["standard_vit_on_ciphertext"]["accuracy"]
    results["summary"] = {
        "standard_vit_on_ciphertext_accuracy": near_chance,
        "cryptovit_correct_key_accuracy": correct_acc,
        "chance_level": 0.10,
        "cryptovit_learns_from_ciphertext": correct_acc > 2 * 0.10,
        "key_conditioning_effect_accuracy_points": (wrong_acc - correct_acc) * 100,
        "key_conditioning_effect_agreement": agreement,
        "key_conditioning_material": agreement < 0.95,
    }
    logger.info(
        "CryptoViT correct-key acc=%.4f | wrong-key acc=%.4f | agreement=%.4f",
        correct_acc,
        wrong_acc,
        agreement,
    )

    out = exp_dir / "diagnostics.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
