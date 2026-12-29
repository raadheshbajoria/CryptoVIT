#!/usr/bin/env python
"""Train and evaluate CryptoViT on pre-generated encrypted CIFAR-10.

The model receives ciphertext and the key embedding derived from the *same*
key that produced that ciphertext. Validation chooses the checkpoint; the
official test set is evaluated exactly once afterwards. No plaintext image is
ever passed to CryptoViT.

Examples
--------
Smoke test (fast pipeline verification, not a result)::

    python scripts/train_cryptovit.py --smoke \
        --data-dir data/encrypted/smoke_v1 \
        --key "CryptoViT-2026-fixedkey-experiment-A" \
        --output-dir experiments/cryptovit_smoke_20261114

Fixed-key experiment::

    python scripts/train_cryptovit.py \
        --data-dir data/encrypted/cryptovit_cifar10_v1 \
        --key "CryptoViT-2026-fixedkey-experiment-A" \
        --output-dir experiments/cryptovit_cifar10_fixedkey_20261114 \
        --epochs 60 --patience 15
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from cryptovit.crypto.streams import key_fingerprint
from cryptovit.datasets.precomputed_encrypted import (
    PrecomputedEncryptedCIFAR,
    load_manifest,
)
from cryptovit.evaluation.batch_compat import evaluate_model_batched
from cryptovit.evaluation.metrics import print_metrics_table
from cryptovit.models import build_model
from cryptovit.models.key_conditioning import (
    collate_key_conditioned_batch,
    derive_key_conditioning,
)
from cryptovit.training import Trainer
from cryptovit.utils.config import get_device, load_config
from cryptovit.utils.logging_setup import setup_logging
from cryptovit.utils.seed import set_seed
from scripts.train_review_baseline import plot_confusion_matrix, plot_training_history

logger = logging.getLogger("cryptovit.train_cryptovit")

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


# ---------------------------------------------------------------------------
# Key handling
# ---------------------------------------------------------------------------


def validate_keys(manifest: Dict, keys: List[str]) -> None:
    """Check supplied keys against the dataset's recorded fingerprints."""
    expected = manifest["key_policy"]["key_ids"]
    if len(keys) != len(expected):
        raise ValueError(
            f"Dataset expects {len(expected)} key(s), got {len(keys)}. Supply keys in key_id order."
        )
    for entry, key in zip(sorted(expected, key=lambda e: e["key_id"]), keys):
        actual = key_fingerprint(key)
        if actual != entry["fingerprint"]:
            raise ValueError(
                f"Key for key_id {entry['key_id']} does not match the dataset "
                f"(fingerprint {actual} != recorded {entry['fingerprint']})."
            )


# ---------------------------------------------------------------------------
# Model / loaders
# ---------------------------------------------------------------------------


def build_cryptovit_model(cfg, feature_dim: Optional[int] = None):
    """Build CryptoViT at the reviewed input geometry."""
    cfg.model.name = "cryptovit_research"
    cfg.model.key_contract = "required"
    cfg.model.image_size = 96
    cfg.model.patch_size = 16
    cfg.model.embed_dim = 96
    cfg.model.depth = 4
    cfg.model.num_heads = 3
    cfg.model.num_classes = 10
    cfg.model.hidden_dim = 64
    cfg.model.key_embed_dim = 256
    model = build_model(cfg)
    return model


def build_loaders(
    data_dir: Path,
    keys: List[str],
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    pin_memory: bool,
    limit: Optional[int] = None,
):
    ring = {i: key for i, key in enumerate(keys)}
    train_ds = PrecomputedEncryptedCIFAR(data_dir, "train", keys_by_id=ring, with_key=True)
    val_ds = PrecomputedEncryptedCIFAR(data_dir, "val", keys_by_id=ring, with_key=True)
    test_ds = PrecomputedEncryptedCIFAR(data_dir, "test", keys_by_id=ring, with_key=True)
    if limit is not None:
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, range(min(limit, len(train_ds))))
        val_ds = Subset(val_ds, range(min(limit, len(val_ds))))
        test_ds = Subset(test_ds, range(min(limit, len(test_ds))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        generator=torch.Generator().manual_seed(42),
        collate_fn=collate_key_conditioned_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_key_conditioned_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_key_conditioned_batch,
    )
    return (train_ds, val_ds, test_ds), (train_loader, val_loader, test_loader)


def measure_latency(
    model,
    key_embedding: torch.Tensor,
    device: torch.device,
    input_size: int = 96,
    warmups: int = 20,
    trials: int = 100,
) -> float:
    """Batch-one forward latency (preprocessing excluded), milliseconds."""
    sample = torch.zeros(1, 3, input_size, input_size, device=device)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmups):
            model(sample, key_embedding=key_embedding)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(trials):
            model(sample, key_embedding=key_embedding)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / trials


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--key",
        action="append",
        default=[],
        help="Encryption key(s), in key_id order. Repeat for multi-key.",
    )
    parser.add_argument(
        "--held-out-key",
        action="append",
        default=[],
        help="Held-out key(s) matching test_unseen_key<k> splits.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--smoke", action="store_true", help="2 epochs, capped steps, no claim of a result."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N samples per split (smoke/verification).",
    )
    parser.add_argument(
        "--no-test", action="store_true", help="Skip the final test-set pass (smoke/debug only)."
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    exp_dir = Path(args.output_dir)
    if not exp_dir.is_absolute():
        exp_dir = PROJECT_ROOT / exp_dir
    # A pre-registered protocol document may already exist; nothing else may.
    existing = (
        [p for p in exp_dir.iterdir() if p.name != "EXPERIMENT_PROTOCOL.md"]
        if exp_dir.exists()
        else []
    )
    if existing:
        raise FileExistsError(f"Experiment directory is not empty: {exp_dir}")
    exp_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(level="INFO", log_file=exp_dir / "training.log")

    manifest = load_manifest(data_dir)
    if not args.key:
        parser.error("at least one --key is required")
    validate_keys(manifest, args.key)
    if args.held_out_key:
        held_out_sets = manifest["key_policy"].get("held_out_test_sets", [])
        if len(held_out_sets) != len(args.held_out_key):
            raise ValueError(
                f"Manifest has {len(held_out_sets)} held-out test sets but "
                f"{len(args.held_out_key)} keys were supplied"
            )
        for entry, key in zip(held_out_sets, args.held_out_key):
            if key_fingerprint(key) != entry["fingerprint"]:
                raise ValueError(f"Held-out key for {entry['split']} does not match manifest")

    epochs = 2 if args.smoke else args.epochs
    patience = 1 if args.smoke else args.patience
    batch_size = min(args.batch_size, 32) if args.smoke else args.batch_size
    num_workers = 0 if args.smoke else args.num_workers

    key_policy = manifest["key_policy"]
    key_mode = key_policy["mode"]
    logger.info("=" * 70)
    logger.info("CryptoViT encrypted-image training")
    logger.info("Data          : %s (mode=%s, %s)", data_dir, key_mode, manifest["split_source"])
    logger.info("Keys          : %d supplied; fingerprints match manifest", len(args.key))
    logger.info("Experiment    : %s", exp_dir)
    logger.info("Epochs        : %d (patience %d)", epochs, patience)
    logger.info("=" * 70)

    cfg = load_config()
    cfg.project.seed = args.seed
    cfg.dataset.image_size = 96
    cfg.dataset.num_workers = args.num_workers
    cfg.training.epochs = epochs
    cfg.training.batch_size = batch_size
    cfg.training.learning_rate = args.lr
    cfg.training.warmup_epochs = 0 if args.smoke else 1
    cfg.training.save_every_n_epochs = epochs + 1
    cfg.training.keep_best_k = 1
    cfg.training.early_stopping_patience = patience
    cfg.training.mixed_precision = True

    set_seed(cfg.project.seed)
    device = get_device(cfg)
    pin_memory = torch.cuda.is_available()
    logger.info(
        "Device        : %s (%s)",
        device,
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    )

    limit = args.limit if args.limit is not None else (200 if args.smoke else None)
    datasets, (train_loader, val_loader, test_loader) = build_loaders(
        data_dir,
        args.key,
        batch_size,
        args.eval_batch_size,
        num_workers,
        pin_memory,
        limit=limit,
    )
    train_ds, val_ds, test_ds = datasets
    logger.info(
        "Splits        : train=%d val=%d test=%d | classes=%d | limit=%s",
        len(train_ds),
        len(val_ds),
        len(test_ds),
        len(CIFAR10_CLASSES),
        limit,
    )

    # Record configuration before training starts.
    (exp_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    model = build_cryptovit_model(cfg)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model         : CryptoViT params=%d (%.2fM)", param_count, param_count / 1e6)

    trainer = Trainer(model, cfg, device, exp_dir)

    start = time.perf_counter()
    history = trainer.fit(train_loader, val_loader)
    train_seconds = time.perf_counter() - start

    (exp_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_history(history, exp_dir / "loss_acc_curves.png")

    best_path = trainer.ckpt_manager.best_checkpoint()
    if best_path is None:
        raise RuntimeError("Training produced no validation-selected checkpoint")
    best_epoch = int(max(range(len(history["val_acc"])), key=history["val_acc"].__getitem__) + 1)
    trainer.load_best_checkpoint()

    # Strict reload into a fresh model, mirroring API startup.
    reloaded = build_cryptovit_model(cfg).to(device)
    state = torch.load(best_path, map_location=device, weights_only=True)
    reloaded.load_state_dict(state["model_state_dict"], strict=True)
    reloaded.eval()

    key_embedding = derive_key_conditioning(
        args.key[0],
        scheme=cfg.encryption.get("scheme", "v1"),
        embed_dim=256,
    ).to(device)

    use_amp = cfg.training.mixed_precision and device.type == "cuda"
    metrics = {}
    if not args.no_test:
        logger.info("Evaluating selected checkpoint on the encrypted official test set")
        test_metrics = evaluate_model_batched(
            reloaded,
            test_loader,
            device,
            use_amp=use_amp,
            class_names=CIFAR10_CLASSES,
            num_classes=10,
        )
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            CIFAR10_CLASSES,
            exp_dir / "confusion_matrix.png",
        )
        metrics["test"] = test_metrics

        # Held-out-key evaluation: same test images, keys never seen in training.
        for order, held_key in enumerate(args.held_out_key):
            split = f"test_unseen_key{order}"
            if not (data_dir / split).is_dir():
                logger.warning("Held-out split %s missing; skipping", split)
                continue
            ring = {0: held_key}
            ds = PrecomputedEncryptedCIFAR(data_dir, split, keys_by_id=ring, with_key=True)
            loader = DataLoader(
                ds,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_key_conditioned_batch,
            )
            logger.info("Evaluating unseen key %d on %s", order, split)
            unseen = evaluate_model_batched(
                reloaded,
                loader,
                device,
                use_amp=use_amp,
                class_names=CIFAR10_CLASSES,
                num_classes=10,
            )
            print_metrics_table(unseen)
            metrics[f"unseen_key_{order}"] = unseen

        metrics["test"]["single_image_model_latency_ms"] = measure_latency(
            reloaded, key_embedding, device
        )
        metrics["test"]["latency_protocol"] = (
            "batch size 1, 20 warmups then 100 synchronized forward passes, "
            "preprocessing excluded, key embedding included"
        )
        metrics["test"].update(
            {
                "train_time_seconds": train_seconds,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "model_name": "cryptovit",
                "dataset_name": "cifar10-encrypted",
                "best_checkpoint": best_path.relative_to(PROJECT_ROOT).as_posix(),
                "best_epoch": best_epoch,
                "selection": (
                    "highest encrypted-validation accuracy; earliest epoch retained on "
                    "ties; official test evaluated once after selection"
                ),
                "key_policy": {
                    "mode": key_mode,
                    "evaluated_key_ids": list(range(len(args.key))),
                    "fingerprints": [key_fingerprint(k) for k in args.key],
                    "held_out": bool(args.held_out_key),
                },
            }
        )
        print_metrics_table(metrics["test"])
        (exp_dir / "test_metrics.json").write_text(
            json.dumps(metrics["test"], indent=2), encoding="utf-8"
        )

    metadata = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "smoke": bool(args.smoke),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": args.seed,
        "epochs_completed": len(history["val_acc"]),
        "best_epoch": best_epoch,
        "train_time_seconds": train_seconds,
        "total_parameters": param_count,
        "best_checkpoint": best_path.relative_to(PROJECT_ROOT).as_posix(),
        "best_checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
        "best_checkpoint_bytes": best_path.stat().st_size,
        "test_evaluations": 0 if args.no_test else 1,
        "split_indices_sha256": manifest.get("split_indices_sha256"),
        "split_source": manifest.get("split_source"),
        "samples_per_split": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        },
        "limit_per_split": limit,
        "data_manifest_sha256": hashlib.sha256(
            (data_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        "encryption": manifest["encryption"],
        "key_policy": manifest["key_policy"],
        "model": {
            "name": "cryptovit_research",
            "key_contract": "required",
            "image_size": 96,
            "patch_size": 16,
            "embed_dim": 96,
            "depth": 4,
            "num_heads": 3,
            "num_classes": 10,
            "hidden_dim": 64,
            "key_embed_dim": 256,
            "patch_embedding": "CryptoPatchEmbedding",
            "positional_encoding": "KeyAwarePositionalEncoding",
        },
        "config": OmegaConf.to_container(cfg, resolve=True),
        "test_metrics": metrics.get("test"),
    }
    (exp_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    logger.info("=" * 70)
    logger.info(
        "Finished | epochs=%d best_epoch=%d best_val=%.4f%s",
        len(history["val_acc"]),
        best_epoch,
        max(history["val_acc"]),
        f" test_acc={metrics.get('test', {}).get('accuracy'):.4f}" if metrics.get("test") else "",
    )
    logger.info("Artifacts: %s", exp_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
