#!/usr/bin/env python
"""Run the predeclared duration-only Standard ViT improvement experiment."""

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

import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptovit.evaluation.metrics import evaluate_model
from cryptovit.models import build_model
from cryptovit.training import Trainer
from cryptovit.utils.config import get_device, load_config
from cryptovit.utils.logging_setup import setup_logging
from cryptovit.utils.seed import set_seed
from scripts.train_review_baseline import (
    create_subset_dataloaders,
    plot_confusion_matrix,
    plot_training_history,
)

BASELINE_CHECKPOINT = (
    "experiments/standard_vit_cifar10_full_20261024/checkpoints/checkpoint_epoch0029_acc0.6274.pt"
)
logger = logging.getLogger("cryptovit.controlled_improvement")


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="New experiment directory (relative to repository root or absolute)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    default_name = (
        "experiments/standard_vit_cifar10_improvement_"
        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    exp_dir = Path(args.output_dir or default_name)
    if not exp_dir.is_absolute():
        exp_dir = PROJECT_ROOT / exp_dir
    if exp_dir.exists() and any(exp_dir.iterdir()):
        raise FileExistsError(f"Experiment directory is not empty: {exp_dir}")
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(level="INFO", log_file=exp_dir / "training.log")

    cfg = load_config()
    cfg.project.seed = args.seed
    cfg.dataset.image_size = 96
    cfg.dataset.num_workers = 2
    cfg.model.name = "vit_tiny"
    cfg.model.image_size = 96
    cfg.model.patch_size = 16
    cfg.model.embed_dim = 96
    cfg.model.depth = 4
    cfg.model.num_heads = 3
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = 64
    cfg.training.learning_rate = 3e-4
    cfg.training.warmup_epochs = 1
    cfg.training.save_every_n_epochs = 61
    cfg.training.keep_best_k = 1
    cfg.training.early_stopping_patience = args.patience

    # Record the exact config and runtime before model fitting starts.
    (exp_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    set_seed(cfg.project.seed)
    device = get_device(cfg)
    train_loader, val_loader, test_loader, train_idx, val_idx = create_subset_dataloaders(
        cfg, train_size=45_000, val_size=5_000, seed=cfg.project.seed
    )
    np.savez_compressed(exp_dir / "split_indices.npz", train=train_idx, validation=val_idx)
    logger.info(
        "Split sizes train=%d validation=%d test=%d",
        len(train_idx),
        len(val_idx),
        len(test_loader.dataset),
    )
    logger.info(
        "Split index SHA256 train=%s validation=%s", sha256_array(train_idx), sha256_array(val_idx)
    )
    logger.info(
        "Device=%s; GPU=%s",
        device,
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    )
    logger.info(
        "Configuration saved before training; max epochs=%d patience=%d",
        cfg.training.epochs,
        cfg.training.early_stopping_patience,
    )

    model = build_model(cfg)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainer = Trainer(model, cfg, device, exp_dir)
    start = time.perf_counter()
    history = trainer.fit(train_loader, val_loader)
    train_seconds = time.perf_counter() - start
    with (exp_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    plot_training_history(history, exp_dir / "loss_acc_curves.png")

    # Trainer saves only strict validation-accuracy improvements; an equal score
    # retains the earlier checkpoint, which is the declared tie policy.
    best_path = trainer.ckpt_manager.best_checkpoint()
    if best_path is None:
        raise RuntimeError("Training produced no validation-selected checkpoint")
    best_epoch = int(max(range(len(history["val_acc"])), key=history["val_acc"].__getitem__) + 1)
    trainer.load_best_checkpoint()

    # One and only one pass over the official test set after candidate selection.
    use_amp = cfg.training.mixed_precision and device.type == "cuda"
    metrics = evaluate_model(
        model,
        test_loader,
        device,
        use_amp=use_amp,
        class_names=[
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
        ],
        num_classes=10,
    )
    metrics.update(
        {
            "train_time_seconds": train_seconds,
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "model_name": cfg.model.name,
            "dataset_name": cfg.dataset.name,
            "best_checkpoint": best_path.relative_to(PROJECT_ROOT).as_posix(),
            "best_epoch": best_epoch,
            "selection": "highest validation accuracy; earliest epoch retained on ties; official test evaluated once after selection",
        }
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"], metrics["class_names"], exp_dir / "confusion_matrix.png"
    )

    sample = next(iter(val_loader))[0][:1].to(device)
    model.eval()
    with torch.inference_mode():
        for _ in range(20):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(100):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    metrics["single_image_model_latency_ms"] = (time.perf_counter() - t0) * 10
    metrics["latency_protocol"] = (
        "batch size 1, 20 warmups then 100 synchronized forward passes, preprocessing excluded"
    )
    (exp_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    import numpy
    import PIL
    import sklearn
    import torchvision

    metadata = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": numpy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "pillow_version": PIL.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory
        if device.type == "cuda"
        else None,
        "seed": args.seed,
        "baseline_checkpoint": BASELINE_CHECKPOINT,
        "baseline_checkpoint_sha256": hashlib.sha256(
            (PROJECT_ROOT / BASELINE_CHECKPOINT).read_bytes()
        ).hexdigest(),
        "train_index_sha256": sha256_array(train_idx),
        "validation_index_sha256": sha256_array(val_idx),
        "official_test_sha256": hashlib.sha256(
            (PROJECT_ROOT / "data/raw/cifar-10-batches-py/test_batch").read_bytes()
        ).hexdigest(),
        "split_sizes": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "official_test": len(test_loader.dataset),
        },
        "train_time_seconds": train_seconds,
        "epochs_completed": len(history["val_acc"]),
        "best_epoch": best_epoch,
        "total_parameters": param_count,
        "best_checkpoint": metrics["best_checkpoint"],
        "best_checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
        "test_evaluations": 1,
        "test_metrics": metrics,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    (exp_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    logger.info(
        "Finished. Epochs=%d best_epoch=%d val_accuracy=%.4f test_accuracy=%.4f",
        len(history["val_acc"]),
        best_epoch,
        max(history["val_acc"]),
        metrics["accuracy"],
    )


if __name__ == "__main__":
    main()
