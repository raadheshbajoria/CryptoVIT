#!/usr/bin/env python
"""Pre-generate a reproducible encrypted CIFAR-10 dataset.

Why this script exists
----------------------
The encryption transform is deterministic per (key, image shape): every image
of the same size under one key uses the same permutation, keystream and DNA
rules. Building a fresh ``KeyGenerator`` per sample re-integrates the chaotic
ODE for every image, which dominates runtime. ``EncryptionStreams`` caches the
three arrays once per key. Output is byte-identical to ``encrypt()`` (verified
here and in the unit tests).

What is produced
----------------
``<root>/manifest.json`` plus one directory per split::

    train/images.npy        uint8 (N, 96, 96, 3) ciphertext
    train/labels.npy        int64 class labels (CIFAR-10 order)
    train/source_indices.npy int64 index into the official CIFAR-10 train/test split
    train/key_ids.npy       int16 key id used per sample

Plaintext is split *first* using the established Standard ViT split indices
(from the improved-baseline run), resized deterministically to the model input
resolution, and only then encrypted. The official 10,000-image test split is
encrypted separately and never used for training.

Key handling
------------
Only SHA-256 fingerprints are written to the manifest. Raw keys are never
written by this script and never logged. Supplying the same key(s) again is
required to load the dataset and must match the recorded fingerprints.

Examples
--------
Fixed experimental key::

    python scripts/generate_encrypted_cifar.py \
        --output-dir data/encrypted/cryptovit_cifar10_v1 \
        --key "CryptoViT-2026-fixedkey-experiment-A"

Multi-key dataset with two held-out test keys::

    python scripts/generate_encrypted_cifar.py \
        --output-dir data/encrypted/cryptovit_cifar10_multikey \
        --key KEY-A --key KEY-B --key KEY-C \
        --extra-test-key HELD-OUT-1 --extra-test-key HELD-OUT-2
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptovit.crypto.streams import EncryptionStreams, key_fingerprint
from cryptovit.encryption import encrypt
from cryptovit.datasets.precomputed_encrypted import sha256_indices
from cryptovit.utils.logging_setup import setup_logging
from cryptovit.utils.seed import set_seed

logger = logging.getLogger("cryptovit.generate_encrypted")

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def build_stratified_split(
    targets: Sequence[int],
    train_size: int,
    val_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce ``train_review_baseline.create_subset_dataloaders`` exactly."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(targets)
    n_total = len(labels)
    if train_size + val_size > n_total:
        raise ValueError("Requested split exceeds dataset size")
    train_indices: List[int] = []
    val_indices: List[int] = []
    for label in np.unique(labels):
        class_indices = np.flatnonzero(labels == label)
        rng.shuffle(class_indices)
        n_class_train = round(train_size * len(class_indices) / n_total)
        n_class_val = round(val_size * len(class_indices) / n_total)
        train_indices.extend(
            class_indices[:n_class_train].tolist()
        )
        val_indices.extend(
            class_indices[n_class_train:n_class_train + n_class_val].tolist()
        )
    train_indices_arr = np.asarray(train_indices, dtype=np.int64)
    val_indices_arr = np.asarray(val_indices, dtype=np.int64)
    rng.shuffle(train_indices_arr)
    rng.shuffle(val_indices_arr)
    return train_indices_arr, val_indices_arr


def resolve_split_indices(
    path: Path,
    cifar_targets: np.ndarray,
    train_samples: int,
    val_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Prefer the established saved split; fall back to regenerating it."""
    if path.is_file():
        saved = np.load(path)
        train_idx = np.asarray(saved["train"], dtype=np.int64)
        val_idx = np.asarray(saved["validation"], dtype=np.int64)
        if len(train_idx) != train_samples or len(val_idx) != val_samples:
            raise ValueError(
                f"Saved split sizes {len(train_idx)}/{len(val_idx)} do not match "
                f"requested {train_samples}/{val_samples}"
            )
        if set(train_idx.tolist()) & set(val_idx.tolist()):
            raise ValueError("Saved split indices overlap")
        return train_idx, val_idx, f"saved:{path.relative_to(PROJECT_ROOT).as_posix()}"
    train_idx, val_idx = build_stratified_split(
        cifar_targets, train_samples, val_samples, seed
    )
    return train_idx, val_idx, "regenerated"


# ---------------------------------------------------------------------------
# Encryption
# ---------------------------------------------------------------------------

def resized_plaintext(image: Image.Image, image_size: int) -> np.ndarray:
    """Deterministic RGB resize to the model input resolution (uint8 HWC)."""
    return np.asarray(
        image.convert("RGB").resize((image_size, image_size), Image.BILINEAR),
        dtype=np.uint8,
    )


def plaintext_index(dataset: Sequence, index: int) -> Image.Image:
    """Fetch a PIL image from a torchvision dataset (which returns ``(img, target)``)."""
    item = dataset[index]
    return item[0] if isinstance(item, tuple) else item


def encrypt_split(
    plaintext: Sequence[Image.Image],
    indices: np.ndarray,
    keys: Sequence[str],
    image_size: int,
    transient_steps: int,
    images_path: Path,
    labels_path: Path,
    source_path: Path,
    key_ids_path: Path,
    targets: np.ndarray,
    progress_every: int = 2000,
) -> Dict[str, str]:
    """Encrypt the selected indices into a preallocated memmap.

    Key assignment is ``i % len(keys)`` so the key never correlates with class.
    """
    n = len(indices)
    shape = (image_size, image_size, 3)
    streams = [EncryptionStreams(k, shape, transient_steps) for k in keys]

    images = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint8, shape=(n, *shape)
    )
    labels = np.empty(n, dtype=np.int64)
    key_ids = np.empty(n, dtype=np.int16)

    for position, source_index in enumerate(indices):
        source_index = int(source_index)
        plain = resized_plaintext(plaintext_index(plaintext, source_index), image_size)
        key_id = position % len(keys)
        images[position] = streams[key_id].encrypt(plain)
        labels[position] = int(targets[source_index])
        key_ids[position] = key_id
        if progress_every and (position + 1) % progress_every == 0:
            logger.info("  encrypted %d/%d", position + 1, n)

    images.flush()
    del images
    np.save(labels_path, labels)
    np.save(source_path, indices)
    np.save(key_ids_path, key_ids)
    return {
        "images_sha256": hashlib.sha256(images_path.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "source_indices_sha256": sha256_indices(indices),
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_split(
    directory: Path,
    plaintext: Sequence[Image.Image],
    image_size: int,
    keys: Sequence[str],
    n_checks: int = 5,
) -> Dict:
    """Decrypt stored ciphertext and compare with the resized plaintext."""
    from cryptovit.encryption import decrypt

    images = np.load(directory / "images.npy", mmap_mode="r")
    labels = np.load(directory / "labels.npy")
    sources = np.load(directory / "source_indices.npy")
    key_ids = np.load(directory / "key_ids.npy")
    n = len(labels)
    checks = sorted({0, n // 2, n - 1, n // 3, (2 * n) // 3})[:n_checks]
    results = []
    for position in checks:
        plain = resized_plaintext(
            plaintext_index(plaintext, int(sources[position])), image_size
        )
        cipher = np.asarray(images[position])
        restored = decrypt(cipher, keys[int(key_ids[position])])
        results.append(
            {
                "position": int(position),
                "source_index": int(sources[position]),
                "label": int(labels[position]),
                "roundtrip_exact": bool(np.array_equal(plain, restored)),
            }
        )
    # Independent check that the cached-stream path equals the public API.
    position = checks[0]
    plain = resized_plaintext(
        plaintext_index(plaintext, int(sources[position])), image_size
    )
    api_cipher, _ = encrypt(plain, keys[int(key_ids[position])])
    api_exact = bool(np.array_equal(api_cipher, np.asarray(images[position])))
    return {"sample_roundtrips": results, "matches_public_encrypt": api_exact}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--key", action="append", default=[],
                        help="Encryption key. Repeat for a multi-key dataset.")
    parser.add_argument("--extra-test-key", action="append", default=[],
                        help="Held-out key: writes test_unseen_key<k>/ directories.")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--transient-steps", type=int, default=1000)
    parser.add_argument("--train-samples", type=int, default=45_000)
    parser.add_argument("--val-samples", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-indices",
                        default="experiments/standard_vit_cifar10_improvement_20261024/split_indices.npz")
    parser.add_argument("--limit", type=int, default=None,
                        help="Encrypt only the first N samples per split (smoke tests).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    if not args.key:
        parser.error("at least one --key is required")
    _KEYS: List[str] = list(args.key)
    if len(set(_KEYS)) != len(_KEYS):
        parser.error("duplicate --key values are not allowed")
    if set(args.extra_test_key) & set(_KEYS):
        parser.error("held-out test keys must not also be training keys")

    root = Path(args.output_dir)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if root.exists() and any(root.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {root}. Pass --overwrite to replace."
        )
    root.mkdir(parents=True, exist_ok=True)

    setup_logging(level="INFO", log_file=root / "generation.log")
    set_seed(args.seed)

    from torchvision import datasets

    data_root = PROJECT_ROOT / "data" / "raw"
    logger.info("Loading CIFAR-10 from %s", data_root)
    train_dataset = datasets.CIFAR10(
        root=str(data_root), train=True, transform=None, download=False
    )
    test_dataset = datasets.CIFAR10(
        root=str(data_root), train=False, transform=None, download=False
    )
    train_targets = np.asarray(train_dataset.targets, dtype=np.int64)
    test_targets = np.asarray(test_dataset.targets, dtype=np.int64)

    split_path = Path(args.split_indices)
    if not split_path.is_absolute():
        split_path = PROJECT_ROOT / split_path
    train_idx, val_idx, split_source = resolve_split_indices(
        split_path, train_targets, args.train_samples, args.val_samples, args.seed
    )
    if len(set(train_idx.tolist()) & set(val_idx.tolist())):
        raise RuntimeError("Train/validation leakage detected")
    test_idx = np.arange(len(test_targets), dtype=np.int64)

    if args.limit is not None:
        train_idx = train_idx[: args.limit]
        val_idx = val_idx[: args.limit]
        test_idx = test_idx[: args.limit]

    logger.info(
        "Splits | train=%d val=%d test=%d | source=%s | keys=%d",
        len(train_idx), len(val_idx), len(test_idx), split_source, len(_KEYS),
    )

    resolved: Dict[str, Dict[str, str]] = {}
    for split_name, indices, plaintext, targets in (
        ("train", train_idx, train_dataset, train_targets),
        ("val", val_idx, train_dataset, train_targets),
        ("test", test_idx, test_dataset, test_targets),
    ):
        directory = root / split_name
        directory.mkdir(parents=True, exist_ok=True)
        logger.info("Encrypting %s (%d samples) -> %s", split_name, len(indices), directory)
        resolved[split_name] = encrypt_split(
            plaintext=plaintext,
            indices=indices,
            keys=_KEYS,
            image_size=args.image_size,
            transient_steps=args.transient_steps,
            images_path=directory / "images.npy",
            labels_path=directory / "labels.npy",
            source_path=directory / "source_indices.npy",
            key_ids_path=directory / "key_ids.npy",
            targets=targets,
        )

    held_out = []
    for order, extra_key in enumerate(args.extra_test_key):
        split_name = f"test_unseen_key{order}"
        directory = root / split_name
        directory.mkdir(parents=True, exist_ok=True)
        logger.info("Encrypting held-out-key split %s -> %s", split_name, directory)
        resolved[split_name] = encrypt_split(
            plaintext=test_dataset,
            indices=test_idx,
            keys=[extra_key],
            image_size=args.image_size,
            transient_steps=args.transient_steps,
            images_path=directory / "images.npy",
            labels_path=directory / "labels.npy",
            source_path=directory / "source_indices.npy",
            key_ids_path=directory / "key_ids.npy",
            targets=test_targets,
        )
        held_out.append(
            {
                "split": split_name,
                "fingerprint": key_fingerprint(extra_key),
                "seen_in_training": False,
                "key_ids": [0],
            }
        )

    verification = {}
    if not args.no_verify:
        logger.info("Verifying ciphertext (decrypt + compare to resized plaintext)")
        for split_name in ("train", "val"):
            verification[split_name] = verify_split(
                root / split_name, train_dataset, args.image_size, _KEYS
            )
        verification["test"] = verify_split(
            root / "test", test_dataset, args.image_size, _KEYS
        )
        for order, extra_key in enumerate(args.extra_test_key):
            split_name = f"test_unseen_key{order}"
            verification[split_name] = verify_split(
                root / split_name, test_dataset, args.image_size, [extra_key]
            )

    manifest = {
        "dataset": "cifar10",
        "classes": CIFAR10_CLASSES,
        "image_size": args.image_size,
        "ciphertext_geometry": "encrypted after deterministic plaintext resize; "
                               "no post-encryption interpolation",
        "encryption": {
            "system": "hyperchaotic_4d",
            "transient_steps": args.transient_steps,
            "pipeline": ["pixel_permutation", "dna_xor_diffusion", "chained_byte_xor"],
            "stream_cache": "EncryptionStreams (byte-identical to encrypt())",
        },
        "split_source": split_source,
        "seed": args.seed,
        "split_indices_sha256": {
            "train": sha256_indices(train_idx),
            "val": sha256_indices(val_idx),
            "test": sha256_indices(test_idx),
        },
        "splits": {
            name: {
                "count": int(len(np.load(root / name / "labels.npy"))),
                "sha256": hashes,
            }
            for name, hashes in resolved.items()
        },
        "key_policy": {
            "mode": "fixed_key" if len(_KEYS) == 1 else "multi_key",
            "key_embed_dim": 256,
            "key_assignment": "sample_position % n_training_keys",
            "key_ids": [
                {
                    "key_id": key_id,
                    "fingerprint": key_fingerprint(key),
                    "role": "fixed_key" if len(_KEYS) == 1 else "training_key",
                    "used_in_splits": ["train", "val", "test"],
                }
                for key_id, key in enumerate(_KEYS)
            ],
            "held_out_test_sets": held_out,
        },
        "verification": verification,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Manifest written to %s", root / "manifest.json")
    logger.info("Done. Keys are NOT stored; re-supply them to load the dataset.")


if __name__ == "__main__":
    main()
