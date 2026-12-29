"""Pre-generated encrypted CIFAR datasets for key-conditioned training.

Layout written by ``scripts/generate_encrypted_cifar.py``::

    <root>/
        manifest.json
        train/{images.npy, labels.npy, source_indices.npy, key_ids.npy}
        val/{...}
        test/{...}
        test_unseen_key<k>/{...}      # optional held-out-key test sets

``images.npy`` is a uint8 ``(N, H, W, 3)`` array of *ciphertext*. Images are
encrypted at the model input resolution, so no interpolation is applied to
ciphertext at load time.

A dataset item is ``(image_tensor, label)``, or
``(image_tensor, label, KeyConditioning)`` when a key ring is supplied. The
bound key conditioning is derived from the exact key recorded for that sample
and is verified against the fingerprint recorded in the manifest. Use
``cryptovit.models.key_conditioning.collate_key_conditioned_batch`` as the
DataLoader collate function for three-element batches.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from cryptovit.models.key_conditioning import (
    KeyConditioning,
    derive_key_conditioning,
    derive_key_embedding,
    normalize_scheme,
)

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def load_manifest(root: Path | str) -> Dict:
    """Load and minimally validate a dataset manifest."""
    root = Path(root)
    path = root / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Encrypted dataset manifest not found at {path}. "
            "Run scripts/generate_encrypted_cifar.py first."
        )
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    for key in ("dataset", "image_size", "key_policy", "splits"):
        if key not in manifest:
            raise ValueError(f"Encrypted dataset manifest is missing '{key}'")
    return manifest


def split_dir(root: Path | str, split: str) -> Path:
    """Return the directory for a split, guarding against path traversal."""
    if not split or "/" in split or "\\" in split or split in (".", ".."):
        raise ValueError(f"Invalid split name: {split!r}")
    return Path(root) / split


def sha256_indices(values: np.ndarray) -> str:
    """Stable hash used to prove split identity across runs."""
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


V1_PIPELINE = ("pixel_permutation", "dna_xor_diffusion", "chained_byte_xor")


def manifest_scheme(manifest: Dict) -> str:
    """Name the manifest's cipher scheme, or raise when it is unknown."""
    encryption = manifest.get("encryption") or {}
    recorded = encryption.get("scheme")
    if recorded:
        return normalize_scheme(str(recorded))
    pipeline = tuple(encryption.get("pipeline") or ())
    if encryption.get("system") == "hyperchaotic_4d" and pipeline == V1_PIPELINE:
        return "v1"
    raise ValueError(
        "Encrypted dataset manifest does not name encryption.scheme and its "
        "pipeline is not the established v1 pipeline; pass scheme explicitly."
    )


def _manifest_fingerprints(manifest: Dict) -> Dict[int, str]:
    entries = (manifest.get("key_policy") or {}).get("key_ids") or []
    out: Dict[int, str] = {}
    for entry in entries:
        if not isinstance(entry, dict) or "key_id" not in entry:
            continue
        fingerprint = entry.get("fingerprint")
        if not fingerprint:
            raise ValueError(
                f"Manifest key_id {entry.get('key_id')} has no recorded fingerprint"
            )
        out[int(entry["key_id"])] = str(fingerprint)
    return out


def key_embedding_ring(
    keys_by_id: Dict[int, str | bytes],
    key_embed_dim: int = 256,
    scheme: str = "v1",
) -> Dict[int, torch.Tensor]:
    """Legacy tensor ring from the canonical derivation (no identity binding)."""
    if not keys_by_id:
        raise ValueError("keys_by_id must contain at least one key")
    ring: Dict[int, torch.Tensor] = {}
    for key_id, key in keys_by_id.items():
        emb = derive_key_embedding(key, scheme=scheme, embed_dim=key_embed_dim)
        ring[int(key_id)] = emb.squeeze(0)
    return ring


def key_conditioning_ring(
    keys_by_id: Dict[int, str | bytes],
    *,
    scheme: str,
    key_embed_dim: int = 256,
    fingerprints_by_id: Optional[Dict[int, str]] = None,
) -> Dict[int, KeyConditioning]:
    """Derive bound conditioning per key id and check manifest identity."""
    if not keys_by_id:
        raise ValueError("keys_by_id must contain at least one key")
    ring: Dict[int, KeyConditioning] = {}
    for key_id, key in keys_by_id.items():
        expected = None
        if fingerprints_by_id is not None:
            if int(key_id) not in fingerprints_by_id:
                raise ValueError(f"No manifest fingerprint for key_id {int(key_id)}")
            expected = fingerprints_by_id[int(key_id)]
        ring[int(key_id)] = derive_key_conditioning(
            key,
            scheme=scheme,
            embed_dim=key_embed_dim,
            expected_fingerprint=expected,
        )
    return ring


class PrecomputedEncryptedCIFAR(Dataset):
    """Memory-mapped, pre-generated encrypted CIFAR split.

    Parameters
    ----------
    root:
        Dataset directory containing ``manifest.json``.
    split:
        Split directory name (``train``, ``val``, ``test``, or an extra
        ``test_unseen_key<k>`` directory).
    keys_by_id:
        Mapping ``key_id -> key``. Required when ``with_key`` is True.
    with_key:
        If True, items include the key embedding for that sample. Set False
        only for diagnostics such as a Standard ViT evaluated on ciphertext.
    normalize:
        Apply CIFAR-10 channel normalisation after scaling pixels to [0, 1].
    mmap:
        Memory-map ``images.npy`` instead of loading it fully.
    """

    def __init__(
        self,
        root: Path | str,
        split: str,
        keys_by_id: Optional[Dict[int, str | bytes]] = None,
        with_key: bool = True,
        normalize: bool = True,
        mmap: bool = True,
        mean: Sequence[float] = CIFAR10_MEAN,
        std: Sequence[float] = CIFAR10_STD,
        scheme: Optional[str] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.with_key = with_key
        self.manifest = load_manifest(self.root)
        self.scheme = (
            normalize_scheme(scheme)
            if scheme is not None
            else manifest_scheme(self.manifest)
        )

        directory = split_dir(self.root, split)
        if not directory.is_dir():
            raise FileNotFoundError(f"Split directory not found: {directory}")

        self._key_embed_dim = int(
            self.manifest.get("key_policy", {}).get("key_embed_dim", 256)
        )

        self._images = np.load(
            directory / "images.npy",
            mmap_mode="r" if mmap else None,
        )
        self._labels = np.load(directory / "labels.npy")
        self._source_indices = (
            np.load(directory / "source_indices.npy")
            if (directory / "source_indices.npy").is_file()
            else None
        )
        self._key_ids = (
            np.load(directory / "key_ids.npy")
            if (directory / "key_ids.npy").is_file()
            else np.zeros(len(self._labels), dtype=np.int16)
        )

        if not (
            len(self._images) == len(self._labels) == len(self._key_ids)
        ):
            raise ValueError(
                f"Split '{split}' has inconsistent lengths: images="
                f"{len(self._images)}, labels={len(self._labels)}, "
                f"key_ids={len(self._key_ids)}"
            )
        if self._source_indices is not None and len(self._source_indices) != len(
            self._labels
        ):
            raise ValueError(f"Split '{split}' source_indices length mismatch")
        self._ring: Dict[int, KeyConditioning] = {}
        if with_key:
            if not keys_by_id:
                raise ValueError(
                    f"Split '{split}' requires keys_by_id because with_key=True"
                )
            used_key_ids = {int(k) for k in np.unique(self._key_ids)}
            missing = used_key_ids - {int(k) for k in keys_by_id}
            if missing:
                raise ValueError(f"Missing keys for key_ids {sorted(missing)}")
            if split.startswith("test_unseen_key"):
                held_out = (self.manifest.get("key_policy") or {}).get(
                    "held_out_test_sets"
                ) or []
                match = [
                    entry
                    for entry in held_out
                    if isinstance(entry, dict) and entry.get("split") == split
                ]
                if len(match) != 1 or not match[0].get("fingerprint"):
                    raise ValueError(
                        f"Split '{split}' is not recorded with one fingerprint in "
                        "the manifest held_out_test_sets"
                    )
                fingerprints = {
                    int(key_id): str(match[0]["fingerprint"])
                    for key_id in used_key_ids
                }
            else:
                fingerprints = _manifest_fingerprints(self.manifest)
            missing_fp = used_key_ids - set(fingerprints)
            if missing_fp:
                raise ValueError(
                    f"Manifest has no fingerprint for key_ids {sorted(missing_fp)}"
                )
            self._ring = key_conditioning_ring(
                keys_by_id,
                scheme=self.scheme,
                key_embed_dim=self._key_embed_dim,
                fingerprints_by_id=fingerprints,
            )

        self.normalize = normalize
        self._mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

        logger.info(
            "PrecomputedEncryptedCIFAR | root=%s split=%s samples=%d keys=%s",
            self.root,
            split,
            len(self._labels),
            sorted(int(k) for k in np.unique(self._key_ids)),
        )

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._labels)

    def _image_tensor(self, index: int) -> torch.Tensor:
        image = np.asarray(self._images[index])
        # torch.tensor copies, avoiding the read-only-memmap warning.
        tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).div_(255.0)
        if self.normalize:
            tensor = (tensor - self._mean) / self._std
        return tensor

    def __getitem__(self, index: int):
        tensor = self._image_tensor(index)
        label = int(self._labels[index])
        if not self.with_key:
            return tensor, label
        key_id = int(self._key_ids[index])
        return tensor, label, self._ring[key_id]

    # ------------------------------------------------------------------
    # Introspection used by experiment runners and tests
    # ------------------------------------------------------------------

    def raw_ciphertext(self, index: int) -> np.ndarray:
        """Return the stored ciphertext array (uint8 HWC) for a sample."""
        return np.asarray(self._images[index])

    @property
    def labels(self) -> np.ndarray:
        return self._labels

    @property
    def key_ids(self) -> np.ndarray:
        return self._key_ids

    @property
    def source_indices(self) -> Optional[np.ndarray]:
        return self._source_indices

    @property
    def key_embed_dim(self) -> int:
        return self._key_embed_dim

    @property
    def key_conditioning_ring(self) -> Dict[int, KeyConditioning]:
        return dict(self._ring)

    def key_ids_used(self) -> Tuple[int, ...]:
        return tuple(sorted(int(k) for k in np.unique(self._key_ids)))


def primary_split_name(split: str) -> str:
    """Map an extra test directory to its base split family."""
    return "test" if split.startswith("test") else split
