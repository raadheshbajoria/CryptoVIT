from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cryptovit.datasets.medmnist_dataset import (
    MEDMNIST_DATASETS,
    MedMNISTAdapter,
    load_medmnist_splits,
    medmnist_class_names,
)

logger = logging.getLogger(__name__)

MEDMIX_NAME = "medmix"

# Single-label 2D MedMNIST sets, all 28x28. ChestMNIST is multi-label and left out;
# OrganC/OrganS share OrganA's labels (other slicing planes) and are left out too.
MEDMIX_DOMAINS: Tuple[str, ...] = (
    "dermamnist",
    "bloodmnist",
    "pathmnist",
    "pneumoniamnist",
    "octmnist",
    "breastmnist",
    "organamnist",
    "tissuemnist",
    "retinamnist",
)

DOMAIN_LABELS: Dict[str, str] = {
    "dermamnist": "skin",
    "bloodmnist": "blood",
    "pathmnist": "colon pathology",
    "pneumoniamnist": "chest x-ray",
    "octmnist": "retina oct",
    "breastmnist": "breast ultrasound",
    "organamnist": "abdominal ct",
    "tissuemnist": "kidney tissue",
    "retinamnist": "fundus",
}


def is_medmix(dataset_name: str) -> bool:
    return dataset_name == MEDMIX_NAME


def medmix_domains(cfg: Optional[DictConfig] = None) -> List[str]:
    if cfg is not None:
        chosen = cfg.dataset.get("medmix", {}).get("domains")
        if chosen:
            return [str(d) for d in chosen]
    return list(MEDMIX_DOMAINS)


def medmix_num_classes(domains: Sequence[str]) -> int:
    return sum(MEDMNIST_DATASETS[d][1] for d in domains)


def medmix_class_names(domains: Optional[Sequence[str]] = None) -> List[str]:
    names: List[str] = []
    for d in domains or MEDMIX_DOMAINS:
        names.extend(f"{DOMAIN_LABELS.get(d, d)}: {n}" for n in medmnist_class_names(d))
    return names


def domain_offsets(domains: Sequence[str]) -> List[int]:
    offsets, total = [], 0
    for d in domains:
        offsets.append(total)
        total += MEDMNIST_DATASETS[d][1]
    return offsets


def domain_of_class(domains: Sequence[str]) -> np.ndarray:
    return np.concatenate(
        [np.full(MEDMNIST_DATASETS[d][1], i, dtype=np.int64) for i, d in enumerate(domains)]
    )


def _capped_indices(n: int, cap: Optional[int], seed: int) -> np.ndarray:
    if cap is None or cap <= 0 or n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=cap, replace=False))


def stats_indices(n: int, n_samples: int = 2000) -> List[int]:
    """Evenly spread indices, so normalisation statistics see every domain."""
    if n <= n_samples:
        return list(range(n))
    return np.linspace(0, n - 1, n_samples).round().astype(int).tolist()


class MedMixDataset(Dataset):
    """Several MedMNIST sets joined into one label space (labels shifted per domain)."""

    def __init__(
        self,
        parts: Sequence[MedMNISTAdapter],
        domains: Sequence[str],
        cap: Optional[int] = None,
        seed: int = 42,
        transform: Optional[Callable] = None,
    ):
        if len(parts) != len(domains):
            raise ValueError("parts and domains must have the same length.")
        self.parts = list(parts)
        self.domains = list(domains)
        self.transform = transform
        self.offsets = domain_offsets(self.domains)

        part_ids, local_ids, targets, sample_domains = [], [], [], []
        for i, (part, off) in enumerate(zip(self.parts, self.offsets)):
            idx = _capped_indices(len(part), cap, seed + i)
            part_targets = np.asarray(part.targets, dtype=np.int64)[idx]
            part_ids.append(np.full(len(idx), i, dtype=np.int64))
            local_ids.append(idx.astype(np.int64))
            targets.append(part_targets + off)
            sample_domains.append(np.full(len(idx), i, dtype=np.int64))

        self._part_ids = np.concatenate(part_ids)
        self._local_ids = np.concatenate(local_ids)
        self.targets: List[int] = np.concatenate(targets).tolist()
        self.sample_domains: List[int] = np.concatenate(sample_domains).tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        part = self.parts[int(self._part_ids[idx])]
        img, _ = part[int(self._local_ids[idx])]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]

    def domain_counts(self) -> Dict[str, int]:
        counts = np.bincount(self.sample_domains, minlength=len(self.domains))
        return {d: int(c) for d, c in zip(self.domains, counts)}


def load_medmix_splits(
    cfg: DictConfig,
    root: Path,
    download: bool = True,
    seed: int = 42,
) -> Tuple[MedMixDataset, MedMixDataset, MedMixDataset]:
    domains = medmix_domains(cfg)
    mix_cfg = cfg.dataset.get("medmix", {})
    caps = {
        "train": mix_cfg.get("train_cap"),
        "val": mix_cfg.get("val_cap"),
        "test": mix_cfg.get("test_cap"),
    }
    size = int(cfg.dataset.get("medmnist_size", 28))
    per_domain = {d: load_medmnist_splits(d, root, size=size, download=download) for d in domains}
    splits = []
    for i, split in enumerate(("train", "val", "test")):
        parts = [per_domain[d][i] for d in domains]
        splits.append(MedMixDataset(parts, domains, cap=caps[split], seed=seed))
    for split, ds in zip(("train", "val", "test"), splits):
        logger.info("MedMix %s: %d images %s", split, len(ds), ds.domain_counts())
    return tuple(splits)


class _Transformed(Dataset):
    def __init__(self, base: MedMixDataset, transform: Callable):
        self.base = base
        self.transform = transform
        self.targets = base.targets

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        return self.transform(img), label


def get_medmix_dataloaders(
    cfg: DictConfig,
    data_root: Optional[Path] = None,
    download: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    from cryptovit.datasets.cifar_dataset import build_eval_transform, build_train_transform

    if data_root is None:
        data_root = Path(cfg.paths.project_root) / cfg.paths.raw_dir
    train_b, val_b, test_b = load_medmix_splits(
        cfg, Path(data_root) / "medmnist", download=download, seed=seed
    )
    eval_tf = build_eval_transform(cfg)
    train_ds = _Transformed(train_b, build_train_transform(cfg))
    val_ds = _Transformed(val_b, eval_tf)
    test_ds = _Transformed(test_b, eval_tf)

    loader_kwargs = dict(num_workers=cfg.dataset.num_workers, pin_memory=cfg.dataset.pin_memory)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=cfg.dataset.num_workers > 0,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.evaluation.batch_size, shuffle=False, **loader_kwargs
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.evaluation.batch_size, shuffle=False, **loader_kwargs
    )
    return train_loader, val_loader, test_loader


def per_domain_metrics(
    confusion: Sequence[Sequence[int]], domains: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    """Per-domain accuracy, balanced accuracy and domain-recognition rate from a confusion matrix."""
    cm = np.asarray(confusion, dtype=np.int64)
    dom = domain_of_class(domains)
    out: Dict[str, Dict[str, float]] = {}
    for i, d in enumerate(domains):
        rows = np.where(dom == i)[0]
        sub = cm[rows]
        n = int(sub.sum())
        if n == 0:
            continue
        correct = int(np.trace(cm[np.ix_(rows, rows)]))
        support = sub.sum(axis=1)
        recalls = [cm[r, r] / s for r, s in zip(rows, support) if s > 0]
        out[d] = {
            "num_samples": n,
            "accuracy": correct / n,
            "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
            "domain_recognition": float(sub[:, rows].sum() / n),
        }
    return out
