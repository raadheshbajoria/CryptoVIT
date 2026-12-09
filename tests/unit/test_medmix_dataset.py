from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from cryptovit.datasets.encrypted_dataset import build_encrypted_loaders
from cryptovit.datasets.medmix_dataset import (
    MEDMIX_DOMAINS,
    MedMixDataset,
    domain_offsets,
    medmix_class_names,
    medmix_num_classes,
    per_domain_metrics,
    stats_indices,
)
from cryptovit.datasets.medmnist_dataset import MedMNISTAdapter
from cryptovit.training.trainer import TimeBudgetReached
from cryptovit.utils import load_config
from tests.unit.test_trainer_resume import _cfg, _data, _model


class FakeMedMNIST(Dataset):
    def __init__(self, n, num_classes, mode="RGB", seed=0):
        rng = np.random.default_rng(seed)
        shape = (28, 28, 3) if mode == "RGB" else (28, 28)
        self.imgs = rng.integers(0, 256, (n, *shape), dtype=np.uint8)
        self.labels = (np.arange(n) % num_classes).reshape(-1, 1)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return Image.fromarray(self.imgs[i]), self.labels[i]


DOMAINS = ["dermamnist", "pneumoniamnist", "octmnist"]


def _mix(cap=None, n=(14, 6, 20)):
    parts = [
        MedMNISTAdapter(FakeMedMNIST(n[0], 7)),
        MedMNISTAdapter(FakeMedMNIST(n[1], 2, mode="L")),
        MedMNISTAdapter(FakeMedMNIST(n[2], 4, mode="L")),
    ]
    return MedMixDataset(parts, DOMAINS, cap=cap, seed=0)


def test_default_mix_has_56_classes_and_config_validates():
    assert medmix_num_classes(MEDMIX_DOMAINS) == 56
    cfg = load_config(overrides=["config=medmix", "config=block2"])
    assert cfg.dataset.num_classes == cfg.model.num_classes == 56
    assert cfg.encryption.scheme == "block2"


def test_wrong_num_classes_is_rejected():
    with pytest.raises(ValueError, match="num_classes"):
        load_config(overrides=["config=medmix", "dataset.num_classes=7"])


def test_labels_are_offset_per_domain():
    ds = _mix()
    assert domain_offsets(DOMAINS) == [0, 7, 9]
    assert len(ds) == 40
    assert set(ds.targets[:14]) == set(range(7))
    assert set(ds.targets[14:20]) == {7, 8}
    assert set(ds.targets[20:]) == {9, 10, 11, 12}
    img, label = ds[15]
    assert isinstance(img, Image.Image) and img.mode == "RGB"
    assert label == ds.targets[15]


def test_cap_limits_each_domain():
    ds = _mix(cap=5)
    assert ds.domain_counts() == {"dermamnist": 5, "pneumoniamnist": 5, "octmnist": 5}
    assert _mix(cap=5).targets == ds.targets


def test_class_names_are_prefixed_with_domain():
    names = medmix_class_names(DOMAINS)
    assert len(names) == 13
    assert names[0].startswith("skin: ")
    assert names[7].startswith("chest x-ray: ")


def test_stats_indices_cover_whole_dataset():
    idx = stats_indices(10_000, 100)
    assert len(idx) == 100 and idx[0] == 0 and idx[-1] == 9_999
    assert stats_indices(50, 100) == list(range(50))


def test_per_domain_metrics():
    cm = np.zeros((13, 13), dtype=int)
    cm[0, 0] = 8
    cm[0, 1] = 2
    cm[7, 7] = 3
    cm[7, 0] = 1
    out = per_domain_metrics(cm, DOMAINS)
    assert out["dermamnist"]["accuracy"] == pytest.approx(0.8)
    assert out["dermamnist"]["domain_recognition"] == pytest.approx(1.0)
    assert out["pneumoniamnist"]["accuracy"] == pytest.approx(0.75)
    assert out["pneumoniamnist"]["domain_recognition"] == pytest.approx(0.75)
    assert "octmnist" not in out


def test_encrypted_loaders_work_with_mix():
    cfg = load_config(
        overrides=[
            "config=medmix",
            "config=block2",
            "dataset.num_workers=0",
            "dataset.pin_memory=false",
            "training.batch_size=4",
            "evaluation.batch_size=4",
            f"dataset.medmix.domains=[{','.join(DOMAINS)}]",
            "dataset.num_classes=13",
            "model.num_classes=13",
        ]
    )
    mix = _mix()
    train, val, test = build_encrypted_loaders(cfg, mix, mix, "k", seed=0, base_val=mix)
    x, y = next(iter(train))
    assert x.shape == (4, 3, 224, 224)
    assert int(y.max()) < 13


def test_trainer_stops_on_time_budget_and_resumes(tmp_path):
    from cryptovit.training import Trainer

    loader = _data()
    trainer = Trainer(_model(), _cfg(epochs=5), torch.device("cpu"), tmp_path)
    with pytest.raises(TimeBudgetReached):
        trainer.fit(loader, loader, resume=True, deadline=time.time() - 1)
    assert len(trainer.history["val_acc"]) == 1
    resumed = Trainer(_model(), _cfg(epochs=5), torch.device("cpu"), tmp_path)
    history = resumed.fit(loader, loader, resume=True)
    assert len(history["val_acc"]) == 5
