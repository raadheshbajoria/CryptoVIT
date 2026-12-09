#!/usr/bin/env python
"""Compute plaintext channel mean/std of the MedMix training set and write them to configs/medmix.yaml."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from cryptovit.datasets.medmix_dataset import load_medmix_splits, stats_indices
from cryptovit.datasets.medmnist_dataset import compute_channel_stats
from cryptovit.utils.config import CONFIGS_DIR, load_config


def main() -> None:
    cfg = load_config(overrides=["config=medmix", *sys.argv[1:]])
    root = Path(cfg.paths.project_root) / cfg.paths.raw_dir / "medmnist"
    train = load_medmix_splits(cfg, root, download=True, seed=int(cfg.project.seed))[0]
    images = [train[i][0] for i in stats_indices(len(train), 5000)]
    stats = compute_channel_stats(images)
    mean = [round(v, 4) for v in stats["mean"]]
    std = [round(v, 4) for v in stats["std"]]
    print(f"mean={mean} std={std}")

    path = CONFIGS_DIR / "medmix.yaml"
    text = path.read_text()
    text = re.sub(r"mean: \[[^\]]*\]", f"mean: {mean}", text, count=1)
    text = re.sub(r"std: \[[^\]]*\]", f"std: {std}", text, count=1)
    path.write_text(text)
    print(f"Updated {path}")


if __name__ == "__main__":
    main()
