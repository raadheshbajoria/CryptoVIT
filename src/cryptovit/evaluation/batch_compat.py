"""Batch-shape adapters for evaluation (P4, extended in P6-B).

`cryptovit.evaluation.metrics` is a KEEP file in the integration plan, so the
key-conditioned batch path lives here instead of inside the evaluator.

Two pieces are provided:

* `unpack_batch`, the Phase 3 batch contract: a two-element batch gives
  `(images, labels, None)`, a three-element batch gives
  `(images, labels, key_conditionings)`, and any other length is an error;
* `evaluate_model_batched`, a thin wrapper that routes the key representation
  of each batch to the model and then calls the unchanged
  `cryptovit.evaluation.metrics.evaluate_model` for every metric.

A `KeyConditioning` from the P6-B canonical derivation is moved to the device
without changing its identity. Legacy raw tensors are still passed through for
the legacy optional contract; the strict research contract rejects them in the
model itself.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cryptovit.evaluation.metrics import evaluate_model as _evaluate_model
from cryptovit.models.key_conditioning import KeyConditioning


def unpack_batch(batch) -> Tuple[torch.Tensor, torch.Tensor, object]:
    """Normalise a batch to ``(images, labels, key_representation)``.

    A two-element batch gives ``None`` for the key, which keeps the plaintext
    behaviour of the evaluator. Any other length is rejected.
    """
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    if len(batch) == 2:
        return batch[0], batch[1], None
    raise ValueError(
        f"Expected a 2- or 3-element batch, got {type(batch).__name__} of length {len(batch)}"
    )


def _move_key(key, device: torch.device):
    if key is None:
        return None
    if isinstance(key, KeyConditioning):
        return key.to(device)
    if isinstance(key, torch.Tensor):
        return key.to(device, non_blocking=True)
    raise TypeError(
        "batch key must be a KeyConditioning, a legacy torch.Tensor or None; "
        f"got {type(key).__name__}"
    )


class _KeyRouter(nn.Module):
    """Forward a pending per-batch key, or the caller-supplied fixed key."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.pending = None

    def forward(self, images: torch.Tensor, key_embedding=None):
        key = self.pending if self.pending is not None else key_embedding
        if key is None:
            return self.model(images)
        return self.model(images, key_embedding=key)


class _KeyedBatches:
    """Yield ``(images, labels)`` and set the key for the current batch."""

    def __init__(self, loader: Iterable, router: _KeyRouter, device: torch.device):
        self.loader = loader
        self.router = router
        self.device = device

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            images, labels, key = unpack_batch(batch)
            self.router.pending = _move_key(key, self.device)
            yield images, labels


def evaluate_model_batched(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    class_names: Optional[List[str]] = None,
    num_classes: Optional[int] = None,
    key_embedding=None,
):
    """Evaluate a key-conditioned model with two- or three-element batches.

    Signatures, return keys and metric values are those of
    `cryptovit.evaluation.metrics.evaluate_model`, which does the work.
    """
    router = _KeyRouter(model)
    batches = _KeyedBatches(loader, router, device)
    fixed = _move_key(key_embedding, device)
    return _evaluate_model(
        router,
        batches,
        device,
        use_amp=use_amp,
        class_names=class_names,
        num_classes=num_classes,
        key_embedding=fixed,
    )


__all__ = ["unpack_batch", "evaluate_model_batched"]
