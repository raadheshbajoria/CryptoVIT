"""P5 input specifications and configuration consistency.

The token count is derived from the model size and the patch size, so these
tests check the derivation, the registry, geometry rejection, and that every
configuration and every recorded trained run describes a geometry the registry
can name.

`TRAINED_RUNS` was read from the run_metadata.json files of the read-only
original worktree on 2026-12-13. The original tree is not part of this
checkout, so the values are pinned here instead of being read at test time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cryptovit.crypto import get_scheme
from cryptovit.datasets import (
    AmbiguousInputSpecError,
    GeometryMismatchError,
    InputSpec,
    InputSpecError,
    UnknownInputSpecError,
    build_encrypted_transform,
    get_input_spec,
    input_spec_names,
    register_input_spec,
    spec_for_geometry,
    spec_from_config,
    specs_for_geometry,
)
from cryptovit.models import build_model
from cryptovit.utils import load_config

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

CONFIG_FILES = [
    "cifar10_96.yaml",
    "cifar10_224.yaml",
    "cifar100.yaml",
    "dermamnist.yaml",
    "medmix.yaml",
    "block2.yaml",
]

# name from the original worktree, model_size, patch_size, trained parameters
TRAINED_RUNS = [
    ("experiments/review_baseline_20261022_211230", 96, 16, 525_994),
    ("experiments/standard_vit_cifar10_full_20261024", 96, 16, 525_994),
    ("experiments/standard_vit_cifar10_improvement_20261024", 96, 16, 525_994),
    ("experiments/cryptovit_smoke_20261114", 96, 16, 3_042_634),
    ("experiments/cryptovit_multikey_smoke_20261114", 96, 16, 3_042_634),
    ("experiments/cryptovit_cifar10_fixedkey_20261114", 96, 16, 3_042_634),
]


def _spec(size: int, name: str = "tmp", **kwargs) -> InputSpec:
    fields = dict(
        name=name,
        native_size=32,
        model_size=size,
        patch_size=16,
        channels=3,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    )
    fields.update(kwargs)
    return InputSpec(**fields)


# ---------------------------------------------------------------------------
# token derivation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size, expected", [(32, 5), (96, 37), (224, 197)])
def test_token_count_is_derived_from_geometry(size, expected):
    spec = _spec(size)
    assert spec.tokens == (size // 16) ** 2 + 1
    assert spec.tokens == expected
    assert spec.patch_grid == size // 16


def test_registered_specs_report_their_token_counts():
    assert get_input_spec("cifar10_96").tokens == 37
    assert get_input_spec("cifar10_224").tokens == 197
    assert get_input_spec("medmnist_224").tokens == 197
    assert get_input_spec("medmix_224").tokens == 197
    assert get_input_spec("cifar10_96").patch_grid == 6


def test_as_dict_carries_the_derived_token_count():
    record = get_input_spec("cifar10_96").as_dict()
    assert record["tokens"] == 37
    assert record["name"] == "cifar10_96"
    assert record["encrypted_stats"] is False


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def test_registry_contains_the_four_p5_specs():
    assert set(input_spec_names()) == {
        "cifar10_96",
        "cifar10_224",
        "medmnist_224",
        "medmix_224",
    }


def test_unknown_spec_name_is_rejected():
    for bad in ("", "  ", "cifar10_32", "cv3_96"):
        with pytest.raises(UnknownInputSpecError):
            get_input_spec(bad)


def test_duplicate_registration_is_a_programming_error():
    with pytest.raises(ValueError, match="already registered"):
        register_input_spec(_spec(96, name="cifar10_96"))


def test_spec_for_geometry_returns_the_unique_match():
    assert spec_for_geometry(96, 16).name == "cifar10_96"
    with pytest.raises(UnknownInputSpecError, match="no input spec"):
        spec_for_geometry(128, 16)


def test_ambiguous_geometry_requires_an_explicit_name():
    assert len(specs_for_geometry(224, 16)) == 3
    with pytest.raises(AmbiguousInputSpecError, match="Name one explicitly"):
        spec_for_geometry(224, 16)


# ---------------------------------------------------------------------------
# mismatch rejection
# ---------------------------------------------------------------------------


def test_mismatched_geometry_raises_and_never_resizes():
    with pytest.raises(GeometryMismatchError, match="Do not resize silently"):
        get_input_spec("cifar10_96").assert_matches(224, 16)
    with pytest.raises(GeometryMismatchError):
        get_input_spec("cifar10_96").assert_matches(96, 8)
    get_input_spec("cifar10_96").assert_matches(96, 16)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"model_size": 28}, "divisible"),
        ({"native_size": 0}, "positive integer"),
        ({"patch_size": 0}, "positive integer"),
        ({"channels": 0}, "positive integer"),
        ({"mean": (0.5, 0.5)}, "must have 3 values"),
        ({"std": (0.0, 0.5, 0.5)}, "greater than zero"),
        ({"mean": (float("nan"), 0.5, 0.5)}, "finite"),
        ({"resize": "nearest"}, "resize must be one of"),
        ({"resize": "none"}, "model_size == native_size"),
        ({"name": "  "}, "non-empty string"),
    ],
)
def test_invalid_spec_is_rejected(kwargs, match):
    with pytest.raises(InputSpecError, match=match):
        _spec(96, **kwargs)


# ---------------------------------------------------------------------------
# every recorded trained run has a valid spec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run, size, patch, params", TRAINED_RUNS)
def test_every_trained_run_geometry_has_a_registered_spec(run, size, patch, params):
    candidates = specs_for_geometry(size, patch)
    assert candidates, f"{run} at {size}px/patch {patch} has no registered spec"
    spec = candidates[0]
    assert spec.tokens == (size // patch) ** 2 + 1
    assert spec.name in input_spec_names()
    assert params > 0


def test_96px_runs_are_the_primary_cifar10_spec():
    spec = get_input_spec("cifar10_96")
    for _run, size, patch, _ in TRAINED_RUNS:
        spec.assert_matches(size, patch)
    assert spec.model_size == 96 and spec.native_size == 32


# ---------------------------------------------------------------------------
# configurations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CONFIG_FILES)
def test_config_geometry_is_consistent(name):
    cfg = load_config(extra_files=[name])
    assert cfg.dataset.image_size == cfg.model.image_size
    assert cfg.model.image_size % cfg.model.patch_size == 0
    assert specs_for_geometry(cfg.model.image_size, cfg.model.patch_size), (
        f"{name} uses an unregistered geometry"
    )
    assert cfg.dataset.num_classes == cfg.model.num_classes


@pytest.mark.parametrize(
    "name, expected_size",
    [("cifar10_96.yaml", 96), ("cifar10_224.yaml", 224)],
)
def test_new_cifar_configs_state_their_geometry(name, expected_size):
    cfg = load_config(extra_files=[name])
    assert cfg.dataset.name == "cifar10"
    assert cfg.dataset.image_size == expected_size
    assert cfg.model.image_size == expected_size
    assert cfg.model.patch_size == 16


@pytest.mark.parametrize("name", ["dermamnist.yaml", "medmix.yaml"])
def test_medical_configs_state_224(name):
    cfg = load_config(extra_files=[name])
    assert cfg.model.image_size == 224
    assert cfg.dataset.image_size == 224
    assert cfg.model.patch_size == 16


@pytest.mark.parametrize("name", ["cifar10_96.yaml", "cifar10_224.yaml"])
def test_config_does_not_change_the_encryption_scheme(name):
    cfg = load_config(extra_files=[name])
    assert cfg.encryption.scheme == "v1"
    assert get_scheme(cfg.encryption.scheme).available


@pytest.mark.parametrize("scheme", ["v1", "v2", "block2", "cv_chaos_v3"])
def test_every_named_scheme_resolves(scheme):
    spec = get_scheme(scheme)
    assert spec.scheme == scheme
    assert spec.available


def test_block2_config_still_selects_the_block_scheme():
    cfg = load_config(extra_files=["block2.yaml"])
    assert cfg.encryption.scheme == "block2"


# ---------------------------------------------------------------------------
# the spec supplies the loader arguments
# ---------------------------------------------------------------------------


def test_transform_args_feed_build_encrypted_transform():
    spec = get_input_spec("cifar10_96")
    transform = build_encrypted_transform(**spec.transform_args())
    assert transform.transforms[0].size == (96, 96)
    assert transform.transforms[-1].mean == pytest.approx(list(spec.mean))


def test_build_encrypted_transform_signature_is_unchanged():
    transform = build_encrypted_transform(96, CIFAR10_MEAN, CIFAR10_STD)
    assert transform.transforms[0].size == (96, 96)


def test_spec_from_config_describes_dermamnist_without_registering_it():
    cfg = load_config(extra_files=["dermamnist.yaml"])
    spec = spec_from_config(cfg)
    assert spec.native_size == 28
    assert spec.model_size == 224
    assert spec.tokens == 197
    assert spec.mean == pytest.approx(list(cfg.dataset.augmentation.mean))
    with pytest.raises(UnknownInputSpecError):
        get_input_spec(spec.name)


# ---------------------------------------------------------------------------
# model geometry
# ---------------------------------------------------------------------------


def test_cifar10_96_model_matches_its_spec():
    cfg = load_config(extra_files=["cifar10_96.yaml"])
    model = build_model(cfg).eval()
    spec = get_input_spec("cifar10_96")
    spec.assert_matches(cfg.model.image_size, cfg.model.patch_size)

    assert model.patch_embed.num_patches == spec.patch_grid**2 == 36
    assert model.pos_embed.shape[1] == spec.tokens == 37
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == 525_994

    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 96, 96))
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_cifar10_224_model_matches_its_spec():
    cfg = load_config(extra_files=["cifar10_224.yaml"])
    model = build_model(cfg).eval()
    spec = get_input_spec("cifar10_224")
    spec.assert_matches(cfg.model.image_size, cfg.model.patch_size)
    assert model.patch_embed.num_patches == 196
    assert model.pos_embed.shape[1] == 197
    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 224, 224))
    assert logits.shape == (1, 10)
