"""Input specifications for the unified dataset layer (P5).

One object names the geometry and the normalisation of one experiment. The
token count is derived from the model size and the patch size, so it cannot be
stored by hand and cannot drift from the model.

The registry holds only geometries that the repository can describe now. A
checkpoint is expected to record its spec name; loading it with another spec is
a hard error, not a silent resize.

This module changes no loader. `build_encrypted_transform` keeps its
signature; `InputSpec.transform_args()` supplies its arguments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
DERMAMNIST_MEAN = (0.7631, 0.5381, 0.5614)
DERMAMNIST_STD = (0.1366, 0.1543, 0.1692)
MEDMIX_PLAINTEXT_MEAN = (0.4959, 0.4141, 0.4488)
MEDMIX_PLAINTEXT_STD = (0.3302, 0.2847, 0.2932)

_ALLOWED_RESIZE = ("bilinear", "none")


class InputSpecError(ValueError):
    """Base class for input-specification errors."""


class UnknownInputSpecError(InputSpecError):
    """The name is not in the registry."""


class GeometryMismatchError(InputSpecError):
    """A model or a checkpoint does not match the named specification."""


class AmbiguousInputSpecError(InputSpecError):
    """More than one registered specification has the same geometry."""


@dataclass(frozen=True)
class InputSpec:
    """Geometry and normalisation of one experiment.

    ``native_size`` is the dataset's own resolution. ``model_size`` is what the
    network receives after an explicit resize. ``tokens`` is derived:
    ``(model_size // patch_size) ** 2 + 1``, the patch grid plus the class
    token.
    """

    name: str
    native_size: int
    model_size: int
    patch_size: int
    channels: int
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    resize: str = "bilinear"
    encrypted_stats: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InputSpecError("name must be a non-empty string")
        for field_name in ("native_size", "model_size", "patch_size", "channels"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or value < 1:
                raise InputSpecError(f"{field_name} must be a positive integer; got {value!r}")
        if self.model_size % self.patch_size:
            raise InputSpecError(
                f"model_size ({self.model_size}) must be divisible by patch_size "
                f"({self.patch_size})"
            )
        mean = tuple(float(v) for v in self.mean)
        std = tuple(float(v) for v in self.std)
        if len(mean) != self.channels or len(std) != self.channels:
            raise InputSpecError(
                f"mean and std must have {self.channels} values; got {len(mean)} and {len(std)}"
            )
        if any(not math.isfinite(v) for v in mean + std):
            raise InputSpecError("mean and std must be finite")
        if any(v <= 0.0 for v in std):
            raise InputSpecError("std values must be greater than zero")
        if self.resize not in _ALLOWED_RESIZE:
            raise InputSpecError(f"resize must be one of {_ALLOWED_RESIZE}; got {self.resize!r}")
        if self.resize == "none" and self.model_size != self.native_size:
            raise InputSpecError(
                "resize='none' needs model_size == native_size; "
                f"got {self.model_size} and {self.native_size}"
            )
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @property
    def patch_grid(self) -> int:
        return self.model_size // self.patch_size

    @property
    def tokens(self) -> int:
        """Patch grid squared plus one class token. Derived, never stored."""
        return self.patch_grid ** 2 + 1

    def transform_args(self) -> Dict[str, object]:
        """Keyword arguments for `build_encrypted_transform`."""
        return {"image_size": self.model_size, "mean": list(self.mean), "std": list(self.std)}

    def matches(self, model_size: int, patch_size: int = 16, channels: int = 3) -> bool:
        return (
            self.model_size == model_size
            and self.patch_size == patch_size
            and self.channels == channels
        )

    def assert_matches(self, model_size: int, patch_size: int = 16, channels: int = 3) -> None:
        """Raise when a model geometry does not match this specification."""
        if not self.matches(model_size, patch_size, channels):
            raise GeometryMismatchError(
                f"spec {self.name!r} is {self.model_size}px/patch {self.patch_size}/"
                f"{self.channels}ch; got {model_size}px/patch {patch_size}/{channels}ch. "
                "Do not resize silently."
            )

    def as_dict(self) -> Dict[str, object]:
        """Flat record for a manifest or a checkpoint provenance block."""
        return {
            "name": self.name,
            "native_size": self.native_size,
            "model_size": self.model_size,
            "patch_size": self.patch_size,
            "tokens": self.tokens,
            "channels": self.channels,
            "mean": list(self.mean),
            "std": list(self.std),
            "resize": self.resize,
            "encrypted_stats": self.encrypted_stats,
        }


_SPECS: Dict[str, InputSpec] = {}


def register_input_spec(spec: InputSpec) -> InputSpec:
    """Register one specification. A duplicate name is a programming error."""
    if not isinstance(spec, InputSpec):
        raise TypeError(f"spec must be an InputSpec, got {type(spec).__name__}")
    if spec.name in _SPECS:
        raise ValueError(f"input spec {spec.name!r} is already registered")
    _SPECS[spec.name] = spec
    return spec


def input_spec_names() -> Tuple[str, ...]:
    return tuple(_SPECS)


def get_input_spec(name: str) -> InputSpec:
    """Resolve one name. Never substitutes another specification."""
    if not isinstance(name, str) or not name.strip():
        raise UnknownInputSpecError(f"spec name must be a non-empty string; got {name!r}")
    spec = _SPECS.get(name)
    if spec is None:
        known = ", ".join(input_spec_names()) or "(none)"
        raise UnknownInputSpecError(f"unknown input spec {name!r}; known specs: {known}")
    return spec


def specs_for_geometry(
    model_size: int, patch_size: int = 16, channels: int = 3
) -> Tuple[InputSpec, ...]:
    """Every registered specification with this geometry."""
    return tuple(
        spec for spec in _SPECS.values() if spec.matches(model_size, patch_size, channels)
    )


def spec_for_geometry(
    model_size: int, patch_size: int = 16, channels: int = 3
) -> InputSpec:
    """The single registered specification with this geometry."""
    found = specs_for_geometry(model_size, patch_size, channels)
    if not found:
        raise UnknownInputSpecError(
            f"no input spec for {model_size}px/patch {patch_size}/{channels}ch; "
            f"known specs: {', '.join(input_spec_names())}"
        )
    if len(found) > 1:
        raise AmbiguousInputSpecError(
            f"several input specs share {model_size}px/patch {patch_size}/{channels}ch: "
            f"{', '.join(spec.name for spec in found)}. Name one explicitly."
        )
    return found[0]


def spec_from_config(cfg, encrypted: bool = False) -> InputSpec:
    """Describe a loaded config without registering it.

    This reads the effective values only. It does not change the config and it
    does not alter loader behaviour.
    """
    dataset = cfg.dataset
    model = cfg.model
    augmentation: Mapping = dataset.get("augmentation", {})
    spec = InputSpec(
        name=f"{dataset.name}_{int(model.image_size)}",
        native_size=int(dataset.get("medmnist_size", 32)),
        model_size=int(model.image_size),
        patch_size=int(model.patch_size),
        channels=int(model.get("in_channels", 3)),
        mean=tuple(augmentation.get("mean", CIFAR10_MEAN)),
        std=tuple(augmentation.get("std", CIFAR10_STD)),
        resize="bilinear",
        encrypted_stats=bool(encrypted),
    )
    return spec


register_input_spec(
    InputSpec(
        name="cifar10_96",
        native_size=32,
        model_size=96,
        patch_size=16,
        channels=3,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
        resize="bilinear",
        encrypted_stats=False,
    )
)
register_input_spec(
    InputSpec(
        name="cifar10_224",
        native_size=32,
        model_size=224,
        patch_size=16,
        channels=3,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
        resize="bilinear",
        encrypted_stats=False,
    )
)
register_input_spec(
    InputSpec(
        name="medmnist_224",
        native_size=28,
        model_size=224,
        patch_size=16,
        channels=3,
        mean=DERMAMNIST_MEAN,
        std=DERMAMNIST_STD,
        resize="bilinear",
        encrypted_stats=False,
    )
)
register_input_spec(
    InputSpec(
        name="medmix_224",
        native_size=28,
        model_size=224,
        patch_size=16,
        channels=3,
        mean=MEDMIX_PLAINTEXT_MEAN,
        std=MEDMIX_PLAINTEXT_STD,
        resize="bilinear",
        encrypted_stats=False,
    )
)


__all__ = [
    "InputSpec",
    "InputSpecError",
    "UnknownInputSpecError",
    "GeometryMismatchError",
    "AmbiguousInputSpecError",
    "register_input_spec",
    "input_spec_names",
    "get_input_spec",
    "specs_for_geometry",
    "spec_for_geometry",
    "spec_from_config",
]
