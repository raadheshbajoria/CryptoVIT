"""Model family registry and checkpoint provenance checks (P6).

The registry names the two implemented model families, rebuilds a model from a
recorded architecture, and refuses a checkpoint whose recorded provenance does
not match the file it is loaded into.

It does not replace `cryptovit.models.build_model`: existing entry points keep
their behaviour. P6 adds an explicit, auditable path for checkpoints.

Labels: `vit_standard` and `cryptovit_legacy` are VERIFIED here. `kca_film` is
proposed future work and is not registered.
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from cryptovit.datasets.specs import get_input_spec
from cryptovit.models.cryptovit import CryptoViT
from cryptovit.models.key_conditioning import (
    KEY_REPRESENTATION_VERSION,
    normalize_scheme,
)
from cryptovit.models.vit import VisionTransformer

__all__ = [
    "MODEL_FAMILIES",
    "KEY_CONDITIONING_METHODS",
    "ModelFamily",
    "ProvenanceMismatchError",
    "architecture_from_config",
    "assert_model_matches_provenance",
    "build_from_architecture",
    "checkpoint_sha256",
    "conditioning_record_for_family",
    "family_for_model_name",
    "load_checkpoint_with_provenance",
    "model_summary",
    "validate_conditioning_provenance",
    "verify_parameters",
]


class ProvenanceMismatchError(ValueError):
    """A checkpoint, a model and its recorded provenance do not agree."""


@dataclass(frozen=True)
class ModelFamily:
    name: str
    module: str
    key_conditioned: bool
    key_contract: Optional[str]
    model_names: Tuple[str, ...]


MODEL_FAMILIES: Dict[str, ModelFamily] = {
    "vit_standard": ModelFamily(
        name="vit_standard",
        module="cryptovit.models.vit.VisionTransformer",
        key_conditioned=False,
        key_contract=None,
        model_names=("vit_tiny", "vit_small", "vit_base"),
    ),
    "cryptovit_legacy": ModelFamily(
        name="cryptovit_legacy",
        module="cryptovit.models.cryptovit.CryptoViT",
        key_conditioned=True,
        key_contract="optional",
        model_names=("cryptovit",),
    ),
    "cryptovit_research": ModelFamily(
        name="cryptovit_research",
        module="cryptovit.models.cryptovit.CryptoViT",
        key_conditioned=True,
        key_contract="required",
        model_names=("cryptovit_research",),
    ),
}

# The key-conditioning method that each registered model family is bound to.
# A checkpoint's recorded conditioning method must match its family; it is
# never inferred from state-dict shapes.
KEY_CONDITIONING_METHODS: Dict[str, str] = {
    "vit_standard": "none",
    "cryptovit_legacy": "legacy_repeated_digest",
    "cryptovit_research": "canonical",
}


def conditioning_record_for_family(family: str) -> Dict[str, object]:
    """Return the explicit key-conditioning declaration for one model family."""
    if family not in MODEL_FAMILIES:
        raise ProvenanceMismatchError(
            f"unknown model family {family!r}; known families: {sorted(MODEL_FAMILIES)}"
        )
    fam = MODEL_FAMILIES[family]
    return {
        "method": KEY_CONDITIONING_METHODS[family],
        "key_conditioned": bool(fam.key_conditioned),
        "key_contract": fam.key_contract,
        "representation_version": (
            KEY_REPRESENTATION_VERSION if family == "cryptovit_research" else None
        ),
    }


def validate_conditioning_provenance(
    provenance: Mapping,
    *,
    expected_family: Optional[str] = None,
    expected_scheme: Optional[str] = None,
    require_declared: bool = False,
) -> Dict[str, object]:
    """Check model family, key-conditioning declaration and cipher scheme agree.

    A canonical research checkpoint must explicitly declare canonical key
    conditioning. Legacy records may omit the declaration only when loaded by
    an explicitly legacy path, and a present declaration must still agree with
    the recorded family and architecture. No field is rewritten here.
    """
    if not isinstance(provenance, Mapping):
        raise ProvenanceMismatchError(
            f"provenance must be a mapping; got {type(provenance).__name__}"
        )
    model = provenance.get("model")
    if not isinstance(model, Mapping):
        raise ProvenanceMismatchError("provenance has no model block.")
    architecture = model.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ProvenanceMismatchError("provenance model block has no architecture record.")

    family = model.get("family")
    arch_family = architecture.get("family")
    if family not in MODEL_FAMILIES:
        raise ProvenanceMismatchError(
            f"unknown model family {family!r}; known families: {sorted(MODEL_FAMILIES)}"
        )
    if arch_family is None:
        raise ProvenanceMismatchError("architecture record does not declare a family.")
    if arch_family != family:
        raise ProvenanceMismatchError(
            f"provenance family {family!r} contradicts architecture family {arch_family!r}."
        )
    if expected_family is not None and family != expected_family:
        raise ProvenanceMismatchError(
            f"checkpoint model family {family!r} is incompatible with requested family "
            f"{expected_family!r}."
        )

    fam = MODEL_FAMILIES[family]
    arch_contract = architecture.get("key_contract")
    if fam.key_conditioned:
        if arch_contract != fam.key_contract:
            raise ProvenanceMismatchError(
                f"family {family!r} requires key_contract={fam.key_contract!r}; "
                f"architecture records {arch_contract!r}."
            )
    elif arch_contract is not None:
        raise ProvenanceMismatchError(
            f"family {family!r} is not key-conditioned but architecture records "
            f"key_contract={arch_contract!r}."
        )

    expected_method = KEY_CONDITIONING_METHODS[family]
    expected_version = KEY_REPRESENTATION_VERSION if family == "cryptovit_research" else None
    declared = model.get("key_conditioning")
    if declared is None:
        if family == "cryptovit_research" or require_declared:
            raise ProvenanceMismatchError(
                f"provenance model.key_conditioning is required for family {family!r}; "
                "the conditioning method must be declared explicitly."
            )
        declaration_state = "implicit_family"
    else:
        if not isinstance(declared, Mapping):
            raise ProvenanceMismatchError("provenance model.key_conditioning must be a mapping.")
        required = ("method", "key_conditioned", "key_contract", "representation_version")
        missing = [field for field in required if field not in declared]
        if missing:
            raise ProvenanceMismatchError(
                f"provenance model.key_conditioning is missing {missing}."
            )
        if declared.get("method") != expected_method:
            raise ProvenanceMismatchError(
                f"recorded key-conditioning method {declared.get('method')!r} does not "
                f"match family {family!r} method {expected_method!r}."
            )
        if declared.get("key_conditioned") is not fam.key_conditioned:
            raise ProvenanceMismatchError(
                "recorded key_conditioned flag does not match the model family."
            )
        if declared.get("key_contract") != fam.key_contract:
            raise ProvenanceMismatchError(
                f"recorded key_contract {declared.get('key_contract')!r} does not match "
                f"family {family!r} contract {fam.key_contract!r}."
            )
        if declared.get("representation_version") != expected_version:
            raise ProvenanceMismatchError(
                "recorded key-conditioning representation_version "
                f"{declared.get('representation_version')!r} does not match "
                f"expected {expected_version!r}."
            )
        declaration_state = "declared"

    scheme: Optional[str] = None
    if fam.key_conditioned:
        cipher = provenance.get("cipher")
        if not isinstance(cipher, Mapping):
            raise ProvenanceMismatchError("provenance has no cipher block.")
        raw_scheme = cipher.get("scheme")
        if raw_scheme is None or not str(raw_scheme).strip():
            raise ProvenanceMismatchError(
                f"family {family!r} requires a recorded cipher scheme; "
                "key conditioning is scheme-bound."
            )
        try:
            scheme = normalize_scheme(str(raw_scheme))
        except Exception as exc:
            raise ProvenanceMismatchError(
                f"recorded cipher scheme {raw_scheme!r} is not a valid key-conditioning scheme."
            ) from exc
        if expected_scheme is not None:
            try:
                wanted = normalize_scheme(str(expected_scheme))
            except Exception as exc:
                raise ProvenanceMismatchError(
                    f"requested cipher scheme {expected_scheme!r} is invalid."
                ) from exc
            if scheme != wanted:
                raise ProvenanceMismatchError(
                    f"checkpoint cipher scheme {scheme!r} does not match requested "
                    f"model scheme {wanted!r}."
                )

    return {
        "family": family,
        "method": expected_method,
        "key_conditioned": fam.key_conditioned,
        "key_contract": fam.key_contract,
        "representation_version": expected_version,
        "scheme": scheme,
        "declaration": declaration_state,
    }


def family_for_model_name(name: str) -> ModelFamily:
    """Map a config model name to its family. Never guesses."""
    if not isinstance(name, str) or not name.strip():
        raise ProvenanceMismatchError(f"model name must be a non-empty string; got {name!r}")
    lowered = name.lower()
    for family in MODEL_FAMILIES.values():
        if lowered in family.model_names:
            return family
    known = ", ".join(sorted(m for f in MODEL_FAMILIES.values() for m in f.model_names))
    raise ProvenanceMismatchError(f"unknown model name {name!r}; known names: {known}")


def _family_for_record(name: Optional[str], family: Optional[str]) -> ModelFamily:
    if family is not None:
        if family not in MODEL_FAMILIES:
            raise ProvenanceMismatchError(
                f"unknown model family {family!r}; known families: {sorted(MODEL_FAMILIES)}"
            )
        return MODEL_FAMILIES[family]
    if name is None:
        raise ProvenanceMismatchError(
            "provenance must name the model family or a known model name."
        )
    return family_for_model_name(name)


def architecture_from_config(cfg, family: Optional[str] = None) -> Dict[str, object]:
    """Read an exact constructor record from a loaded config.

    Every field is read; a missing field is an error, not a default. That keeps a
    provenance record from describing a different model than the one trained.
    """
    m = cfg.model
    fam = _family_for_record(getattr(m, "name", None), family)
    common = {
        "image_size": int(m.image_size),
        "patch_size": int(m.patch_size),
        "in_channels": int(m.in_channels),
        "num_classes": int(m.num_classes),
        "embed_dim": int(m.embed_dim),
        "depth": int(m.depth),
        "num_heads": int(m.num_heads),
        "mlp_ratio": float(m.mlp_ratio),
        "dropout": float(m.dropout),
        "attn_dropout": float(m.attn_dropout),
        "drop_path_rate": float(m.drop_path_rate),
        "pool": str(m.pool),
    }
    if fam.key_conditioned:
        default_contract = fam.key_contract or "optional"
        common.update(
            hidden_dim=int(m.hidden_dim),
            key_embed_dim=int(m.key_embed_dim),
            key_contract=str(m.get("key_contract", default_contract)),
        )
    return {"family": fam.name, **common}


def build_from_architecture(architecture: Mapping[str, object]) -> nn.Module:
    """Build a registered model from a recorded architecture record."""
    if not isinstance(architecture, Mapping):
        raise ProvenanceMismatchError(
            f"architecture must be a mapping; got {type(architecture).__name__}"
        )
    arch = dict(architecture)
    fam = _family_for_record(arch.pop("name", None), arch.pop("family", None))
    cls = CryptoViT if fam.key_conditioned else VisionTransformer

    # A class object cannot be stored in JSON, and the default selectors are
    # recorded by name in the model block, not in the architecture record.
    allowed = set(inspect.signature(cls.__init__).parameters) - {"self", "patch_embedding_cls"}
    unsupported = sorted(set(arch) - allowed)
    if unsupported:
        raise ProvenanceMismatchError(
            f"architecture field(s) {unsupported} are not constructor arguments of {cls.__name__}"
        )
    missing = sorted(allowed - set(arch))
    if missing:
        raise ProvenanceMismatchError(
            f"architecture is missing {cls.__name__} field(s) {missing}; "
            "a provenance record must be complete."
        )
    if fam.key_contract == "required" and arch.get("key_contract") != "required":
        raise ProvenanceMismatchError(
            f"family {fam.name!r} requires key_contract='required'; "
            f"architecture records {arch.get('key_contract')!r}."
        )
    return cls(**arch)


def model_summary(model: nn.Module) -> Dict[str, object]:
    """Parameter count, geometry and class count of a built model."""
    if isinstance(model, CryptoViT):
        family = (
            "cryptovit_research"
            if getattr(model, "key_contract", "optional") == "required"
            else "cryptovit_legacy"
        )
    elif isinstance(model, VisionTransformer):
        family = "vit_standard"
    else:
        raise ProvenanceMismatchError(
            f"model type {type(model).__name__} is not in the P6 registry."
        )
    patch_embed = model.patch_embed
    return {
        "family": family,
        "params": int(sum(p.numel() for p in model.parameters())),
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "image_size": int(patch_embed.image_size),
        "patch_size": int(patch_embed.patch_size),
        "tokens": int(patch_embed.num_patches + 1),
        "num_classes": int(model.head.out_features),
    }


def verify_parameters(model: nn.Module, expected_params: int) -> int:
    """Raise when the model parameter count differs from the recorded count."""
    actual = int(sum(p.numel() for p in model.parameters()))
    if int(expected_params) != actual:
        raise ProvenanceMismatchError(
            f"checkpoint records {expected_params} parameters but the rebuilt model has {actual}."
        )
    return actual


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_model_matches_provenance(model: nn.Module, provenance: Mapping) -> Dict[str, object]:
    """Check a built model against a provenance record and return its summary."""
    if not isinstance(provenance, Mapping) or not isinstance(provenance.get("model"), Mapping):
        raise ProvenanceMismatchError("provenance has no model block.")
    record = provenance["model"]
    if "params" not in record or "input_spec" not in record:
        raise ProvenanceMismatchError("model block needs 'params' and 'input_spec'.")

    summary = model_summary(model)
    recorded_family = record.get("family")
    if recorded_family is None:
        raise ProvenanceMismatchError("model block has no family.")
    if recorded_family != summary["family"]:
        raise ProvenanceMismatchError(
            f"provenance records family {recorded_family!r} but the rebuilt model is "
            f"{summary['family']!r}."
        )
    verify_parameters(model, int(record["params"]))

    spec = get_input_spec(str(record["input_spec"]))
    spec.assert_matches(summary["image_size"], summary["patch_size"])
    if int(spec.tokens) != summary["tokens"]:
        raise ProvenanceMismatchError(
            f"spec {spec.name!r} implies {spec.tokens} tokens; model has {summary['tokens']}."
        )

    expected_classes = record.get("num_classes")
    if expected_classes is not None and int(expected_classes) != summary["num_classes"]:
        raise ProvenanceMismatchError(
            f"provenance records {expected_classes} classes; model has {summary['num_classes']}."
        )
    return summary


def load_checkpoint_with_provenance(
    checkpoint_path: Path,
    provenance: Mapping,
    device: torch.device | str = "cpu",
    strict: bool = True,
    verify_file_hash: bool = True,
    expected_family: Optional[str] = None,
    expected_scheme: Optional[str] = None,
    require_conditioning_declaration: bool = False,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Build, verify and strictly load one checkpoint.

    Checks, in order: the file hash against the record, the model parameter count,
    the input spec and token count, then the strict state-dict load.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if not isinstance(provenance, Mapping) or not isinstance(provenance.get("model"), Mapping):
        raise ProvenanceMismatchError("provenance has no model block.")
    if not isinstance(provenance["model"].get("architecture"), Mapping):
        raise ProvenanceMismatchError("provenance model block has no architecture record.")
    validate_conditioning_provenance(
        provenance,
        expected_family=expected_family,
        expected_scheme=expected_scheme,
        require_declared=require_conditioning_declaration,
    )

    record = provenance.get("checkpoint") or {}
    actual_hash = checkpoint_sha256(path)
    if verify_file_hash and record.get("sha256") and record["sha256"] != actual_hash:
        raise ProvenanceMismatchError(
            f"checkpoint SHA-256 {actual_hash[:16]}... does not match the recorded "
            f"{str(record['sha256'])[:16]}..."
        )

    model = build_from_architecture(provenance["model"]["architecture"])
    summary = assert_model_matches_provenance(model, provenance)

    state = torch.load(path, map_location=device, weights_only=False)
    state_dict = state.get("model_state_dict", state) if isinstance(state, Mapping) else state
    try:
        result = model.load_state_dict(state_dict, strict=strict)
    except RuntimeError as exc:
        raise ProvenanceMismatchError(f"state dict does not fit the recorded model: {exc}") from exc

    model.eval()
    return model, {
        "checkpoint": str(path),
        "sha256": actual_hash,
        "load_state_dict": {
            "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
        },
        "model": summary,
    }
