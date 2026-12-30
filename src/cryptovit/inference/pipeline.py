from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from PIL import Image

from cryptovit.crypto import encrypt_image as facade_encrypt_image
from cryptovit.crypto.base import get_scheme
from cryptovit.crypto.facade import CipherText
from cryptovit.crypto.streams import key_fingerprint as stream_key_fingerprint

logger = logging.getLogger(__name__)

PRIVACY_MODES = ("ciphertext_only", "server_encrypts")


class PrivacyModeError(ValueError):
    """An operation is not allowed under the service's privacy mode."""


class VariantError(ValueError):
    """The requested model variant is unknown or not an encrypted-image model."""


class VariantUnavailableError(KeyError):
    """A known model variant is not loaded (usually a missing checkpoint)."""


VARIANT_INFO: Dict[str, Dict] = {
    "A": {"label": "Plain ViT (plaintext image)", "encrypted": False},
    "B": {"label": "Plain ViT (encrypted image)", "encrypted": True},
    "C": {"label": "CryptoPatchEmbedding (encrypted image)", "encrypted": True},
    "D": {
        "label": "CryptoViT: patch embedding + key-aware positions (encrypted image)",
        "encrypted": True,
    },
}

_UNIFORM_NOISE_STATS = {"mean": [0.5] * 3, "std": [0.2887] * 3}

_CKPT_PATTERN = re.compile(r"checkpoint_epoch(\d+)_acc([0-9.]+)\.pt$")


def build_variant_model(name: str, cfg: DictConfig) -> nn.Module:
    from cryptovit.models.cryptovit import CryptoViT
    from cryptovit.models.patch_embedding import CryptoPatchEmbedding
    from cryptovit.models.vit import VisionTransformer

    if name not in VARIANT_INFO:
        raise ValueError(f"Unknown variant '{name}'. Choose from {list(VARIANT_INFO)}.")
    m = cfg.model
    common = dict(
        image_size=m.image_size,
        patch_size=m.patch_size,
        in_channels=m.in_channels,
        num_classes=m.num_classes,
        embed_dim=m.embed_dim,
        depth=m.depth,
        num_heads=m.num_heads,
        mlp_ratio=m.mlp_ratio,
        dropout=m.dropout,
        attn_dropout=m.attn_dropout,
        drop_path_rate=m.drop_path_rate,
        pool=m.pool,
    )
    if name in ("A", "B"):
        return VisionTransformer(**common)
    if name == "C":
        return VisionTransformer(**common, patch_embedding_cls=CryptoPatchEmbedding)
    return CryptoViT(**common, hidden_dim=64, key_embed_dim=256, key_contract="required")


def find_best_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    best: Optional[Tuple[float, int, Path]] = None
    for path in Path(checkpoint_dir).glob("checkpoint_epoch*_acc*.pt"):
        match = _CKPT_PATTERN.search(path.name)
        if not match:
            continue
        key = (float(match.group(2)), int(match.group(1)), path)
        if best is None or key[:2] > best[:2]:
            best = key
    return best[2] if best else None


def read_results(ablation_dir: Path) -> List[Dict]:
    out = []
    for variant in VARIANT_INFO:
        path = Path(ablation_dir) / f"result_{variant}.json"
        if path.exists():
            data = json.loads(path.read_text())
            data["variant"] = variant
            data["label"] = VARIANT_INFO[variant]["label"]
            out.append(data)
    return out


class ClassifierService:
    def __init__(
        self,
        cfg: DictConfig,
        device: torch.device,
        ablation_dir: Path,
        train_key: str,
        preferred_variant: str = "D",
        privacy_mode: str = "ciphertext_only",
    ):
        if privacy_mode not in PRIVACY_MODES:
            raise ValueError(f"privacy_mode must be one of {PRIVACY_MODES}; got {privacy_mode!r}")
        self.cfg = cfg
        self.device = device
        self.ablation_dir = Path(ablation_dir)
        self.train_key = train_key
        self.preferred_variant = preferred_variant
        self.privacy_mode = privacy_mode
        self.scheme = cfg.encryption.get("scheme", "v1")
        self.transient_steps = int(cfg.encryption.get("transient_steps", 1000))
        self.models: Dict[str, nn.Module] = {}
        self.trained: Dict[str, bool] = {}
        self.checkpoints: Dict[str, Optional[str]] = {}
        self.provenance: Dict[str, Optional[dict]] = {}
        self.provenance_errors: Dict[str, Optional[str]] = {}
        self._encrypted_stats: Optional[Dict] = None

    def _display_path(self, path: Path) -> str:
        try:
            from cryptovit.utils.config import PROJECT_ROOT

            return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            return str(path)

    def _read_sidecar_provenance(self, ckpt: Path) -> Optional[dict]:
        """Load and verify a sidecar provenance record when one sits next to a checkpoint."""
        sidecar = ckpt.with_name(ckpt.name + ".provenance.json")
        if not sidecar.is_file():
            return None
        from cryptovit.evaluation.provenance import read_provenance
        from cryptovit.models.registry import checkpoint_sha256

        record = read_provenance(sidecar)
        recorded = (record.get("checkpoint") or {}).get("sha256")
        actual = checkpoint_sha256(ckpt)
        if recorded and recorded != actual:
            raise ValueError("checkpoint provenance SHA-256 does not match the checkpoint file")
        return record

    def load(self) -> None:
        for name in VARIANT_INFO:
            ckpt = find_best_checkpoint(self.ablation_dir / f"variant_{name}" / "checkpoints")
            if ckpt is None and name not in ("A", "D"):
                self.checkpoints[name] = None
                self.provenance[name] = None
                self.provenance_errors[name] = None
                continue
            try:
                record = None
                if ckpt is not None:
                    record = self._read_sidecar_provenance(ckpt)
                model = build_variant_model(name, self.cfg)
                if ckpt is not None:
                    state = torch.load(ckpt, map_location=self.device, weights_only=False)
                    model.load_state_dict(state["model_state_dict"])
                    logger.info("Variant %s: loaded %s", name, ckpt)
                else:
                    logger.warning(
                        "Variant %s: no checkpoint found, using an UNTRAINED model.", name
                    )
                self.models[name] = model.to(self.device).eval()
                self.trained[name] = ckpt is not None
                self.checkpoints[name] = self._display_path(ckpt) if ckpt is not None else None
                self.provenance[name] = record
                self.provenance_errors[name] = None
            except Exception as exc:
                self.checkpoints[name] = None
                self.provenance[name] = None
                self.provenance_errors[name] = f"{type(exc).__name__}: {exc}"
                logger.error("Variant %s failed to load: %s", name, exc)

    @property
    def class_names(self) -> List[str]:
        from cryptovit.datasets import get_class_names
        from cryptovit.datasets.medmix_dataset import is_medmix, medmix_domains

        domains = medmix_domains(self.cfg) if is_medmix(self.cfg.dataset.name) else None
        return get_class_names(self.cfg.dataset.name, domains)

    @property
    def native_size(self) -> int:
        from cryptovit.datasets.medmix_dataset import is_medmix
        from cryptovit.datasets.medmnist_dataset import is_medmnist

        if is_medmnist(self.cfg.dataset.name) or is_medmix(self.cfg.dataset.name):
            return int(self.cfg.dataset.get("medmnist_size", 28))
        return 32

    @property
    def input_spec_name(self) -> Optional[str]:
        if self.cfg is None:
            return None
        try:
            from cryptovit.evaluation.provenance import input_spec_for_run

            return input_spec_for_run(
                self.cfg.dataset.name,
                int(self.cfg.model.image_size),
                int(self.cfg.model.patch_size),
                int(self.cfg.model.get("in_channels", 3)),
            ).name
        except Exception:
            return f"{self.cfg.dataset.name}_{int(self.cfg.model.image_size)}"

    @property
    def model_input_size(self) -> int:
        return int(self.cfg.model.image_size) if self.cfg is not None else 0

    def expected_ciphertext_size(self) -> int:
        """Geometry of a ciphertext accepted for classification.

        Fixed-shape schemes (``cv_chaos_v3``) use their exact geometry. Other
        schemes use the dataset's native size, the size at which the training
        pipeline encrypts an image before its model transform.
        """
        spec = get_scheme(self.scheme)
        exact = spec.input_spec.exact_shape
        if exact is not None:
            if exact[0] != exact[1]:
                raise ValueError(f"scheme {self.scheme!r} has a non-square geometry {exact}")
            return int(exact[0])
        return int(self.native_size)

    def status(self) -> Dict[str, Dict]:
        return {
            name: {
                "label": info["label"],
                "encrypted_input": info["encrypted"],
                "loaded": name in self.models,
                "trained": self.trained.get(name, False),
                "checkpoint": self.checkpoints.get(name),
                "provenance_verified": self.provenance.get(name) is not None,
                "load_error": self.provenance_errors.get(name),
            }
            for name, info in VARIANT_INFO.items()
        }

    def encrypted_stats(self) -> Dict[str, List[float]]:
        if self._encrypted_stats is not None:
            return self._encrypted_stats

        key_hash = hashlib.sha256(self.train_key.encode()).hexdigest()
        cache = self.ablation_dir / "encrypted_stats.json"
        if cache.exists():
            data = json.loads(cache.read_text())
            if (
                data.get("key_hash") == key_hash
                and data.get("scheme") == self.scheme
                and data.get("transient_steps") == self.transient_steps
            ):
                self._encrypted_stats = {"mean": data["mean"], "std": data["std"]}
                return self._encrypted_stats

        stats = None
        try:
            from cryptovit.datasets.encrypted_dataset import compute_encrypted_stats
            from cryptovit.datasets.medmix_dataset import (
                is_medmix,
                load_medmix_splits,
                stats_indices,
            )
            from cryptovit.datasets.medmnist_dataset import is_medmnist, load_medmnist_splits

            if is_medmix(self.cfg.dataset.name):
                root = Path(self.cfg.paths.project_root) / self.cfg.paths.raw_dir / "medmnist"
                train_base = load_medmix_splits(
                    self.cfg, root, download=False, seed=int(self.cfg.project.seed)
                )[0]
                stats = compute_encrypted_stats(
                    train_base,
                    self.train_key,
                    stats_indices(len(train_base)),
                    transient_steps=self.transient_steps,
                    scheme=self.scheme,
                )
            elif is_medmnist(self.cfg.dataset.name):
                root = Path(self.cfg.paths.project_root) / self.cfg.paths.raw_dir / "medmnist"
                train_base = load_medmnist_splits(
                    self.cfg.dataset.name, root, size=self.native_size, download=False
                )[0]
                stats = compute_encrypted_stats(
                    train_base,
                    self.train_key,
                    range(len(train_base)),
                    transient_steps=self.transient_steps,
                    scheme=self.scheme,
                )
        except Exception as exc:
            logger.warning("Could not compute encrypted-image statistics (%s).", exc)

        if stats is None:
            logger.warning("Using uniform-noise normalisation for encrypted images.")
            stats = dict(_UNIFORM_NOISE_STATS)
        else:
            try:
                self.ablation_dir.mkdir(parents=True, exist_ok=True)
                cache.write_text(
                    json.dumps(
                        {
                            "key_hash": key_hash,
                            "scheme": self.scheme,
                            "transient_steps": self.transient_steps,
                            **stats,
                        },
                        indent=2,
                    )
                )
            except OSError as exc:
                logger.warning("Could not cache encrypted-image statistics: %s", exc)
        self._encrypted_stats = stats
        return stats

    def plaintext_stats(self) -> Dict[str, List[float]]:
        from cryptovit.datasets.cifar_dataset import _get_stats

        return _get_stats(self.cfg)

    def to_tensor(self, img_np: np.ndarray, encrypted: bool) -> torch.Tensor:
        from cryptovit.datasets.encrypted_dataset import build_encrypted_transform

        stats = self.encrypted_stats() if encrypted else self.plaintext_stats()
        transform = build_encrypted_transform(
            self.cfg.model.image_size, stats["mean"], stats["std"]
        )
        return transform(Image.fromarray(img_np)).unsqueeze(0)

    def encrypt_cipher(
        self,
        img_np: np.ndarray,
        key: str,
        *,
        scheme: Optional[str] = None,
        split_id: Optional[int] = None,
        index: Optional[int] = None,
    ) -> CipherText:
        chosen = self.scheme if scheme is None else scheme
        if chosen != self.scheme:
            raise ValueError(
                f"scheme {chosen!r} does not match the service/model scheme "
                f"{self.scheme!r}; encryption schemes are never substituted"
            )
        return facade_encrypt_image(
            img_np,
            key,
            scheme=chosen,
            transient_steps=self.transient_steps,
            split_id=split_id,
            index=index,
        )

    def encrypt_image(
        self,
        img_np: np.ndarray,
        key: str,
        *,
        split_id: Optional[int] = None,
        index: Optional[int] = None,
    ) -> np.ndarray:
        cipher = self.encrypt_cipher(img_np, key, split_id=split_id, index=index)
        return cipher.array

    def resolve_variant(self, variant: Optional[str]) -> str:
        """Resolve and validate an encrypted-image variant without silent fallback."""
        if variant is not None:
            name = str(variant).strip().upper()
            if name not in VARIANT_INFO:
                raise VariantError(
                    f"Unknown variant {variant!r}; choose from {list(VARIANT_INFO)}."
                )
            if not VARIANT_INFO[name]["encrypted"]:
                raise VariantError(
                    f"Variant {name} is not an encrypted-image model; use /predict_plaintext."
                )
            if name not in self.models:
                raise VariantUnavailableError(
                    f"Variant {name} is not loaded (missing checkpoint or failed load)."
                )
            return name
        preferred = str(getattr(self, "preferred_variant", "D")).upper()
        if preferred in VARIANT_INFO and VARIANT_INFO[preferred]["encrypted"]:
            if preferred in self.models:
                return preferred
            raise VariantUnavailableError(
                f"Preferred variant {preferred} is not loaded (missing checkpoint or failed load)."
            )
        for candidate in ("D", "C", "B"):
            if candidate in self.models:
                return candidate
        raise VariantUnavailableError("No encrypted-image model is loaded.")

    @torch.no_grad()
    def _classify(
        self,
        variant: str,
        tensor: torch.Tensor,
        key: Optional[str],
        expected_fingerprint: Optional[str] = None,
        allow_key_mismatch: bool = False,
        training_key_fingerprints: Optional[Sequence[str]] = None,
    ) -> Dict:
        if variant not in self.models:
            raise VariantUnavailableError(f"Variant {variant} is not loaded.")
        model = self.models[variant]
        tensor = tensor.to(self.device)
        key_binding: Optional[Dict] = None
        key_used = False
        supplied_fingerprint: Optional[str] = None
        if variant == "D":
            from cryptovit.models.key_conditioning import (
                KeyConditioningError,
                derive_key_conditioning,
                normalize_key_fingerprint,
            )

            if key is None or (isinstance(key, str) and not key.strip()):
                raise ValueError(
                    "Variant D requires an actual encryption key; no fallback "
                    "to the training key or to keyless inference is allowed."
                )
            supplied_fingerprint = stream_key_fingerprint(key)
            role = "unverified"
            derive_expected: Optional[str] = None
            if expected_fingerprint is not None:
                expected = normalize_key_fingerprint(
                    expected_fingerprint, "expected_key_fingerprint"
                )
                if supplied_fingerprint == expected:
                    role = "correct"
                    derive_expected = expected
                elif not allow_key_mismatch:
                    raise KeyConditioningError(
                        "key fingerprint does not match the expected ciphertext key "
                        f"fingerprint ({supplied_fingerprint} != {expected}); set "
                        "allow_key_mismatch=true only for an explicit wrong/unseen-key "
                        "experiment"
                    )
                elif training_key_fingerprints:
                    training = {
                        normalize_key_fingerprint(value, "training_key_fingerprint")
                        for value in training_key_fingerprints
                    }
                    role = "wrong" if supplied_fingerprint in training else "unseen"
                else:
                    role = "wrong_or_unseen"
            conditioning = derive_key_conditioning(
                key,
                scheme=self.scheme,
                expected_fingerprint=derive_expected,
            ).to(self.device)
            key_used = True
            key_binding = {
                "role": role,
                "supplied_key_fingerprint": supplied_fingerprint,
                "expected_ciphertext_fingerprint": expected_fingerprint,
                "trusted_metadata_supplied": expected_fingerprint is not None,
                "ciphertext_authenticated": False,
                "note": (
                    "A model forward pass cannot prove which key encrypted an arbitrary "
                    "ciphertext. Key identity comes only from trusted metadata supplied "
                    "by the caller or the server-side encryption operation."
                ),
            }
            logits = model(tensor, key_embedding=conditioning)
        else:
            if expected_fingerprint is not None:
                raise ValueError(
                    "expected_key_fingerprint requires variant D and an actual key; "
                    f"variant {variant} is not key-conditioned"
                )
            logits = model(tensor)
        if not torch.isfinite(logits).all():
            raise ValueError("Model produced non-finite logits.")
        probs = torch.softmax(logits.float(), dim=-1)[0]
        names = self.class_names
        top = probs.topk(min(5, probs.numel())).indices.tolist()
        best = top[0]
        cfg = getattr(self, "cfg", None)
        trained = self.trained.get(variant, False)
        provenance_verified = (getattr(self, "provenance", None) or {}).get(variant) is not None
        warnings: List[str] = []
        if not trained:
            warnings.append(
                f"Variant {variant} has no trained checkpoint; predictions come from an "
                "untrained model and are not research results."
            )
        elif not provenance_verified:
            warnings.append(
                f"Variant {variant} checkpoint has no verified provenance sidecar; "
                "checkpoint integrity and run metadata are not validated."
            )
        return {
            "variant": variant,
            "model": VARIANT_INFO[variant]["label"],
            "trained": trained,
            "provenance_verified": provenance_verified,
            "warnings": warnings,
            "checkpoint": getattr(self, "checkpoints", {}).get(variant),
            "dataset": cfg.dataset.name if cfg is not None else None,
            "input_spec": self.input_spec_name if hasattr(self, "cfg") else None,
            "encryption_scheme": self.scheme,
            "privacy_mode": getattr(self, "privacy_mode", "ciphertext_only"),
            "encrypted_input": bool(VARIANT_INFO[variant]["encrypted"]),
            "key_used": key_used,
            "key_fingerprint": supplied_fingerprint,
            "key_binding": key_binding,
            "class_id": best,
            "class_name": names[best] if best < len(names) else str(best),
            "confidence": float(probs[best]),
            "logits": [float(value) for value in logits.float()[0].tolist()],
            "top5": [
                {"class": names[i] if i < len(names) else str(i), "prob": float(probs[i])}
                for i in top
            ],
        }

    def predict_plaintext(self, img_np: np.ndarray) -> Dict:
        if "A" not in self.models:
            raise VariantUnavailableError(
                "Plaintext model variant A is not loaded (missing checkpoint or failed load)."
            )
        return self._classify("A", self.to_tensor(img_np, encrypted=False), None)

    def predict_encrypted(
        self,
        img_np: np.ndarray,
        key: Optional[str],
        variant: Optional[str] = None,
        encrypt_first: bool = True,
        expected_key_fingerprint: Optional[str] = None,
        *,
        allow_key_mismatch: bool = False,
        training_key_fingerprints: Optional[Sequence[str]] = None,
        split_id: Optional[int] = None,
        index: Optional[int] = None,
    ) -> Dict:
        mode = getattr(self, "privacy_mode", "ciphertext_only")
        if encrypt_first:
            if mode != "server_encrypts":
                raise PrivacyModeError(
                    "Server-side encryption is disabled (privacy_mode='ciphertext_only'). "
                    "Send ciphertext to /predict_ciphertext, or select "
                    "privacy_mode='server_encrypts' explicitly."
                )
            if key is None or not str(key).strip():
                raise ValueError("A key is needed to encrypt the image on the server.")
        resolved = self.resolve_variant(variant)
        if resolved == "D" and (key is None or not str(key).strip()):
            raise ValueError(
                "Variant D requires an actual encryption key; no fallback to the "
                "training key or to keyless inference is allowed."
            )
        if encrypt_first:
            cipher = self.encrypt_cipher(img_np, key, split_id=split_id, index=index)
            encrypted_fp = str(cipher.metadata["key_fingerprint"])
            if resolved == "D":
                if (
                    expected_key_fingerprint is not None
                    and expected_key_fingerprint != encrypted_fp
                ):
                    raise ValueError(
                        "expected_key_fingerprint contradicts the key used for the "
                        "server-side encryption operation"
                    )
                expected_key_fingerprint = encrypted_fp
            elif expected_key_fingerprint is not None:
                raise ValueError(
                    "expected_key_fingerprint requires variant D and an actual key; "
                    f"variant {resolved} is not key-conditioned"
                )
            enc = cipher.array
        else:
            enc = img_np
        return self._classify(
            resolved,
            self.to_tensor(enc, encrypted=True),
            key,
            expected_fingerprint=expected_key_fingerprint,
            allow_key_mismatch=allow_key_mismatch,
            training_key_fingerprints=training_key_fingerprints,
        )

    def compare(
        self,
        img_np: np.ndarray,
        key: str,
        *,
        split_id: Optional[int] = None,
        index: Optional[int] = None,
    ) -> Dict:
        out: Dict = {
            "plaintext": None,
            "encrypted": {},
            "warnings": [],
            "encryption_scheme": self.scheme,
            "privacy_mode": getattr(self, "privacy_mode", "ciphertext_only"),
            "server_encrypted": True,
        }
        if "A" in self.models:
            out["plaintext"] = self.predict_plaintext(img_np)
            out["warnings"].extend(f"A: {w}" for w in out["plaintext"]["warnings"])
        cipher = self.encrypt_cipher(img_np, key, split_id=split_id, index=index)
        fingerprint = str(cipher.metadata["key_fingerprint"])
        tensor = self.to_tensor(cipher.array, encrypted=True)
        for variant in ("B", "C", "D"):
            if variant in self.models:
                prediction = self._classify(
                    variant,
                    tensor,
                    key,
                    expected_fingerprint=fingerprint if variant == "D" else None,
                )
                out["encrypted"][variant] = prediction
                out["warnings"].extend(f"{variant}: {w}" for w in prediction["warnings"])
        out["key_fingerprint"] = fingerprint
        return out
