"""Unified CryptoViT API (P7).

One inference service, explicit privacy mode, and one route contract for the
unified branch. Endpoints never substitute a key, model or encryption scheme.
Expected client errors return 4xx; unexpected failures return a generic 500
without a traceback. The raw key and the full SHA-256 of a key are never
logged or returned; responses carry at most the established 16-hex fingerprint.

Privacy modes (``CRYPTOVIT_PRIVACY_MODE``)
------------------------------------------
``ciphertext_only`` (default)
    Classification routes do not encrypt on the server. ``/predict`` and
    ``/predict_ciphertext`` accept ciphertext. Key-conditioned variant D still
    needs the request key for key conditioning (never the training key).
``server_encrypts``
    ``/predict`` with ``encrypt_first=true`` encrypts the upload on the server
    before classification. It must be selected explicitly.

The standalone ``/encrypt`` utility and ``/compare`` are explicit operations
and report that they encrypt server-side.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from PIL import Image

from cryptovit.crypto import decrypt_image as facade_decrypt_image
from cryptovit.crypto import (
    describe_schemes,
    get_scheme,
    scheme_ids,
)
from cryptovit.crypto import encrypt_image as facade_encrypt_image
from cryptovit.crypto.errors import CryptoFacadeError
from cryptovit.crypto.streams import key_fingerprint as stream_key_fingerprint
from cryptovit.evaluation.security_metrics import compute_all_security_metrics
from cryptovit.inference.pipeline import (
    LEGACY_VARIANT,
    PRIVACY_MODES,
    ClassifierService,
    PrivacyModeError,
    VariantError,
    VariantUnavailableError,
    read_results,
)
from cryptovit.models.key_conditioning import (
    KeyConditioningError,
    normalize_key_fingerprint,
)
from cryptovit.utils.config import get_device, load_config
from cryptovit.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_cfg = None
_device = None
_service: Optional[ClassifierService] = None
_ablation_dir: Optional[Path] = None
_last_metrics: Dict[str, Any] = {}
_privacy_mode: str = "ciphertext_only"

# Training-time normalisation key for the demo checkpoints. It is never a
# request default and is never returned or logged by the API.
ENCRYPTION_KEY = "CryptoViT_Research_Key_2025"

MAX_UPLOAD_BYTES = int(os.environ.get("CRYPTOVIT_MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(os.environ.get("CRYPTOVIT_MAX_IMAGE_PIXELS", 1_048_576))
MAX_IMAGE_SIDE = int(os.environ.get("CRYPTOVIT_MAX_IMAGE_SIDE", 2048))


def _config_overrides() -> list:
    overrides = []
    for name in os.environ.get("CRYPTOVIT_CONFIG", "").split(","):
        if name.strip():
            overrides.append(f"config={name.strip()}")
    if os.environ.get("CRYPTOVIT_EXPERIMENTS"):
        overrides.append(f"paths.experiments_dir={os.environ['CRYPTOVIT_EXPERIMENTS']}")
    if os.environ.get("CRYPTOVIT_DEVICE"):
        overrides.append(f"hardware.device={os.environ['CRYPTOVIT_DEVICE']}")
    return overrides


def _requested_privacy_mode() -> str:
    raw = os.environ.get("CRYPTOVIT_PRIVACY_MODE", "ciphertext_only").strip().lower()
    if raw not in PRIVACY_MODES:
        raise RuntimeError(
            f"CRYPTOVIT_PRIVACY_MODE must be one of {list(PRIVACY_MODES)}; got {raw!r}"
        )
    return raw


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cfg, _device, _service, _ablation_dir, _privacy_mode, _last_metrics

    _privacy_mode = _requested_privacy_mode()
    _cfg = load_config(overrides=_config_overrides() or None)
    setup_logging(level=_cfg.logging.level)
    _device = get_device(_cfg)
    logger.info(
        "CryptoViT API starting up on device: %s (privacy_mode=%s)",
        _device,
        _privacy_mode,
    )

    _ablation_dir = PROJECT_ROOT / _cfg.paths.experiments_dir / "ablation"
    _last_metrics = {}
    _service = ClassifierService(
        _cfg,
        _device,
        _ablation_dir,
        ENCRYPTION_KEY,
        preferred_variant=os.environ.get("CRYPTOVIT_VARIANT", "D").upper(),
        privacy_mode=_privacy_mode,
    )
    _service.load()
    yield


app = FastAPI(
    title="CryptoViT API",
    description=(
        "Privacy-preserving image classification via chaos-assisted encryption "
        "and Vision Transformer (CryptoViT). Research prototype; not for clinical use."
    ),
    version="0.3.0",
    lifespan=lifespan,
)


def _message(exc: BaseException) -> str:
    if exc.args:
        return str(exc.args[0])
    return str(exc)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_request: Request, exc: RequestValidationError):
    parts = []
    for item in exc.errors()[:6]:
        loc = ".".join(str(part) for part in item.get("loc", ()) if part != "body")
        msg = item.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request: " + "; ".join(parts)},
    )


@app.exception_handler(Exception)
async def _unhandled_error_handler(_request: Request, exc: Exception):
    logger.error("Unhandled API error (%s)", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _require_service() -> ClassifierService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Service not initialised.")
    return _service


def _require_key(key: Optional[str], label: str = "Encryption key") -> str:
    if key is None or not isinstance(key, str) or not key.strip():
        raise HTTPException(
            status_code=400,
            detail=f"{label} must not be empty or whitespace-only.",
        )
    return key


def _resolve_scheme(scheme: Optional[str], service_scheme: str):
    if scheme is None:
        name = service_scheme
    else:
        if not isinstance(scheme, str) or not scheme.strip():
            raise HTTPException(
                status_code=400,
                detail="Encryption scheme must not be empty or whitespace-only.",
            )
        name = scheme.strip()
    try:
        spec = get_scheme(name)
    except CryptoFacadeError as exc:
        raise HTTPException(status_code=400, detail=_message(exc)) from None
    return name, spec


def _resize_to(pil: Image.Image, size: int) -> np.ndarray:
    if pil.size != (size, size):
        resampling = getattr(Image, "Resampling", Image)
        pil = pil.resize((size, size), resampling.LANCZOS)
    return np.array(pil.convert("RGB"), dtype=np.uint8)


def _png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


async def _read_supported_image(file: UploadFile) -> Image.Image:
    """Read a bounded PNG/JPEG and validate it before pixel decoding."""
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Image upload is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image upload exceeds the configured size limit.",
        )
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            if probe.format not in ("PNG", "JPEG"):
                raise HTTPException(
                    status_code=415,
                    detail="Only PNG and JPEG images are supported.",
                )
            if getattr(probe, "n_frames", 1) != 1:
                raise HTTPException(
                    status_code=415,
                    detail="Animated or multi-frame images are not supported.",
                )
            if (
                probe.width < 1
                or probe.height < 1
                or probe.width > MAX_IMAGE_SIDE
                or probe.height > MAX_IMAGE_SIDE
                or probe.width * probe.height > MAX_IMAGE_PIXELS
            ):
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the configured limit.",
                )
            if probe.mode not in ("L", "RGB", "RGBA"):
                raise HTTPException(
                    status_code=415,
                    detail="Image must use grayscale, RGB, or RGBA channels.",
                )
            probe.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            return image.convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:
        logger.info("Rejected malformed image upload (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=400,
            detail="Image file is malformed or unsupported.",
        ) from None


def _scheme_input_geometry(spec) -> tuple[Optional[int], Optional[int], Optional[int]]:
    exact = spec.input_spec.exact_shape
    if exact is None:
        return None, None, None
    height = int(exact[0])
    width = int(exact[1]) if len(exact) > 1 else height
    channels = int(exact[2]) if len(exact) > 2 else int(spec.input_spec.channels)
    return height, width, channels


def _require_exact_geometry(pil: Image.Image, spec, scheme: str) -> None:
    height, width, channels = _scheme_input_geometry(spec)
    if height is None:
        return
    if pil.width != width or pil.height != height or channels != 3:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Scheme {scheme!r} requires a {width}x{height}x{channels} image; "
                f"got {pil.width}x{pil.height}. This scheme never resizes the input."
            ),
        )


def _parse_expected_fingerprint(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    try:
        return normalize_key_fingerprint(value, "expected_key_fingerprint")
    except KeyConditioningError as exc:
        raise HTTPException(status_code=400, detail=_message(exc)) from None


def _parse_training_fingerprints(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        raise HTTPException(
            status_code=400,
            detail=(
                "training_key_fingerprints must contain at least one 16-hex "
                "fingerprint when supplied."
            ),
        )
    parsed = []
    for part in parts:
        try:
            parsed.append(normalize_key_fingerprint(part, "training_key_fingerprint"))
        except KeyConditioningError as exc:
            raise HTTPException(status_code=400, detail=_message(exc)) from None
    return parsed


def _safe_call(exc: Exception) -> HTTPException:
    if isinstance(exc, VariantUnavailableError):
        return HTTPException(status_code=503, detail=_message(exc))
    if isinstance(
        exc,
        (
            PrivacyModeError,
            VariantError,
            KeyConditioningError,
            CryptoFacadeError,
            ValueError,
            TypeError,
        ),
    ):
        return HTTPException(status_code=400, detail=_message(exc))
    return HTTPException(status_code=500, detail="Internal server error.")


# ---------------------------------------------------------------------------
# Information routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    svc = _require_service()
    status = svc.status()
    return {
        "status": "ok",
        "device": str(_device),
        "dataset": _cfg.dataset.name,
        "class_names": svc.class_names,
        "image_size": svc.native_size,
        "model_input_size": svc.model_input_size,
        "input_spec": svc.input_spec_name,
        "encryption_scheme": svc.scheme,
        "privacy_mode": svc.privacy_mode,
        "available_schemes": sorted(scheme_ids()),
        "baseline_loaded": status["A"]["loaded"],
        "baseline_trained": status["A"]["trained"],
        "cryptovit_loaded": status["D"]["loaded"],
        "cryptovit_trained": status["D"]["trained"],
        "variants": status,
        "disclaimer": "Research prototype. Not a medical device; not for clinical use.",
    }


def _model_provenance_summary(record: Optional[dict]) -> Optional[dict]:
    if not record:
        return None
    model = record.get("model") or {}
    cipher = record.get("cipher") or {}
    run = record.get("run") or {}
    checkpoint = record.get("checkpoint") or {}
    return {
        "input_spec": model.get("input_spec"),
        "family": model.get("family"),
        "params": model.get("params"),
        "tokens": model.get("tokens"),
        "cipher_scheme": cipher.get("scheme"),
        "key_policy": cipher.get("key_policy"),
        "key_fingerprints": cipher.get("key_fingerprints", []),
        "protocol": run.get("protocol"),
        "checkpoint_sha256": checkpoint.get("sha256"),
        "warnings": record.get("warnings", []),
    }


@app.get("/model_info")
async def model_info():
    svc = _require_service()
    status = svc.status()
    variants: Dict[str, Dict[str, Any]] = {}
    for name, entry in status.items():
        info: Dict[str, Any] = {"variant": name, **entry}
        model = svc.models.get(name)
        if model is not None:
            info["parameters"] = int(sum(p.numel() for p in model.parameters()))
            try:
                from cryptovit.models.registry import model_summary

                summary = model_summary(model)
                info["family"] = summary["family"]
                info["image_size"] = summary["image_size"]
                info["patch_size"] = summary["patch_size"]
                info["tokens"] = summary["tokens"]
                info["num_classes"] = summary["num_classes"]
            except Exception:
                pass
            info["key_contract"] = getattr(model, "key_contract", None)
        info["provenance_verified"] = svc.provenance.get(name) is not None
        info["provenance"] = _model_provenance_summary(svc.provenance.get(name))
        variants[name] = info

    def _legacy(name: str) -> Dict[str, Any]:
        entry = variants.get(name, {})
        if not entry.get("loaded"):
            return {
                "variant": name,
                "status": "not_loaded",
                "trained": False,
                "checkpoint": None,
            }
        return {
            "variant": name,
            "status": "trained" if entry.get("trained") else "untrained",
            "trained": bool(entry.get("trained")),
            "parameters": entry.get("parameters"),
            "checkpoint": entry.get("checkpoint"),
        }

    return {
        "dataset": _cfg.dataset.name,
        "class_names": svc.class_names,
        "image_size": svc.native_size,
        "model_input_size": svc.model_input_size,
        "input_spec": svc.input_spec_name,
        "encryption_scheme": svc.scheme,
        "privacy_mode": svc.privacy_mode,
        "variants": variants,
        "available_models": [name for name, entry in status.items() if entry["loaded"]],
        "baseline_vit": _legacy("A"),
        "cryptovit": _legacy("D"),
    }


@app.get("/schemes")
async def schemes():
    svc = _require_service()
    items = []
    for info in describe_schemes():
        spec = info.input_spec
        items.append(
            {
                "scheme": info.scheme,
                "family": info.family,
                "description": info.description,
                "available": info.available,
                "deterministic": info.deterministic,
                "requires_nonce": info.requires_nonce,
                "unavailable_reason": info.unavailable_reason,
                "algorithm": dict(info.algorithm),
                "input_spec": {
                    "description": spec.description,
                    "dtype": spec.dtype,
                    "allowed_ndim": list(spec.allowed_ndim),
                    "channels": spec.channels,
                    "divisible_by": spec.divisible_by,
                    "exact_shape": list(spec.exact_shape) if spec.exact_shape else None,
                },
            }
        )
    return {
        "service_scheme": svc.scheme,
        "schemes": items,
        "available": sorted({item["scheme"] for item in items if item["available"]}),
        "pattern_families": ["block<N>"],
        "note": (
            "Select a scheme explicitly with the 'scheme' form field. The service "
            "never infers or substitutes a scheme."
        ),
    }


def _provenance_index() -> Dict[str, List[Dict[str, Any]]]:
    from cryptovit.evaluation.provenance import read_provenance

    root = PROJECT_ROOT / "provenance"
    index: Dict[str, List[Dict[str, Any]]] = {}
    if not root.is_dir():
        return index
    for sidecar in sorted(root.glob("*/checkpoints/*.provenance.json")):
        experiment = sidecar.parents[1].name
        try:
            record = read_provenance(sidecar)
        except Exception as exc:
            logger.warning(
                "Skipping invalid provenance sidecar %s (%s)",
                sidecar.name,
                type(exc).__name__,
            )
            continue
        index.setdefault(experiment, []).append(
            {
                "sidecar": sidecar.relative_to(PROJECT_ROOT).as_posix(),
                "checkpoint_file": sidecar.name.removesuffix(".provenance.json"),
                "record": record,
            }
        )
    return index


@app.get("/experiments")
async def experiments():
    _require_service()
    index = _provenance_index()
    items = []
    for name in sorted(index):
        entries = []
        for entry in index[name]:
            record = entry["record"]
            model = record.get("model") or {}
            cipher = record.get("cipher") or {}
            run = record.get("run") or {}
            metrics = record.get("metrics") or {}
            entries.append(
                {
                    "checkpoint_file": entry["checkpoint_file"],
                    "sidecar": entry["sidecar"],
                    "model_family": model.get("family"),
                    "model_name": model.get("name"),
                    "input_spec": model.get("input_spec"),
                    "params": model.get("params"),
                    "cipher_scheme": cipher.get("scheme"),
                    "key_policy": cipher.get("key_policy"),
                    "key_fingerprints": cipher.get("key_fingerprints", []),
                    "protocol": run.get("protocol"),
                    "seed": run.get("seed"),
                    "smoke": run.get("smoke"),
                    "test_accuracy": metrics.get("test_accuracy"),
                    "test_balanced_accuracy": metrics.get("test_balanced_accuracy"),
                    "warnings": record.get("warnings", []),
                }
            )
        items.append(
            {
                "experiment": name,
                "checkpoint_count": len(entries),
                "entries": entries,
            }
        )
    return {"experiments": items}


@app.get("/experiments/{name}")
async def experiment_detail(name: str):
    _require_service()
    index = _provenance_index()
    if name not in index:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment {name!r} was not found in the provenance records.",
        )
    return {
        "experiment": name,
        "records": [
            {"sidecar": entry["sidecar"], "record": entry["record"]} for entry in index[name]
        ],
    }


# ---------------------------------------------------------------------------
# Encryption operations
# ---------------------------------------------------------------------------


@app.post("/encrypt")
async def encrypt_image(
    file: UploadFile = File(...),
    key: Optional[str] = Form(default=None),
    scheme: Optional[str] = Form(default=None),
    split_id: Optional[int] = Form(default=None),
    index: Optional[int] = Form(default=None),
    raw: bool = False,
):
    svc = _require_service()
    key = _require_key(key, "Encryption key")
    chosen, spec = _resolve_scheme(scheme, svc.scheme)
    try:
        pil = await _read_supported_image(file)
        _require_exact_geometry(pil, spec, chosen)
        if spec.input_spec.exact_shape is not None:
            img_np = np.array(pil.convert("RGB"), dtype=np.uint8)
        else:
            img_np = _resize_to(pil, svc.native_size)
        cipher = facade_encrypt_image(
            img_np,
            key,
            scheme=chosen,
            transient_steps=svc.transient_steps,
            split_id=split_id,
            index=index,
        )
        enc_np = cipher.array
        fingerprint = str(cipher.metadata["key_fingerprint"])

        def _encrypt_fn(img, k):
            result = facade_encrypt_image(
                img,
                k,
                scheme=chosen,
                transient_steps=svc.transient_steps,
                split_id=split_id,
                index=index,
            )
            return result.array, dict(result.metadata)

        metrics = compute_all_security_metrics(img_np, enc_np, key=key, encrypt_fn=_encrypt_fn)
        metrics["image_shape"] = list(img_np.shape)
        _last_metrics.clear()
        _last_metrics.update(metrics)
        _last_metrics["key_hash"] = fingerprint
        _last_metrics["scheme"] = chosen

        png = _png_bytes(enc_np)
        if raw:
            return Response(
                content=png,
                media_type="image/png",
                headers={
                    "X-Encryption-KeyHash": fingerprint,
                    "X-Encryption-Scheme": chosen,
                },
            )
        metadata = {
            "facade_version": cipher.metadata.get("facade_version"),
            "scheme": cipher.scheme,
            "scheme_family": cipher.metadata.get("scheme_family"),
            "shape": list(cipher.shape),
            "dtype": cipher.metadata.get("dtype"),
            "transient_steps": cipher.metadata.get("transient_steps"),
            "deterministic": cipher.metadata.get("deterministic"),
            "requires_nonce": cipher.metadata.get("requires_nonce"),
            "key_fingerprint": fingerprint,
            "split_id": cipher.metadata.get("split_id"),
            "index": cipher.metadata.get("index"),
        }
        return {
            "image_png_base64": base64.b64encode(png).decode("ascii"),
            "metrics": metrics,
            "image_shape": list(img_np.shape),
            "key_hash": fingerprint,
            "key_fingerprint": fingerprint,
            "scheme": chosen,
            "metadata": metadata,
        }
    except HTTPException:
        raise
    except Exception as exc:
        http_error = _safe_call(exc)
        if http_error.status_code == 500:
            logger.error("Image encryption failed (%s)", type(exc).__name__)
        raise http_error from None


@app.post("/decrypt")
async def decrypt_image(
    file: UploadFile = File(...),
    key: Optional[str] = Form(default=None),
    scheme: Optional[str] = Form(default=None),
    split_id: Optional[int] = Form(default=None),
    index: Optional[int] = Form(default=None),
):
    svc = _require_service()
    key = _require_key(key, "Decryption key")
    chosen, _spec = _resolve_scheme(scheme, svc.scheme)
    try:
        pil = await _read_supported_image(file)
        enc_np = np.array(pil.convert("RGB"), dtype=np.uint8)
        restored_np = facade_decrypt_image(
            enc_np,
            key,
            scheme=chosen,
            transient_steps=svc.transient_steps,
            split_id=split_id,
            index=index,
        )
        return Response(
            content=_png_bytes(restored_np),
            media_type="image/png",
            headers={
                "X-Encryption-Scheme": chosen,
                "X-CryptoViT-Integrity": "not-authenticated",
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        http_error = _safe_call(exc)
        if http_error.status_code == 500:
            logger.error("Image decryption failed (%s)", type(exc).__name__)
        raise http_error from None


# ---------------------------------------------------------------------------
# Classification operations
# ---------------------------------------------------------------------------


@app.post("/predict_plaintext")
async def predict_plaintext(file: UploadFile = File(...)):
    svc = _require_service()
    if "A" not in svc.models:
        raise HTTPException(
            status_code=503,
            detail="Plaintext model variant A is not loaded (missing checkpoint or failed load).",
        )
    try:
        pil = await _read_supported_image(file)
        img_np = _resize_to(pil, svc.native_size)
        result = svc.predict_plaintext(img_np)
        result["input_resolution"] = f"{svc.model_input_size}x{svc.model_input_size}"
        return result
    except HTTPException:
        raise
    except Exception as exc:
        http_error = _safe_call(exc)
        if http_error.status_code == 500:
            logger.error("Plaintext prediction failed (%s)", type(exc).__name__)
        raise http_error from None


async def _ciphertext_prediction(
    file: UploadFile,
    key: Optional[str],
    variant: Optional[str],
    expected_key_fingerprint: Optional[str],
    allow_key_mismatch: bool,
    training_key_fingerprints: Optional[str],
    encrypt_first: bool = False,
    split_id: Optional[int] = None,
    index: Optional[int] = None,
):
    svc = _require_service()
    expected_fp = _parse_expected_fingerprint(expected_key_fingerprint)
    training_fps = _parse_training_fingerprints(training_key_fingerprints)

    if key is not None and (not isinstance(key, str) or not key.strip()):
        raise HTTPException(
            status_code=400,
            detail="Encryption key must not be empty or whitespace-only.",
        )
    key_present = key is not None and isinstance(key, str) and bool(key.strip())

    if encrypt_first:
        if svc.privacy_mode != "server_encrypts":
            raise HTTPException(
                status_code=400,
                detail=(
                    "Server-side encryption is disabled (privacy_mode='ciphertext_only'). "
                    "Send ciphertext to /predict_ciphertext, or select "
                    "privacy_mode='server_encrypts' explicitly."
                ),
            )
        if not key_present:
            raise HTTPException(
                status_code=400,
                detail="Encryption key must not be empty or whitespace-only.",
            )

    try:
        resolved = svc.resolve_variant(variant)
    except Exception as exc:
        http_error = _safe_call(exc)
        raise http_error from None

    key_conditioned = resolved in ("D", LEGACY_VARIANT)
    if key_conditioned and not key_present:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Variant {resolved} requires an actual encryption key; no fallback to the "
                "training key or to keyless inference is allowed."
            ),
        )
    if expected_fp is not None and not key_conditioned:
        raise HTTPException(
            status_code=400,
            detail=(
                "expected_key_fingerprint requires a key-conditioned variant and an "
                f"actual key; variant {resolved} is not key-conditioned."
            ),
        )
    if expected_fp is not None and key_present and not allow_key_mismatch:
        actual_fp = stream_key_fingerprint(key)
        if actual_fp != expected_fp:
            raise HTTPException(
                status_code=400,
                detail=(
                    "key fingerprint does not match the expected ciphertext key "
                    f"fingerprint ({actual_fp} != {expected_fp}); set "
                    "allow_key_mismatch=true only for an explicit wrong/unseen-key "
                    "experiment"
                ),
            )

    try:
        pil = await _read_supported_image(file)
        if encrypt_first:
            spec = get_scheme(svc.scheme)
            _require_exact_geometry(pil, spec, svc.scheme)
            if spec.input_spec.exact_shape is not None:
                img_np = np.array(pil.convert("RGB"), dtype=np.uint8)
            else:
                img_np = _resize_to(pil, svc.native_size)
            result = svc.predict_encrypted(
                img_np,
                key,
                variant=resolved,
                encrypt_first=True,
                expected_key_fingerprint=expected_fp,
                allow_key_mismatch=allow_key_mismatch,
                training_key_fingerprints=training_fps,
                split_id=split_id,
                index=index,
            )
            encrypted_size = svc.expected_ciphertext_size()
            result["ciphertext_resolution"] = f"{encrypted_size}x{encrypted_size}"
        else:
            expected_size = svc.expected_ciphertext_size()
            if pil.size != (expected_size, expected_size):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Ciphertext must be {expected_size}x{expected_size} for "
                        f"scheme {svc.scheme!r}; got {pil.width}x{pil.height}. "
                        "Ciphertext is never resized server-side."
                    ),
                )
            img_np = np.array(pil.convert("RGB"), dtype=np.uint8)
            result = svc.predict_encrypted(
                img_np,
                key if key_present else None,
                variant=resolved,
                encrypt_first=False,
                expected_key_fingerprint=expected_fp,
                allow_key_mismatch=allow_key_mismatch,
                training_key_fingerprints=training_fps,
            )
            result["ciphertext_resolution"] = f"{expected_size}x{expected_size}"
        result["input_resolution"] = f"{svc.model_input_size}x{svc.model_input_size}"
        return result
    except HTTPException:
        raise
    except Exception as exc:
        http_error = _safe_call(exc)
        if http_error.status_code == 500:
            logger.error("Encrypted prediction failed (%s)", type(exc).__name__)
        raise http_error from None


@app.post("/predict_ciphertext")
async def predict_ciphertext(
    file: UploadFile = File(...),
    key: Optional[str] = Form(default=None),
    variant: Optional[str] = Form(default=None),
    expected_key_fingerprint: Optional[str] = Form(default=None),
    allow_key_mismatch: bool = Form(default=False),
    training_key_fingerprints: Optional[str] = Form(default=None),
):
    """Classify a client-encrypted image. No key is used to encrypt on the server."""
    return await _ciphertext_prediction(
        file,
        key,
        variant,
        expected_key_fingerprint,
        allow_key_mismatch,
        training_key_fingerprints,
        encrypt_first=False,
    )


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    key: Optional[str] = Form(default=None),
    encrypt_first: bool = Form(default=False),
    variant: Optional[str] = Form(default=None),
    expected_key_fingerprint: Optional[str] = Form(default=None),
    allow_key_mismatch: bool = Form(default=False),
    training_key_fingerprints: Optional[str] = Form(default=None),
    split_id: Optional[int] = Form(default=None),
    index: Optional[int] = Form(default=None),
):
    """Compatibility alias. ``encrypt_first`` defaults to false (ciphertext input)."""
    return await _ciphertext_prediction(
        file,
        key,
        variant,
        expected_key_fingerprint,
        allow_key_mismatch,
        training_key_fingerprints,
        encrypt_first=encrypt_first,
        split_id=split_id,
        index=index,
    )


@app.post("/compare")
async def compare_variants(
    file: UploadFile = File(...),
    key: Optional[str] = Form(default=None),
    scheme: Optional[str] = Form(default=None),
    split_id: Optional[int] = Form(default=None),
    index: Optional[int] = Form(default=None),
):
    svc = _require_service()
    key = _require_key(key, "Encryption key")
    if scheme is not None:
        if not isinstance(scheme, str) or not scheme.strip():
            raise HTTPException(
                status_code=400,
                detail="Encryption scheme must not be empty or whitespace-only.",
            )
        if scheme.strip() != svc.scheme:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"scheme {scheme.strip()!r} does not match the service/model "
                    f"scheme {svc.scheme!r}; a comparison cannot mix schemes."
                ),
            )
    try:
        pil = await _read_supported_image(file)
        spec = get_scheme(svc.scheme)
        _require_exact_geometry(pil, spec, svc.scheme)
        if spec.input_spec.exact_shape is not None:
            img_np = np.array(pil.convert("RGB"), dtype=np.uint8)
        else:
            img_np = _resize_to(pil, svc.native_size)
        result = svc.compare(img_np, key, split_id=split_id, index=index)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        http_error = _safe_call(exc)
        if http_error.status_code == 500:
            logger.error("Variant comparison failed (%s)", type(exc).__name__)
        raise http_error from None


# ---------------------------------------------------------------------------
# Results and operation metrics
# ---------------------------------------------------------------------------


@app.get("/results")
async def get_results():
    _require_service()
    results = read_results(_ablation_dir)
    if not results:
        raise HTTPException(
            status_code=404,
            detail="No trained-variant results found yet.",
        )
    return json.loads(json.dumps(results, default=float))


@app.get("/metrics")
async def get_metrics():
    _require_service()
    if not _last_metrics:
        raise HTTPException(
            status_code=404,
            detail="No metrics available. Call /encrypt first.",
        )
    return json.loads(json.dumps(_last_metrics, default=float))
