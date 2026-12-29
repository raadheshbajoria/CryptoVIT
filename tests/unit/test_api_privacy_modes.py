"""P7 privacy modes: ciphertext_only (default) and explicit server_encrypts."""

from __future__ import annotations

import io
import os
from contextlib import contextmanager

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api.main import _requested_privacy_mode, app
from cryptovit.inference.pipeline import ClassifierService
from cryptovit.utils import load_config

KEY = "privacy-mode-test-key"


def _png(seed: int = 0, size: int = 28) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _files(data: bytes):
    return {"file": ("img.png", data, "image/png")}


@contextmanager
def _api_client(tmp_path, mode: str = "ciphertext_only", config: str = "dermamnist"):
    names = (
        "CRYPTOVIT_CONFIG",
        "CRYPTOVIT_EXPERIMENTS",
        "CRYPTOVIT_DEVICE",
        "CRYPTOVIT_PRIVACY_MODE",
    )
    old = {name: os.environ.get(name) for name in names}
    os.environ.update(
        {
            "CRYPTOVIT_CONFIG": config,
            "CRYPTOVIT_EXPERIMENTS": str(tmp_path),
            "CRYPTOVIT_DEVICE": "cpu",
            "CRYPTOVIT_PRIVACY_MODE": mode,
        }
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _ciphertext(plain: bytes, key: str = KEY) -> bytes:
    from cryptovit.encryption import encrypt

    arr = np.array(Image.open(io.BytesIO(plain)).convert("RGB"), dtype=np.uint8)
    enc, _ = encrypt(arr, key, 50, scheme="v1")
    buf = io.BytesIO()
    Image.fromarray(enc).save(buf, format="PNG")
    return buf.getvalue()


def test_default_privacy_mode_is_ciphertext_only(tmp_path):
    with _api_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["privacy_mode"] == "ciphertext_only"


def test_ciphertext_only_refuses_server_side_encryption(tmp_path):
    with _api_client(tmp_path, mode="ciphertext_only") as client:
        response = client.post(
            "/predict",
            files=_files(_png()),
            data={"key": KEY, "encrypt_first": "true"},
        )
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "ciphertext_only" in detail
        assert "Traceback" not in response.text


def test_ciphertext_only_accepts_ciphertext_without_encrypting_on_server(tmp_path):
    plain = _png(1)
    enc = _ciphertext(plain)
    with _api_client(tmp_path, mode="ciphertext_only") as client:
        resp = client.post(
            "/predict_ciphertext",
            files=_files(enc),
            data={"key": KEY},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["variant"] == "D"
        assert data["privacy_mode"] == "ciphertext_only"
        assert data["key_used"] is True
        assert data["key_binding"]["role"] == "unverified"
        assert data["key_binding"]["ciphertext_authenticated"] is False

        alias = client.post(
            "/predict",
            files=_files(enc),
            data={"key": KEY},
        )
        assert alias.status_code == 200
        assert alias.json()["variant"] == "D"
        assert alias.json()["privacy_mode"] == "ciphertext_only"


def test_server_encrypts_mode_works_only_when_selected(tmp_path):
    with _api_client(tmp_path, mode="server_encrypts") as client:
        health = client.get("/health").json()
        assert health["privacy_mode"] == "server_encrypts"
        response = client.post(
            "/predict",
            files=_files(_png(2)),
            data={"key": KEY, "encrypt_first": "true"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["variant"] == "D"
        assert data["key_binding"]["role"] == "correct"
        assert data["key_binding"]["trusted_metadata_supplied"] is True
        assert data["key_binding"]["ciphertext_authenticated"] is False


def test_missing_or_blank_key_is_rejected_for_variant_d(tmp_path):
    enc = _ciphertext(_png(3))
    with _api_client(tmp_path) as client:
        missing = client.post("/predict_ciphertext", files=_files(enc))
        assert missing.status_code == 400
        assert "no fallback" in missing.json()["detail"]

        blank = client.post("/predict_ciphertext", files=_files(enc), data={"key": "   "})
        assert blank.status_code == 400
        assert "empty" in blank.json()["detail"].lower()

    with _api_client(tmp_path, mode="server_encrypts") as client:
        blank = client.post(
            "/predict",
            files=_files(_png(4)),
            data={"key": "   ", "encrypt_first": "true"},
        )
        assert blank.status_code == 400


def test_invalid_privacy_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("CRYPTOVIT_PRIVACY_MODE", "invented_mode")
    try:
        _requested_privacy_mode()
    except RuntimeError as exc:
        assert "CRYPTOVIT_PRIVACY_MODE" in str(exc)
    else:
        raise AssertionError("invalid privacy mode did not raise")

    cfg = load_config(overrides=["config=dermamnist"])
    try:
        ClassifierService(
            cfg,
            torch.device("cpu"),
            "./unused",
            KEY,
            privacy_mode="invented_mode",
        )
    except ValueError as exc:
        assert "privacy_mode" in str(exc)
    else:
        raise AssertionError("service accepted an invalid privacy mode")
