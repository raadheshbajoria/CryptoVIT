"""P7 secret-leak checks: no raw key, full key hash or traceback is exposed."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

KEY = "P7-SECRET-LEAK-CHECK-Key-2026"
FULL_HASH = hashlib.sha256(KEY.encode()).hexdigest()


def _png(seed: int = 0, size: int = 28) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _files(data: bytes):
    return {"file": ("img.png", data, "image/png")}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p7_secret")
    names = (
        "CRYPTOVIT_CONFIG",
        "CRYPTOVIT_EXPERIMENTS",
        "CRYPTOVIT_DEVICE",
        "CRYPTOVIT_PRIVACY_MODE",
    )
    old = {name: os.environ.get(name) for name in names}
    os.environ.update(
        {
            "CRYPTOVIT_CONFIG": "dermamnist",
            "CRYPTOVIT_EXPERIMENTS": str(tmp),
            "CRYPTOVIT_DEVICE": "cpu",
            "CRYPTOVIT_PRIVACY_MODE": "server_encrypts",
        }
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _assert_clean(text: str) -> None:
    assert KEY not in text
    assert FULL_HASH not in text
    assert "Traceback" not in text


def test_no_key_or_full_hash_in_responses_or_logs(client, caplog):
    caplog.set_level(logging.DEBUG)

    responses = []
    responses.append(client.get("/health"))
    responses.append(client.get("/model_info"))
    responses.append(client.get("/schemes"))
    responses.append(client.get("/experiments"))

    plain = _png(1)
    enc = client.post("/encrypt", files=_files(plain), data={"key": KEY})
    responses.append(enc)
    ciphertext = base64.b64decode(enc.json()["image_png_base64"])
    responses.append(client.post("/encrypt?raw=true", files=_files(plain), data={"key": KEY}))
    responses.append(client.post("/decrypt", files=_files(ciphertext), data={"key": KEY}))
    responses.append(client.post("/predict_plaintext", files=_files(plain)))
    responses.append(
        client.post(
            "/predict",
            files=_files(plain),
            data={"key": KEY, "encrypt_first": "true"},
        )
    )
    responses.append(
        client.post(
            "/predict_ciphertext",
            files=_files(ciphertext),
            data={
                "key": KEY,
                "expected_key_fingerprint": FULL_HASH[:16],
            },
        )
    )
    responses.append(client.post("/compare", files=_files(plain), data={"key": KEY}))
    responses.append(client.get("/metrics"))

    error_responses = [
        client.post("/encrypt", files=_files(plain), data={"key": "   "}),
        client.post("/predict_ciphertext", files=_files(plain), data={"key": KEY}),
        client.post(
            "/predict_ciphertext",
            files=_files(ciphertext),
            data={"variant": "Z", "key": KEY},
        ),
        client.post("/decrypt", files=_files(b"not-an-image"), data={"key": KEY}),
    ]

    for response in responses + error_responses:
        text = response.text
        _assert_clean(text)
        # The key must also never appear in response headers.
        for value in response.headers.values():
            assert KEY not in value
            assert FULL_HASH not in value
    _assert_clean(caplog.text)

    # Only the established 16-hex fingerprint is echoed, never the full digest.
    enc_text = responses[4].text
    assert FULL_HASH[:16] in enc_text
    assert FULL_HASH not in enc_text
