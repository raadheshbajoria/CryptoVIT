"""P7 API contract: schemas, input validation, models, schemes and errors."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api_module
from api.main import app
from cryptovit.crypto.facade import encrypt_image as facade_encrypt_image
from cryptovit.crypto.streams import key_fingerprint

KEY_A = "contract-key-A"
KEY_B = "contract-key-B"
KEY_C = "contract-key-C"


def _png(seed: int = 0, size: int = 28) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _files(data: bytes, name: str = "img.png", content_type: str = "image/png"):
    return {"file": (name, data, content_type)}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p7_schema")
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
            "CRYPTOVIT_PRIVACY_MODE": "ciphertext_only",
        }
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client, tmp
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_health_and_model_info_schema(client):
    test_client, _ = client
    health = test_client.get("/health")
    assert health.status_code == 200
    data = health.json()
    for key in (
        "status",
        "device",
        "dataset",
        "class_names",
        "image_size",
        "model_input_size",
        "input_spec",
        "encryption_scheme",
        "privacy_mode",
        "available_schemes",
        "baseline_loaded",
        "cryptovit_loaded",
        "variants",
        "disclaimer",
    ):
        assert key in data
    assert data["dataset"] == "dermamnist"
    assert data["image_size"] == 28
    assert data["model_input_size"] == 224
    assert data["input_spec"] == "medmnist_224"
    assert set(data["variants"]) == {"A", "B", "C", "D"}
    assert data["variants"]["A"]["loaded"] is True
    assert data["variants"]["A"]["trained"] is False
    assert data["variants"]["B"]["loaded"] is False
    assert "not a medical device" in data["disclaimer"].lower()

    info = test_client.get("/model_info").json()
    assert info["dataset"] == "dermamnist"
    assert set(info["variants"]) == {"A", "B", "C", "D"}
    assert "A" in info["available_models"] and "D" in info["available_models"]
    assert info["variants"]["A"]["parameters"] > 0
    assert info["variants"]["D"]["key_contract"] == "required"
    assert info["baseline_vit"]["variant"] == "A"
    assert info["baseline_vit"]["status"] == "untrained"
    assert info["cryptovit"]["variant"] == "D"


def test_schemes_route_lists_available_schemes(client):
    test_client, _ = client
    resp = test_client.get("/schemes")
    assert resp.status_code == 200
    data = resp.json()
    assert data["service_scheme"] == "v1"
    schemes = {item["scheme"]: item for item in data["schemes"]}
    for name in ("v1", "v2", "block2", "cv_chaos_v3"):
        assert name in schemes and schemes[name]["available"] is True
    assert schemes["cv_chaos_v3"]["requires_nonce"] is True
    assert schemes["cv_chaos_v3"]["input_spec"]["exact_shape"] == [96, 96, 3]
    assert schemes["block2"]["input_spec"]["divisible_by"] == 2
    assert "cv_chaos_v3" in data["available"]


def test_encrypt_json_superset_and_raw_mode(client):
    test_client, _ = client
    original = _png(5)
    resp = test_client.post("/encrypt", files=_files(original), data={"key": KEY_A})
    assert resp.status_code == 200
    payload = resp.json()
    for key in (
        "image_png_base64",
        "metrics",
        "image_shape",
        "key_hash",
        "scheme",
        "key_fingerprint",
        "metadata",
    ):
        assert key in payload
    assert payload["scheme"] == "v1"
    assert payload["image_shape"] == [28, 28, 3]
    assert "entropy" in payload["metrics"]
    assert payload["key_hash"] == payload["key_fingerprint"] == key_fingerprint(KEY_A)
    assert len(payload["key_hash"]) == 16
    full_hash = hashlib.sha256(KEY_A.encode()).hexdigest()
    assert full_hash not in resp.text
    assert KEY_A not in resp.text

    raw = test_client.post("/encrypt?raw=true", files=_files(original), data={"key": KEY_A})
    assert raw.status_code == 200
    assert raw.headers["content-type"] == "image/png"
    assert raw.headers["X-Encryption-KeyHash"] == key_fingerprint(KEY_A)
    assert base64.b64decode(payload["image_png_base64"]) == raw.content


def test_encrypt_and_decrypt_key_validation(client):
    test_client, _ = client
    original = _png(6)
    for bad in ("", "   "):
        enc = test_client.post("/encrypt", files=_files(original), data={"key": bad})
        assert enc.status_code == 400
        assert "empty" in enc.json()["detail"].lower()
        dec = test_client.post("/decrypt", files=_files(original), data={"key": bad})
        assert dec.status_code == 400
    missing_enc = test_client.post("/encrypt", files=_files(original))
    assert missing_enc.status_code == 400
    missing_dec = test_client.post("/decrypt", files=_files(original))
    assert missing_dec.status_code == 400


def test_encrypt_rejects_unknown_scheme_and_bad_geometry(client):
    test_client, _ = client
    original = _png(7)
    unknown = test_client.post(
        "/encrypt", files=_files(original), data={"key": KEY_A, "scheme": "invented"}
    )
    assert unknown.status_code == 400
    assert "unknown encryption scheme" in unknown.json()["detail"]

    blank_scheme = test_client.post(
        "/encrypt", files=_files(original), data={"key": KEY_A, "scheme": "  "}
    )
    assert blank_scheme.status_code == 400

    block8 = test_client.post(
        "/encrypt", files=_files(original), data={"key": KEY_A, "scheme": "block8"}
    )
    assert block8.status_code == 400
    assert "divisible" in block8.json()["detail"]

    v3_wrong_size = test_client.post(
        "/encrypt", files=_files(original), data={"key": KEY_A, "scheme": "cv_chaos_v3"}
    )
    assert v3_wrong_size.status_code == 400
    assert "96x96" in v3_wrong_size.json()["detail"]


def test_cv_chaos_v3_encrypt_decrypt_with_nonce(client):
    test_client, _ = client
    original = _png(8, size=96)
    missing_nonce = test_client.post(
        "/encrypt", files=_files(original), data={"key": KEY_A, "scheme": "cv_chaos_v3"}
    )
    assert missing_nonce.status_code == 400
    assert "split_id" in missing_nonce.json()["detail"]

    enc = test_client.post(
        "/encrypt",
        files=_files(original),
        data={
            "key": KEY_A,
            "scheme": "cv_chaos_v3",
            "split_id": "3",
            "index": "17",
        },
    )
    assert enc.status_code == 200
    payload = enc.json()
    assert payload["scheme"] == "cv_chaos_v3"
    assert payload["metadata"]["requires_nonce"] is True
    assert payload["metadata"]["split_id"] == 3
    assert payload["metadata"]["index"] == 17
    ciphertext = base64.b64decode(payload["image_png_base64"])

    dec = test_client.post(
        "/decrypt",
        files=_files(ciphertext, "enc.png"),
        data={
            "key": KEY_A,
            "scheme": "cv_chaos_v3",
            "split_id": "3",
            "index": "17",
        },
    )
    assert dec.status_code == 200
    restored = np.array(Image.open(io.BytesIO(dec.content)).convert("RGB"))
    assert np.array_equal(restored, np.array(Image.open(io.BytesIO(original)).convert("RGB")))

    missing = test_client.post(
        "/decrypt",
        files=_files(ciphertext, "enc.png"),
        data={"key": KEY_A, "scheme": "cv_chaos_v3"},
    )
    assert missing.status_code == 400


def test_decrypt_wrong_key_scrambles_without_authentication_claim(client):
    test_client, _ = client
    original = _png(9)
    enc = test_client.post("/encrypt", files=_files(original), data={"key": KEY_A})
    ciphertext = base64.b64decode(enc.json()["image_png_base64"])

    ok = test_client.post("/decrypt", files=_files(ciphertext), data={"key": KEY_A})
    bad = test_client.post("/decrypt", files=_files(ciphertext), data={"key": KEY_B})
    assert ok.status_code == 200 and bad.status_code == 200
    assert bad.headers["X-CryptoViT-Integrity"] == "not-authenticated"
    original_arr = np.array(Image.open(io.BytesIO(original)).convert("RGB"))
    assert np.array_equal(np.array(Image.open(io.BytesIO(ok.content)).convert("RGB")), original_arr)
    assert not np.array_equal(
        np.array(Image.open(io.BytesIO(bad.content)).convert("RGB")), original_arr
    )


def test_predict_plaintext_schema_and_variant_errors(client):
    test_client, _ = client
    resp = test_client.post("/predict_plaintext", files=_files(_png(10)))
    assert resp.status_code == 200
    data = resp.json()
    for key in (
        "variant",
        "model",
        "trained",
        "checkpoint",
        "dataset",
        "input_spec",
        "encryption_scheme",
        "privacy_mode",
        "encrypted_input",
        "key_used",
        "key_fingerprint",
        "key_binding",
        "class_id",
        "class_name",
        "confidence",
        "logits",
        "top5",
        "input_resolution",
    ):
        assert key in data
    assert data["variant"] == "A"
    assert data["encrypted_input"] is False
    assert data["key_used"] is False
    assert data["key_binding"] is None
    assert data["trained"] is False
    assert data["provenance_verified"] is False
    assert any("untrained" in item for item in data["warnings"])
    assert len(data["logits"]) == 7 and len(data["top5"]) == 5

    unknown = test_client.post(
        "/predict_ciphertext",
        files=_files(_png(11)),
        data={"variant": "Z", "key": KEY_A},
    )
    assert unknown.status_code == 400
    assert "Unknown variant" in unknown.json()["detail"]

    plaintext_variant = test_client.post(
        "/predict_ciphertext",
        files=_files(_png(12)),
        data={"variant": "A", "key": KEY_A},
    )
    assert plaintext_variant.status_code == 400

    missing_model = test_client.post(
        "/predict_ciphertext",
        files=_files(_png(13)),
        data={"variant": "B"},
    )
    assert missing_model.status_code == 503
    assert "not loaded" in missing_model.json()["detail"]


def test_ciphertext_geometry_and_malformed_image_errors(client):
    test_client, _ = client
    wrong_size = test_client.post(
        "/predict_ciphertext",
        files=_files(_png(14, size=32)),
        data={"key": KEY_A},
    )
    assert wrong_size.status_code == 400
    assert "never resized" in wrong_size.json()["detail"]

    malformed = test_client.post(
        "/predict_plaintext",
        files=_files(b"not an image", "bad.png"),
    )
    assert malformed.status_code == 400
    assert malformed.json()["detail"] == "Image file is malformed or unsupported."
    assert "Traceback" not in malformed.text

    empty = test_client.post("/predict_plaintext", files=_files(b"", "empty.png"))
    assert empty.status_code == 400

    bmp = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(bmp, format="BMP")
    unsupported = test_client.post(
        "/predict_plaintext", files=_files(bmp.getvalue(), "x.bmp", "image/bmp")
    )
    assert unsupported.status_code == 415


def test_upload_and_pixel_limits(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 16)
    too_big = test_client.post("/predict_plaintext", files=_files(b"x" * 17, "big.png"))
    assert too_big.status_code == 413
    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(api_module, "MAX_IMAGE_PIXELS", 16)
    too_many = test_client.post("/predict_plaintext", files=_files(_png(15)))
    assert too_many.status_code == 413


def test_metrics_and_results_empty_behavior(client, monkeypatch, tmp_path):
    test_client, _ = client
    monkeypatch.setattr(api_module, "_last_metrics", {})
    empty_metrics = test_client.get("/metrics")
    assert empty_metrics.status_code == 404
    assert "Call /encrypt first" in empty_metrics.json()["detail"]

    monkeypatch.setattr(api_module, "_ablation_dir", tmp_path / "ablation")
    assert test_client.get("/results").status_code == 404
    out = tmp_path / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result_A.json").write_text(
        json.dumps({"accuracy": 0.5, "balanced_accuracy": 0.4}),
        encoding="utf-8",
    )
    rows = test_client.get("/results").json()
    assert rows[0]["variant"] == "A"
    assert rows[0]["balanced_accuracy"] == 0.4
    assert "label" in rows[0]


def test_experiments_route_exposes_provenance(client):
    test_client, _ = client
    resp = test_client.get("/experiments")
    assert resp.status_code == 200
    experiments = {item["experiment"]: item for item in resp.json()["experiments"]}
    assert "cryptovit_cifar10_fixedkey_20261114" in experiments
    entry = experiments["cryptovit_cifar10_fixedkey_20261114"]["entries"][0]
    assert entry["cipher_scheme"] == "v1"
    assert entry["input_spec"] == "cifar10_96"
    assert entry["key_fingerprints"]
    assert all(len(fp) == 16 for fp in entry["key_fingerprints"])

    detail = test_client.get("/experiments/cryptovit_cifar10_fixedkey_20261114")
    assert detail.status_code == 200
    records = detail.json()["records"]
    assert records and "record" in records[0]
    anonymous = test_client.get("/experiments/not-a-real-experiment")
    assert anonymous.status_code == 404
    traversal = test_client.get("/experiments/%2E%2E")
    assert traversal.status_code in (400, 404)


def test_compare_schema_and_scheme_mismatch(client):
    test_client, _ = client
    resp = test_client.post("/compare", files=_files(_png(16)), data={"key": KEY_A})
    assert resp.status_code == 200
    data = resp.json()
    assert data["plaintext"]["variant"] == "A"
    assert set(data["encrypted"]) == {"D"}
    assert data["server_encrypted"] is True
    assert data["encryption_scheme"] == "v1"
    assert data["key_fingerprint"] == key_fingerprint(KEY_A)
    assert data["encrypted"]["D"]["key_binding"]["role"] == "correct"
    assert data["warnings"], "compare must surface warnings for untrained models"
    assert data["encrypted"]["D"]["provenance_verified"] is False

    mismatch = test_client.post(
        "/compare",
        files=_files(_png(17)),
        data={"key": KEY_A, "scheme": "block2"},
    )
    assert mismatch.status_code == 400
    assert "does not match" in mismatch.json()["detail"]
    blank = test_client.post("/compare", files=_files(_png(18)), data={"key": "  "})
    assert blank.status_code == 400


def test_predict_ciphertext_correct_wrong_unseen_semantics(client):
    test_client, _ = client
    plain = np.array(Image.open(io.BytesIO(_png(19))).convert("RGB"), dtype=np.uint8)
    cipher = facade_encrypt_image(plain, KEY_A, scheme="v1", transient_steps=50)
    buf = io.BytesIO()
    Image.fromarray(cipher.array).save(buf, format="PNG")
    ciphertext = buf.getvalue()
    fp_a = key_fingerprint(KEY_A)
    fp_b = key_fingerprint(KEY_B)

    correct = test_client.post(
        "/predict_ciphertext",
        files=_files(ciphertext),
        data={"key": KEY_A, "expected_key_fingerprint": fp_a},
    )
    assert correct.status_code == 200
    binding = correct.json()["key_binding"]
    assert binding["role"] == "correct"
    assert binding["trusted_metadata_supplied"] is True
    assert binding["ciphertext_authenticated"] is False
    assert correct.json()["key_fingerprint"] == fp_a
    assert KEY_A not in correct.text
    assert hashlib.sha256(KEY_A.encode()).hexdigest() not in correct.text

    rejected = test_client.post(
        "/predict_ciphertext",
        files=_files(ciphertext),
        data={"key": KEY_B, "expected_key_fingerprint": fp_a},
    )
    assert rejected.status_code == 400
    assert "allow_key_mismatch" in rejected.json()["detail"]

    wrong = test_client.post(
        "/predict_ciphertext",
        files=_files(ciphertext),
        data={
            "key": KEY_B,
            "expected_key_fingerprint": fp_a,
            "allow_key_mismatch": "true",
            "training_key_fingerprints": f"{fp_a},{fp_b}",
        },
    )
    assert wrong.status_code == 200
    assert wrong.json()["key_binding"]["role"] == "wrong"
    assert wrong.json()["key_binding"]["ciphertext_authenticated"] is False
    assert wrong.json()["key_fingerprint"] == fp_b

    unseen = test_client.post(
        "/predict_ciphertext",
        files=_files(ciphertext),
        data={
            "key": KEY_C,
            "expected_key_fingerprint": fp_a,
            "allow_key_mismatch": "true",
            "training_key_fingerprints": fp_a,
        },
    )
    assert unseen.status_code == 200
    assert unseen.json()["key_binding"]["role"] == "unseen"
    assert unseen.json()["key_binding"]["ciphertext_authenticated"] is False

    unverified = test_client.post(
        "/predict_ciphertext",
        files=_files(ciphertext),
        data={"key": KEY_A},
    )
    assert unverified.status_code == 200
    binding = unverified.json()["key_binding"]
    assert binding["role"] == "unverified"
    assert binding["trusted_metadata_supplied"] is False
    assert binding["ciphertext_authenticated"] is False

    bad_fp = test_client.post(
        "/predict_ciphertext",
        files=_files(ciphertext),
        data={"key": KEY_A, "expected_key_fingerprint": "not-16-hex"},
    )
    assert bad_fp.status_code == 400

    fp_on_plain_variant = test_client.post(
        "/predict_ciphertext",
        files=_files(_png(20)),
        data={"variant": "A", "expected_key_fingerprint": fp_a},
    )
    assert fp_on_plain_variant.status_code == 400


def test_unexpected_failure_returns_generic_500(client, monkeypatch):
    test_client, _ = client

    def _boom(_img):
        raise RuntimeError("secret-internal-detail-must-not-leak")

    monkeypatch.setattr(api_module._service, "predict_plaintext", _boom)
    response = test_client.post("/predict_plaintext", files=_files(_png(21)))
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret-internal-detail" not in response.text
    assert "Traceback" not in response.text


def test_unexpected_service_failure_on_ciphertext_is_generic_500(client, monkeypatch):
    test_client, _ = client

    def _boom(*_args, **_kwargs):
        raise RuntimeError("secret-internal-detail-must-not-leak")

    monkeypatch.setattr(api_module._service, "predict_encrypted", _boom)
    response = test_client.post("/predict_ciphertext", files=_files(_png(22)), data={"key": KEY_A})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret-internal-detail" not in response.text
