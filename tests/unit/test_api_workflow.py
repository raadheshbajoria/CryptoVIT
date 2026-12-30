"""P7 end-to-end workflow with real demo fixtures and a saved state dict.

No training is run and no dataset is generated. A deterministic model is built
from the config and its state dict is saved as a checkpoint in a temporary
experiment directory.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from PIL import Image

from api.main import app
from cryptovit.crypto.streams import key_fingerprint
from cryptovit.evaluation.provenance import write_provenance
from cryptovit.inference.pipeline import build_variant_model
from cryptovit.models.registry import (
    architecture_from_config,
    checkpoint_sha256,
    conditioning_record_for_family,
    model_summary,
)
from cryptovit.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_IMAGE = PROJECT_ROOT / "demo_images" / "1_safe_melanoma_test846.png"
KEY = "workflow-demo-key-2026"
WRONG_KEY = "workflow-demo-wrong-key"


def _save_checkpoint(tmp: Path, variant: str) -> None:
    cfg = load_config(overrides=["config=cifar10_96"])
    torch.manual_seed(0)
    model = build_variant_model(variant, cfg)
    ckpt_dir = tmp / "ablation" / f"variant_{variant}" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "checkpoint_epoch0001_acc0.5000.pt"
    torch.save(
        {"model_state_dict": model.state_dict()},
        ckpt,
    )
    if variant == "D":
        arch_cfg = OmegaConf.merge(
            cfg,
            OmegaConf.create(
                {
                    "model": {
                        "name": "cryptovit_research",
                        "key_contract": "required",
                        "hidden_dim": 64,
                        "key_embed_dim": 256,
                    }
                }
            ),
        )
        summary = model_summary(model)
        record = {
            "schema_version": 1,
            "checkpoint": {
                "path": str(ckpt),
                "sha256": checkpoint_sha256(ckpt),
                "bytes": ckpt.stat().st_size,
            },
            "model": {
                "name": "cryptovit_research",
                "family": summary["family"],
                "input_spec": "cifar10_96",
                "params": summary["params"],
                "image_size": summary["image_size"],
                "patch_size": summary["patch_size"],
                "tokens": summary["tokens"],
                "num_classes": summary["num_classes"],
                "architecture": architecture_from_config(arch_cfg),
                "key_conditioning": conditioning_record_for_family(summary["family"]),
            },
            "cipher": {"scheme": "v1", "scheme_evidence": "test fixture"},
            "data": {"dataset": "cifar10-encrypted"},
            "run": {"protocol": "fixed_key", "smoke": False},
            "metrics": {},
        }
        write_provenance(record, ckpt.with_name(ckpt.name + ".provenance.json"))


def test_real_encrypt_decrypt_and_classification_workflow(tmp_path):
    _save_checkpoint(tmp_path, "A")
    _save_checkpoint(tmp_path, "B")
    _save_checkpoint(tmp_path, "D")

    names = (
        "CRYPTOVIT_CONFIG",
        "CRYPTOVIT_EXPERIMENTS",
        "CRYPTOVIT_DEVICE",
        "CRYPTOVIT_PRIVACY_MODE",
    )
    old = {name: os.environ.get(name) for name in names}
    os.environ.update(
        {
            "CRYPTOVIT_CONFIG": "cifar10_96",
            "CRYPTOVIT_EXPERIMENTS": str(tmp_path),
            "CRYPTOVIT_DEVICE": "cpu",
            "CRYPTOVIT_PRIVACY_MODE": "server_encrypts",
        }
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            health = client.get("/health")
            assert health.status_code == 200
            h = health.json()
            assert h["dataset"] == "cifar10"
            assert h["image_size"] == 32
            assert h["model_input_size"] == 96
            assert h["input_spec"] == "cifar10_96"
            assert h["baseline_trained"] is True
            assert h["cryptovit_trained"] is True
            assert h["variants"]["D"]["trained"] is True
            assert h["variants"]["D"]["checkpoint"].endswith("checkpoint_epoch0001_acc0.5000.pt")

            original = Image.open(DEMO_IMAGE).convert("RGB")
            original_bytes = io.BytesIO()
            original.save(original_bytes, format="PNG")
            original_bytes = original_bytes.getvalue()
            resized = np.array(
                original.resize((32, 32), getattr(Image, "Resampling", Image).LANCZOS),
                dtype=np.uint8,
            )

            enc = client.post(
                "/encrypt?raw=true",
                files={"file": ("demo.png", original_bytes, "image/png")},
                data={"key": KEY},
            )
            assert enc.status_code == 200
            assert enc.headers["content-type"] == "image/png"
            ciphertext = enc.content
            assert Image.open(io.BytesIO(ciphertext)).size == (32, 32)

            right = client.post(
                "/decrypt",
                files={"file": ("enc.png", ciphertext, "image/png")},
                data={"key": KEY},
            )
            assert right.status_code == 200
            restored = np.array(Image.open(io.BytesIO(right.content)).convert("RGB"))
            assert np.array_equal(restored, resized)

            wrong = client.post(
                "/decrypt",
                files={"file": ("enc.png", ciphertext, "image/png")},
                data={"key": WRONG_KEY},
            )
            assert wrong.status_code == 200
            assert wrong.headers["X-CryptoViT-Integrity"] == "not-authenticated"
            wrong_arr = np.array(Image.open(io.BytesIO(wrong.content)).convert("RGB"))
            assert not np.array_equal(wrong_arr, resized)

            predicted = client.post(
                "/predict_ciphertext",
                files={"file": ("enc.png", ciphertext, "image/png")},
                data={"key": KEY},
            )
            assert predicted.status_code == 200
            data = predicted.json()
            assert data["variant"] == "D"
            assert data["trained"] is True
            assert data["dataset"] == "cifar10"
            assert data["input_spec"] == "cifar10_96"
            assert data["input_resolution"] == "96x96"
            assert data["ciphertext_resolution"] == "32x32"
            assert data["encrypted_input"] is True
            assert data["key_used"] is True
            assert data["key_fingerprint"] == key_fingerprint(KEY)
            assert data["key_binding"]["role"] == "unverified"
            assert data["key_binding"]["ciphertext_authenticated"] is False
            assert data["provenance_verified"] is True
            assert data["key_conditioning_method"] == "canonical"
            assert data["warnings"] == []
            assert len(data["logits"]) == 10
            assert all(np.isfinite(value) for value in data["logits"])
            assert len(data["top5"]) == 5
            assert 0.0 <= data["confidence"] <= 1.0
            assert "workflow-demo-key-2026" not in predicted.text
            assert hashlib.sha256(KEY.encode()).hexdigest() not in predicted.text

            alias = client.post(
                "/predict",
                files={"file": ("enc.png", ciphertext, "image/png")},
                data={"key": KEY},
            )
            assert alias.status_code == 200
            assert alias.json()["variant"] == "D"

            keyless_b = client.post(
                "/predict_ciphertext",
                files={"file": ("enc.png", ciphertext, "image/png")},
                data={"variant": "B"},
            )
            assert keyless_b.status_code == 200
            assert keyless_b.json()["variant"] == "B"
            assert keyless_b.json()["key_used"] is False
            assert keyless_b.json()["key_binding"] is None

            server_encrypted = client.post(
                "/predict",
                files={"file": ("demo.png", original_bytes, "image/png")},
                data={"key": KEY, "encrypt_first": "true"},
            )
            assert server_encrypted.status_code == 200
            assert server_encrypted.json()["key_binding"]["role"] == "correct"

            server_encrypted_b = client.post(
                "/predict",
                files={"file": ("demo.png", original_bytes, "image/png")},
                data={
                    "key": KEY,
                    "encrypt_first": "true",
                    "variant": "B",
                },
            )
            assert server_encrypted_b.status_code == 200
            assert server_encrypted_b.json()["variant"] == "B"
            assert server_encrypted_b.json()["key_used"] is False
            assert server_encrypted_b.json()["key_binding"] is None

            plain = client.post(
                "/predict_plaintext",
                files={"file": ("demo.png", original_bytes, "image/png")},
            )
            assert plain.status_code == 200
            assert plain.json()["variant"] == "A"
            assert plain.json()["trained"] is True

            compare = client.post(
                "/compare",
                files={"file": ("demo.png", original_bytes, "image/png")},
                data={"key": KEY},
            )
            assert compare.status_code == 200
            cmp = compare.json()
            assert cmp["plaintext"]["variant"] == "A"
            assert cmp["plaintext"]["trained"] is True
            assert set(cmp["encrypted"]) == {"B", "D"}
            assert cmp["encrypted"]["D"]["trained"] is True
            assert cmp["encrypted"]["D"]["key_binding"]["role"] == "correct"
            assert cmp["encrypted"]["B"]["trained"] is True
            assert cmp["encrypted"]["B"]["key_binding"] is None

            metrics = client.get("/metrics")
            assert metrics.status_code == 200
            m = metrics.json()
            assert "entropy" in m and "key_hash" in m and m["scheme"] == "v1"
            assert len(m["key_hash"]) == 16

            results = client.get("/results")
            assert results.status_code == 404
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
