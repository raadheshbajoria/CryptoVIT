from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "client_demo.py"
spec = importlib.util.spec_from_file_location("client_demo", SCRIPT)
client_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client_demo)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_send_ciphertext_posts_only_the_encrypted_image(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["body"] = req.data
        return _Resp(json.dumps({"class_name": "x", "confidence": 0.9, "top5": []}).encode())

    monkeypatch.setattr(client_demo.urllib.request, "urlopen", fake_urlopen)
    enc = np.full((28, 28, 3), 7, dtype=np.uint8)
    out = client_demo.send_ciphertext("http://server:8000/", enc, "D")
    assert out["class_name"] == "x"
    assert seen["url"] == "http://server:8000/predict_ciphertext"
    assert b'name="file"' in seen["body"] and b'name="variant"' in seen["body"]
    assert b"key" not in seen["body"]


def test_save_views(tmp_path):
    img = np.zeros((28, 28, 3), dtype=np.uint8)
    out = tmp_path / "views.png"
    client_demo.save_views(out, img, img, {"class_name": "skin: melanoma", "confidence": 0.5})
    assert Image.open(out).size[0] > 2 * 28 * 8
