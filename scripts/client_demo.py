#!/usr/bin/env python
"""Hospital-side client: encrypt locally, send only the encrypted image to the server.

The secret key never leaves this machine. The server (api/main.py, POST /predict_ciphertext)
receives an image that looks like noise and returns the diagnosis. The script saves a
picture of what each side sees.

    python scripts/start_demo.py --block 2        # or: uvicorn api.main:app
    python scripts/client_demo.py demo_images/1_safe_melanoma_test846.png
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cryptovit.encryption import decrypt, encrypt

DEFAULT_KEY = "CryptoViT_Research_Key_2025"


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def send_ciphertext(server: str, enc: np.ndarray, variant: str | None) -> dict:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        'filename="encrypted.png"\r\nContent-Type: image/png\r\n\r\n'.encode()
        + _png_bytes(enc)
        + b"\r\n"
    ]
    if variant:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="variant"\r\n\r\n'
            f"{variant}\r\n".encode()
        )
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        server.rstrip("/") + "/predict_ciphertext",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def save_views(path: Path, plain: np.ndarray, enc: np.ndarray, result: dict) -> None:
    scale = 8
    tiles = [
        ("Hospital: original", plain),
        ("Server receives", enc),
    ]
    w = plain.shape[1] * scale
    h = plain.shape[0] * scale
    canvas = Image.new("RGB", (w * 2 + 30, h + 70), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, arr) in enumerate(tiles):
        x = 10 + i * (w + 10)
        canvas.paste(Image.fromarray(arr).resize((w, h), Image.NEAREST), (x, 25))
        draw.text((x, 5), title, fill="black")
    draw.text(
        (10, h + 35),
        f"Server's answer: {result['class_name']} ({result['confidence'] * 100:.1f}%)",
        fill="black",
    )
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path, help="28x28 image to classify")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default=DEFAULT_KEY, help="secret key (stays on this machine)")
    parser.add_argument("--scheme", default="block2")
    parser.add_argument("--variant", default=None, help="B, C or D (default: server's choice)")
    parser.add_argument("--out", type=Path, default=Path("client_demo.png"))
    args = parser.parse_args()

    plain = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    t0 = time.perf_counter()
    enc, meta = encrypt(plain, args.key, scheme=args.scheme)
    t_enc = time.perf_counter() - t0
    assert np.array_equal(decrypt(enc, args.key, meta, scheme=args.scheme), plain)

    t0 = time.perf_counter()
    result = send_ciphertext(args.server, enc, args.variant)
    t_round = time.perf_counter() - t0

    print(f"Encrypted locally in {t_enc * 1000:.1f} ms; key never sent.")
    print(f"Server round trip: {t_round * 1000:.0f} ms")
    print(f"Diagnosis: {result['class_name']}  (confidence {result['confidence'] * 100:.1f}%)")
    for item in result.get("top5", [])[1:3]:
        print(f"  next: {item['class']}  {item['prob'] * 100:.1f}%")
    save_views(args.out, plain, enc, result)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
