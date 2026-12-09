"""Known-plaintext attack against the block scheme.

``block<B>`` encryption is: a keyed channel order, a keyed inversion (255 - x) of some
blocks, one keyed pixel order used inside every BxB block, and a keyed shuffle of the
blocks. None of it depends on the image, so an attacker holding a few (plain, encrypted)
pairs made with the secret key can rebuild all four pieces and decrypt any other image
encrypted with that key, without ever learning the key itself.

The attack tries every pixel order and channel order (4! x 3! = 144 for B=2), and keeps
the one under which the most encrypted blocks match a plain block in every known pair.
Run against the per-pixel schemes (v1, v2), which mix values together, it finds nothing.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class RecoveredBlockKey:
    block: int
    pixel_perm: np.ndarray
    channel_perm: np.ndarray
    source_block: np.ndarray  # for every encrypted block, the plain block it came from (-1 = ?)
    flipped: np.ndarray  # whether that block was inverted

    @property
    def resolved_fraction(self) -> float:
        return float((self.source_block >= 0).mean())


def _blocks(img: np.ndarray, block: int) -> np.ndarray:
    h, w, c = img.shape
    b = img.reshape(h // block, block, w // block, block, c).transpose(0, 2, 1, 3, 4)
    return b.reshape(-1, block * block, c)


def _unblocks(blocks: np.ndarray, h: int, w: int, block: int) -> np.ndarray:
    c = blocks.shape[-1]
    grid = blocks.reshape(h // block, w // block, block, block, c)
    return grid.transpose(0, 2, 1, 3, 4).reshape(h, w, c)


def _as_rgb(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.int16)
    return a[:, :, None] if a.ndim == 2 else a


def recover_block_key(
    plains: Sequence[np.ndarray], ciphers: Sequence[np.ndarray], block: int = 2
) -> RecoveredBlockKey:
    if not plains or len(plains) != len(ciphers):
        raise ValueError("Need the same number (>= 1) of plain and encrypted images.")
    p_imgs = [_as_rgb(x) for x in plains]
    c_imgs = [_as_rgb(x) for x in ciphers]
    channels = p_imgs[0].shape[-1]
    cb = np.stack([_blocks(x, block) for x in c_imgs])  # (k, n, B*B, c)
    pb = np.stack([_blocks(x, block) for x in p_imgs])
    k, n = cb.shape[:2]
    c_flat = cb.reshape(k, n, -1)

    best = None
    for pix in itertools.permutations(range(block * block)):
        for ch in itertools.permutations(range(channels)):
            cand = pb[:, :, list(pix), :][..., list(ch)].reshape(k, n, -1)
            same = np.ones((n, n), dtype=bool)
            inv = np.ones((n, n), dtype=bool)
            for kk in range(k):
                same &= (c_flat[kk][:, None, :] == cand[kk][None, :, :]).all(-1)
                inv &= (c_flat[kk][:, None, :] == (255 - cand[kk])[None, :, :]).all(-1)
            score = int((same | inv).any(1).sum())
            if best is None or score > best[0]:
                best = (score, np.array(pix), np.array(ch), same, inv)

    _, pix, ch, same, inv = best
    source = np.full(n, -1, dtype=np.int64)
    flipped = np.zeros(n, dtype=bool)
    used = np.zeros(n, dtype=bool)
    # most constrained encrypted blocks first, preferring plain blocks not used yet
    order = np.argsort((same | inv).sum(1))
    for j in order:
        options = np.flatnonzero(same[j] | inv[j])
        if len(options) == 0:
            continue
        free = options[~used[options]]
        i = free[0] if len(free) else options[0]
        source[j] = i
        flipped[j] = not same[j, i]
        used[i] = True
    return RecoveredBlockKey(block, pix, ch, source, flipped)


def decrypt_with_recovered(key: RecoveredBlockKey, cipher: np.ndarray) -> np.ndarray:
    """Decrypt ``cipher``; blocks whose origin was not found are left black."""
    was_gray = np.asarray(cipher).ndim == 2
    c = _as_rgb(cipher)
    h, w, _ = c.shape
    cb = _blocks(c, key.block)
    out = np.zeros_like(cb)
    known = key.source_block >= 0
    vals = np.where(key.flipped[:, None, None], 255 - cb, cb)
    restored = np.empty_like(vals)
    restored[:, key.pixel_perm, :] = vals  # undo pixel order
    restored2 = np.empty_like(restored)
    restored2[..., key.channel_perm] = restored  # undo channel order
    out[key.source_block[known]] = restored2[known]
    img = _unblocks(out, h, w, key.block).astype(np.uint8)
    return img[:, :, 0] if was_gray else img


def recovery_scores(original: np.ndarray, recovered: np.ndarray) -> dict:
    o = np.asarray(original, dtype=np.float64)
    r = np.asarray(recovered, dtype=np.float64)
    mse = float(((o - r) ** 2).mean())
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))
    return {
        "exact_pixel_fraction": float((o == r).mean()),
        "mean_abs_error": float(np.abs(o - r).mean()),
        "psnr_db": psnr,
    }
