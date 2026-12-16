"""Write a trained ByteLM as a laconic-core ``.lcm`` file (format LCN1).

Gains are folded into the following weights, the attention scale 1/sqrt(d_head)
is folded into the query rows, then each matrix is quantised per row to int8 with
a u32 scale mantissa and a per-tensor shift. See crates/laconic-core/src/model.rs.
"""
from __future__ import annotations

import math
import struct

import numpy as np
import torch

from .model import ByteLM, VOCAB_IN, VOCAB_OUT

MAGIC = b"LCN1"


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _fnv1a64_fast(data: bytes) -> int:
    # Same hash, vectorised in chunks with numpy uint64 arithmetic would not be
    # sequential-exact, so fall back to a C-speed loop via int.from_bytes trick
    # only when available. The plain loop is fine for models of a few MB.
    return fnv1a64(data)


def quantise_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    w = w.astype(np.float64)
    s = np.abs(w).max(axis=1) / 127.0
    s[s == 0] = 1e-12
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
    # choose shift so the largest mantissa fits in 31 bits
    top = s.max()
    shift = int(min(62, max(16, math.floor(31 - math.log2(top)))))
    mant = np.round(s * (2.0 ** shift))
    assert mant.max() < 2 ** 32, "scale overflow"
    return q, mant.astype(np.uint32), shift


def _mat(buf: bytearray, w: torch.Tensor):
    q, mant, shift = quantise_rows(w.detach().cpu().double().numpy())
    rows, cols = q.shape
    buf += struct.pack("<IIB", rows, cols, shift)
    buf += mant.astype("<u4").tobytes()
    buf += q.tobytes()


@torch.no_grad()
def export(model: ByteLM, path: str) -> int:
    c = model.c
    d, H = c.d_model, c.n_head
    dh = d // H
    buf = bytearray(MAGIC)
    buf += struct.pack("<BB", 1, 0)
    buf += struct.pack("<7H", d, c.n_layer, H, c.d_ff, c.ctx, VOCAB_IN, VOCAB_OUT)
    buf += struct.pack("<I", int(round(c.rms_eps * 2 ** 32)))
    _mat(buf, model.tok)
    _mat(buf, model.pos)
    for b in model.blocks:
        wqkv = (b.wqkv * b.g1[None, :]).clone()
        wqkv[:d] /= math.sqrt(dh)
        _mat(buf, wqkv)
        _mat(buf, b.wo)
        _mat(buf, b.w1 * b.g2[None, :])
        _mat(buf, b.w2)
    _mat(buf, model.head * model.gf[None, :])
    h = fnv1a64(bytes(buf))
    buf += struct.pack("<Q", h)
    with open(path, "wb") as f:
        f.write(buf)
    return h
