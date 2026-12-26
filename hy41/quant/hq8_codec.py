#!/usr/bin/env python3
"""HQ8-32M dense weight codec (reference NumPy implementation).

Format: each dense weight row is rotated in groups of 32 with the normalized
Walsh-Hadamard transform (float32), then each 32-value group is quantized to
int8 codes (range [-127, 127]) plus one fp16 scale.  The fp16 scale is chosen
from 15 candidates in [0.70, 1.05] * amax / 127 by minimizing block MSE.

Container: ``HQ8PACK1`` header + directory + per-entry planar codes and scales.
See ``docs/quantization.md`` for the full format and container layout.
"""
from __future__ import annotations

import numpy as np

MAGIC = b"HQ8PACK1"
VERSION = 1
CODEC_ID = 1
HEADER_BYTES = 64
DIR_ENTRY_BYTES = 64
ALIGN = 256
WHT_GROUP = 32
BLOCK_SIZE = 32
INV_SQRT32 = np.float32(0.17677669529663687)
SCALE_MULTS = np.array([np.float32(0.70 + 0.025 * k) for k in range(15)], dtype=np.float32)
TINY_F16 = np.float16(2.0 ** -24)


def _wht32(x: np.ndarray) -> np.ndarray:
    """Normalized 32-point Walsh-Hadamard transform over the last dimension."""
    x = np.array(x, dtype=np.float32, copy=True, order="C").reshape(-1, 32)
    n = x.shape[0]
    for s in range(5):
        bit = 1 << s
        v = x.reshape(n, 32 // (2 * bit), 2, bit)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
    x *= INV_SQRT32
    return x


def _search_quant(y: np.ndarray):
    y = y.reshape(-1, 32)
    n = y.shape[0]
    amax = np.abs(y).max(axis=1)
    best = np.full(n, np.inf, dtype=np.float32)
    out_q = np.zeros((n, 32), dtype=np.int8)
    out_d = np.zeros(n, dtype=np.float16)
    for a in SCALE_MULTS:
        t = (amax * a) / np.float32(127.0)
        t = np.maximum(t, np.float32(1e-30))
        d = t.astype(np.float16)
        d = np.where(d == 0, TINY_F16, d).astype(np.float16)
        df = d.astype(np.float32)
        qf = np.rint(y / df[:, None])
        np.clip(qf, -127.0, 127.0, out=qf)
        r = qf * df[:, None] - y
        e = np.einsum("ij,ij->i", r, r)
        m = e < best
        best[m] = e[m]
        out_q[m] = qf[m].astype(np.int8)
        out_d[m] = d[m]
    if (amax == 0.0).any():
        z = amax == 0.0
        out_q[z] = 0
        out_d[z] = np.float16(0.0)
    return out_q, out_d


def quantize_hq8_rows(w: np.ndarray):
    """Quantize float32 rows [R, C] (C % 32 == 0) -> (codes int8, scales fp16)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    if cols % WHT_GROUP != 0:
        raise ValueError(f"cols {cols} not a multiple of {WHT_GROUP}")
    nb = cols // WHT_GROUP
    y = _wht32(w.reshape(rows * nb, WHT_GROUP))
    q, d = _search_quant(y)
    return q.reshape(rows, cols), d.reshape(rows, nb)


def dequant_hq8_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Inverse transform codes/scales back to original basis (float32)."""
    rows, cols = codes.shape
    nb = cols // WHT_GROUP
    q = codes.astype(np.float32).reshape(rows * nb, WHT_GROUP)
    d = scales.astype(np.float32).reshape(rows * nb, 1)
    return _wht32(q * d).reshape(rows, cols)
