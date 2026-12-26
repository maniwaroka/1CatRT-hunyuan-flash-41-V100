#!/usr/bin/env python3
"""NVFP4 expert codec for Hy4.1-flash (GGML type-40 block layout).

Per matrix: one fp32 global scale ``amax / (6 * 448)``; every 16 values share
one UE4M3 scale chosen by MSE among UE4M3 codes around ``amax / (6 * gs)``;
values use E2M1 codes.  On disk each 64-value block stores four UE4M3 scale
bytes followed by 32 packed E2M1 code bytes.

Dense 2-D matrices have shape ``[n, k]`` with ``k % 128 == 0``; the three
expert matrices gate/up/down each carry their own global scale.
"""
from __future__ import annotations

import numpy as np

E2M1 = np.array(
    [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
    np.float32,
)


def _build_ue4m3() -> np.ndarray:
    vals = np.empty(127, dtype=np.float32)
    for code in range(127):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            vals[code] = (mant / 8.0) * (2.0 ** -6)
        else:
            vals[code] = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return vals


UE4M3 = _build_ue4m3()


def ue4m3_round(x: np.ndarray) -> np.ndarray:
    """Round non-negative values to the nearest UE4M3 code (ties to even)."""
    mag = np.clip(np.nan_to_num(np.asarray(x, np.float32), nan=0.0, posinf=448.0, neginf=0.0), 0.0, 448.0)
    idx = np.searchsorted(UE4M3, mag, side="left")
    lo = np.clip(idx - 1, 0, 126)
    hi = np.clip(idx, 0, 126)
    dl = np.abs(mag - UE4M3[lo])
    dh = np.abs(UE4M3[hi] - mag)
    take_hi = (dh < dl) | ((dh == dl) & ((hi & 1) == 0))
    return np.where(take_hi, hi, lo).astype(np.uint8)


def e2m1_round(x: np.ndarray) -> np.ndarray:
    """Round float32 values to E2M1 codes (RNE, saturating)."""
    a = np.abs(x)
    c = ((a > 0.25).astype(np.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75)
         + (a > 2.5) + (a >= 3.5) + (a > 5.0)).astype(np.uint8)
    return c | np.where((x < 0) & (c > 0), 8, 0).astype(np.uint8)


def fp4q_rows(x: np.ndarray, gs: np.float32):
    """Quantize rows [rows, K] -> (packed E2M1 [rows, K/2], UE4M3 scales [rows, K/16])."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, K = x.shape
    if K % 16:
        raise ValueError(f"K {K} must be a multiple of 16")
    G = K // 16
    if rows == 0 or K == 0:
        return np.empty((rows, K // 2), np.uint8), np.empty((rows, G), np.uint8)
    gs = np.float32(gs)
    xb = x.reshape(rows, G, 16)
    amax = np.abs(xb).max(axis=-1)
    sd_lut = UE4M3 * gs
    inv_lut = np.where(sd_lut > 0, np.float32(1) / np.where(sd_lut > 0, sd_lut, 1), 0).astype(np.float32)
    c0 = ue4m3_round(amax / (np.float32(6) * gs)).astype(np.int32)
    best_err = None
    best_code = None
    for d in sorted(range(-8, 17), key=abs):
        c = np.clip(c0 + d, 0, 126)
        sd = sd_lut[c]
        inv = inv_lut[c]
        q = E2M1[e2m1_round(xb * inv[..., None])]
        e = q * sd[..., None] - xb
        err = np.einsum("ijk,ijk->ij", e, e)
        if best_err is None:
            best_err, best_code = err, c
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_code = np.where(better, c, best_code)
    inv = inv_lut[best_code]
    q = e2m1_round(xb * inv[..., None]).reshape(rows, K)
    codes = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return codes, best_code.astype(np.uint8)


def nvfp4_quantize_matrix(w: np.ndarray):
    """Return (GGML-NVFP4 block bytes, fp32 matrix scale, codes, ue4m3 scales)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    if cols % 64:
        raise ValueError(f"cols {cols} must be a multiple of 64")
    amax = float(np.abs(w).max())
    gs = np.float32(amax / (6.0 * 448.0)) if amax > 0 else np.float32(1.0)
    codes, scales = fp4q_rows(w, gs)
    return nvfp4_pack(codes, scales), gs, codes, scales


def nvfp4_pack(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack ModelOpt-style codes [rows, cols/2] + scales [rows, cols/16] to GGML blocks."""
    rows, half = codes.shape
    cols = half * 2
    nb = cols // 64
    if scales.shape != (rows, nb * 4):
        raise ValueError(f"bad scales shape {scales.shape} for {rows}x{cols}")
    c = np.ascontiguousarray(codes, dtype=np.uint8).view(np.uint32).reshape(rows, nb, 4, 2)
    lo, hi = c[..., 0], c[..., 1]
    ev = (lo & np.uint32(0x0F0F0F0F)) | ((hi & np.uint32(0x0F0F0F0F)) << np.uint32(4))
    od = ((lo >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) | (hi & np.uint32(0xF0F0F0F0))
    out = np.empty((rows, nb, 36), np.uint8)
    out[..., :4] = scales.reshape(rows, nb, 4)
    q = out[..., 4:].reshape(rows, nb, 4, 4, 2)
    q[..., 0] = ev.view(np.uint8).reshape(rows, nb, 4, 4)
    q[..., 1] = od.view(np.uint8).reshape(rows, nb, 4, 4)
    return out.reshape(-1).tobytes()


def nvfp4_decode(block_bytes, rows: int, cols: int, gs: float) -> np.ndarray:
    """Decode GGML-NVFP4 blocks [rows, cols] back to float32."""
    if cols % 64:
        raise ValueError("cols must be a multiple of 64")
    nb = cols // 64
    b = np.frombuffer(block_bytes, dtype=np.uint8)
    if b.size != rows * nb * 36:
        raise ValueError(f"expected {rows * nb * 36} bytes, got {b.size}")
    b = b.reshape(rows, nb, 36)
    sc = UE4M3[b[..., :4]]
    c = b[..., 4:].reshape(rows, nb, 4, 8)
    lo = c & 0x0F
    hi = c >> 4
    vals = np.empty((rows, nb, 4, 16), np.float32)
    vals[..., :8] = E2M1[lo]
    vals[..., 8:] = E2M1[hi]
    vals *= sc[..., None]
    return (vals.reshape(rows, cols) * np.float32(gs)).astype(np.float32)


def make_expert_slot(gate_up_w: np.ndarray, down_w: np.ndarray) -> bytes:
    """Fused HF gate_up [3072,1536] + down [1536,1536] -> split NVFP4 expert slot."""
    gate, up = gate_up_w[:1536], gate_up_w[1536:]
    g_b, gs_g, _, _ = nvfp4_quantize_matrix(gate)
    u_b, gs_u, _, _ = nvfp4_quantize_matrix(up)
    d_b, gs_d, _, _ = nvfp4_quantize_matrix(down_w)
    return g_b + u_b + d_b + np.asarray([gs_g, gs_u, gs_d, 0.0], "<f4").tobytes()


GU_SHAPE = (1536, 1536)
UP_SHAPE = (1536, 1536)
DN_SHAPE = (1536, 1536)
GU_BYTES = 1536 * 1536 // 64 * 36
UP_BYTES = GU_BYTES
DN_BYTES = GU_BYTES
TAIL_VALUES = 4
SLOT_BYTES = GU_BYTES + UP_BYTES + DN_BYTES + TAIL_VALUES * 4
LAYERS = 41
EXPERTS_PER_LAYER = 512
TOTAL_EXPERTS = LAYERS * EXPERTS_PER_LAYER


def decode_expert_slot(slot: bytes):
    """Decode one slot -> (gate_up[3072,1536], down[1536,1536]) float32."""
    if len(slot) != SLOT_BYTES:
        raise ValueError((len(slot), SLOT_BYTES))
    n = GU_BYTES
    gs = np.frombuffer(slot[3 * n:3 * n + TAIL_VALUES * 4], "<f4")
    gate = nvfp4_decode(slot[0:n], *GU_SHAPE, float(gs[0]))
    up = nvfp4_decode(slot[n:2 * n], *UP_SHAPE, float(gs[1]))
    dn = nvfp4_decode(slot[2 * n:3 * n], *DN_SHAPE, float(gs[2]))
    return np.concatenate([gate, up], axis=0), dn
