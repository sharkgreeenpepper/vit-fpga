"""Bit-exact integer fixed-point golden model for Vision Transformer SFU
(Special Function Unit: GELU, Softmax, LayerNorm) on XC7Z035B.

Fixed-point conventions (validated against real DeiT-Tiny activation ranges):
- Q7.8 signed 16-bit (int16): value = int16 / 256.0, range [-128.0, +127.996]
- UQ0.15 unsigned 16-bit (uint16): value = uint16 / 32768.0, range [0.0, 1.0] (for Softmax outputs)

Every shift, LUT entry, division, and integer square root matches the Verilog-2001
RTL modules (sfu_gelu.v, sfu_softmax.v, sfu_layernorm.v) 0-LSB bit-for-bit.
"""
import argparse
import math
import os
from typing import Dict, Tuple
import numpy as np

Q_FRAC = 8
Q_SCALE = 256.0
SOFTMAX_SCALE = 32768.0
LN2_INV_Q18 = 378193  # round(2^18 / ln(2)) = 378193 (1.442691803)


def _gelu_residual_exact(u: float) -> float:
    return 0.5 * u * math.erfc(u / math.sqrt(2.0))


# 64-entry piecewise-linear residual LUT for |x| in [0, 4.0) (u in [0, 1024))
_GELU_R_Q12 = [int(round(_gelu_residual_exact(k / 16.0) * 4096.0)) for k in range(65)]
GELU_BASE_Q12 = tuple(_GELU_R_Q12[:64])
GELU_SLOPE_Q12 = tuple(_GELU_R_Q12[k + 1] - _GELU_R_Q12[k] for k in range(64))

# 256-entry ROM for 2^(-m/256) scaled to UQ0.16 (65535 * 2^(-m/256))
EXP2_NEG_LUT = tuple(int(round(65535.0 * (2.0 ** (-m / 256.0)))) for m in range(256))


def float_to_q78(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * Q_SCALE), -32768, 32767).astype(np.int16)


def q78_to_float(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, dtype=np.float32) / np.float32(Q_SCALE)


def uq015_to_float(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, dtype=np.float32) / np.float32(SOFTMAX_SCALE)


def sdiv_trunc(num: int, den: int) -> int:
    """Truncating-toward-zero signed integer division matching Verilog sign-magnitude divider."""
    assert den > 0
    if num < 0:
        return -((-num) // den)
    return num // den


def sfu_gelu_scalar_q78(x_q: int) -> int:
    x_i = int(x_q)
    u = -x_i if x_i < 0 else x_i
    if u >= 1024:
        r_q8 = 0
    else:
        idx = u >> 4
        frac = u & 0xF
        r_q12 = GELU_BASE_Q12[idx] + ((GELU_SLOPE_Q12[idx] * frac) >> 4)
        r_q8 = (r_q12 + 8) >> 4
        if r_q8 < 0:
            r_q8 = 0
    y = (x_i - r_q8) if x_i >= 0 else (-r_q8)
    if y > 32767:
        return 32767
    if y < -32768:
        return -32768
    return y


def sfu_gelu_q78(x_int16: np.ndarray) -> np.ndarray:
    arr = np.asarray(x_int16, dtype=np.int16)
    flat = [sfu_gelu_scalar_q78(int(v)) for v in arr.ravel()]
    return np.array(flat, dtype=np.int16).reshape(arr.shape)


def sfu_softmax_row_q78_to_uq015(x_row_int16: np.ndarray) -> np.ndarray:
    row = [int(v) for v in np.asarray(x_row_int16, dtype=np.int16).ravel()]
    n = len(row)
    assert 1 <= n <= 256, f"Row length {n} must be in [1, 256]"

    x_max = max(row)
    e = [0] * n
    sum_e = 0
    for i, xv in enumerate(row):
        ad = x_max - xv  # [0, 65535]
        z = (ad * LN2_INV_Q18) >> 18
        k = z >> 8
        f = z & 0xFF
        ev = 0 if k >= 16 else (EXP2_NEG_LUT[f] >> k)
        e[i] = ev
        sum_e += ev

    inv_sum = (1 << 31) // sum_e  # [128, 32768], fits in uint16
    out = [0] * n
    for i, ev in enumerate(e):
        val = (ev * inv_sum + 32768) >> 16
        out[i] = 32768 if val > 32768 else val
    return np.array(out, dtype=np.uint16)


def sfu_softmax_q78_to_uq015(x_int16: np.ndarray) -> np.ndarray:
    arr = np.asarray(x_int16, dtype=np.int16)
    assert arr.ndim == 2
    rows = [sfu_softmax_row_q78_to_uq015(arr[r]) for r in range(arr.shape[0])]
    return np.vstack(rows).astype(np.uint16)


def sfu_layernorm_row_q78(x_row_int16: np.ndarray, gamma_int16: np.ndarray, beta_int16: np.ndarray) -> np.ndarray:
    row = [int(v) for v in np.asarray(x_row_int16, dtype=np.int16).ravel()]
    g_arr = [int(v) for v in np.asarray(gamma_int16, dtype=np.int16).ravel()]
    b_arr = [int(v) for v in np.asarray(beta_int16, dtype=np.int16).ravel()]
    d = len(row)
    assert 1 <= d <= 256 and len(g_arr) == d and len(b_arr) == d

    sum_x = sum(row)
    mean_q12 = sdiv_trunc(sum_x << 4, d)

    diffs_q10 = [0] * d
    sum_sq = 0
    for i, xv in enumerate(row):
        diff_q12 = (xv << 4) - mean_q12
        dq10 = diff_q12 >> 2
        if dq10 > 262143:
            dq10 = 262143
        elif dq10 < -262144:
            dq10 = -262144
        diffs_q10[i] = dq10
        sum_sq += dq10 * dq10

    var_q20 = sum_sq // d
    var_q28 = (var_q20 << 8) + 256  # +256 / 2^28 ~= 9.54e-7 eps
    std_q14 = math.isqrt(var_q28)
    inv_std_q14 = (1 << 28) // std_q14
    if inv_std_q14 > 0xFFFFFF:
        inv_std_q14 = 0xFFFFFF

    out = [0] * d
    for i in range(d):
        prod1 = diffs_q10[i] * inv_std_q14
        norm_q12 = (prod1 + 2048) >> 12
        if norm_q12 > 8388607:
            norm_q12 = 8388607
        elif norm_q12 < -8388608:
            norm_q12 = -8388608
        prod2 = norm_q12 * g_arr[i]
        aff_q8 = ((prod2 + 2048) >> 12) + b_arr[i]
        if aff_q8 > 32767:
            aff_q8 = 32767
        elif aff_q8 < -32768:
            aff_q8 = -32768
        out[i] = aff_q8
    return np.array(out, dtype=np.int16)


def sfu_layernorm_q78(x_int16: np.ndarray, gamma_int16: np.ndarray, beta_int16: np.ndarray) -> np.ndarray:
    arr = np.asarray(x_int16, dtype=np.int16)
    assert arr.ndim == 2
    rows = [sfu_layernorm_row_q78(arr[r], gamma_int16, beta_int16) for r in range(arr.shape[0])]
    return np.vstack(rows).astype(np.int16)


def write_hex16(path: str, arr: np.ndarray) -> None:
    with open(path, "w") as f:
        for v in np.asarray(arr).ravel():
            f.write(f"{int(v) & 0xFFFF:04x}\n")


def export_sfu_hex_vectors(weights_npz: str, out_dir: str) -> Dict[str, Tuple[int, ...]]:
    """Export real DeiT-Tiny Block-0 LayerNorm (197x192), Softmax (197x197), and
    GELU (197x768) Q7.8 / UQ0.15 hex vectors for 0-LSB XSim RTL verification.
    """
    from deit_tiny_quant import layernorm_fp32, softmax_fp32, gelu_fp32

    w = dict(np.load(weights_npz))
    yy, xx = np.meshgrid(np.linspace(-1.5, 1.5, 224), np.linspace(-1.5, 1.5, 224), indexing="ij")
    rng = np.random.default_rng(202612)
    img = (np.stack([np.sin(2.0 * xx + 0.5 * yy), np.cos(1.5 * yy - xx), 0.5 * (xx * yy)], axis=0)
           + rng.normal(0.0, 0.35, (3, 224, 224))).astype(np.float32)
    patches = img.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768)

    # LayerNorm 0 input (197 x 192)
    x = patches @ w["patch_w"] + w["patch_b"]
    x = np.vstack([w["cls_token"], x]) + w["pos_embed"]
    ln_in_q = float_to_q78(x)
    ln_g_q = float_to_q78(w["b0.n1_g"])
    ln_b_q = float_to_q78(w["b0.n1_b"])
    ln_gold = sfu_layernorm_q78(ln_in_q, ln_g_q, ln_b_q)

    # Attention QK^T/sqrt(64) head-0 -> Softmax (197 x 197)
    xn = layernorm_fp32(x, w["b0.n1_g"], w["b0.n1_b"])
    qkv = xn @ w["b0.qkv_w"] + w["b0.qkv_b"]
    q = qkv[:, 0:192].reshape(197, 3, 64)
    k = qkv[:, 192:384].reshape(197, 3, 64)
    v = qkv[:, 384:576].reshape(197, 3, 64)
    scores = (q[:, 0, :] @ k[:, 0, :].T) * (64.0 ** -0.5)
    sm_in_q = float_to_q78(scores)
    sm_gold = sfu_softmax_q78_to_uq015(sm_in_q)

    # MLP fc1 output -> GELU (197 x 768)
    attn_h = []
    for h in range(3):
        sc = (q[:, h, :] @ k[:, h, :].T) * (64.0 ** -0.5)
        attn_h.append(softmax_fp32(sc, axis=-1) @ v[:, h, :])
    x2 = x + np.hstack(attn_h) @ w["b0.proj_w"] + w["b0.proj_b"]
    xn2 = layernorm_fp32(x2, w["b0.n2_g"], w["b0.n2_b"])
    h1 = xn2 @ w["b0.fc1_w"] + w["b0.fc1_b"]
    ge_in_q = float_to_q78(h1)
    ge_gold = sfu_gelu_q78(ge_in_q)

    os.makedirs(out_dir, exist_ok=True)
    write_hex16(os.path.join(out_dir, "sfu_ln_in.hex"), ln_in_q)
    write_hex16(os.path.join(out_dir, "sfu_ln_gamma.hex"), ln_g_q)
    write_hex16(os.path.join(out_dir, "sfu_ln_beta.hex"), ln_b_q)
    write_hex16(os.path.join(out_dir, "sfu_ln_gold.hex"), ln_gold)
    write_hex16(os.path.join(out_dir, "sfu_sm_in.hex"), sm_in_q)
    write_hex16(os.path.join(out_dir, "sfu_sm_gold.hex"), sm_gold)
    write_hex16(os.path.join(out_dir, "sfu_ge_in.hex"), ge_in_q)
    write_hex16(os.path.join(out_dir, "sfu_ge_gold.hex"), ge_gold)

    print(f"Exported SFU hex vectors to {out_dir}: LN={ln_in_q.shape}, SM={sm_in_q.shape}, GE={ge_in_q.shape}")
    return {"ln": ln_in_q.shape, "sm": sm_in_q.shape, "ge": ge_in_q.shape}


def emit_verilog_luts() -> str:
    """Return Verilog-2001 LUT initializers for sfu_gelu.v and sfu_softmax.v."""
    lines = ["// GELU_BASE_Q12[0..63], GELU_SLOPE_Q12[0..63]"]
    for idx, (b, s) in enumerate(zip(GELU_BASE_Q12, GELU_SLOPE_Q12)):
        s_str = f"-12'sd{abs(s)}" if s < 0 else f"12'sd{s}"
        lines.append(f"    6'd{idx:2d}: begin base_q12 = 12'd{b}; slope_q12 = {s_str}; end")
    lines.append("// EXP2_NEG_LUT[0..255]")
    for idx, val in enumerate(EXP2_NEG_LUT):
        lines.append(f"    8'd{idx:3d}: lut_val = 16'd{val};")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default=os.path.join(os.path.dirname(__file__), "weights", "deit_tiny_fb_in1k.npz"))
    ap.add_argument("--export-sfu-hex", type=str, default=None)
    ap.add_argument("--print-luts", action="store_true")
    args = ap.parse_args()
    if args.print_luts:
        print(emit_verilog_luts())
    if args.export_sfu_hex:
        export_sfu_hex_vectors(args.weights, args.export_sfu_hex)


if __name__ == "__main__":
    main()
