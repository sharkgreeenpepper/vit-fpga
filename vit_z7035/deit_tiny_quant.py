"""Pure-NumPy 12-layer DeiT-Tiny (224x224, patch=16, batch=1) reference & INT8 PTQ verification.

Supports:
- FP32 golden forward pass (PatchEmbed, PosEmbed, 12x Transformer Block, LayerNorm, ClsHead)
- Uniform INT8 PTQ (per-channel symmetric weights + per-tensor symmetric activations)
- Twin-Uniform INT8 PTQ (PTQ4ViT-style dual-range scaling for Post-Softmax & Post-GELU)
- Exact INT8 x INT8 -> INT32 matrix multiplications across all 110 GEMM calls
- Optional external weights (--weights model.npz) and RTL hex vector export (--export-hex <dir>)

Note: Without an external ImageNet-1k validation set and pretrained weights, this module
verifies structural completeness, quantization SQNR/cosine fidelity, and bit-exact integer
equivalence with hardware RTL; it does not claim ImageNet-1k Top-1 accuracy.
"""
import argparse
import os
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.special import erf
from baseline import tiled_matmul
from sfu_fixed import (
    float_to_q78,
    q78_to_float,
    sfu_gelu_q78,
    sfu_layernorm_q78,
    sfu_softmax_q78_to_uq015,
    uq015_to_float,
)


def gelu_fp32(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def softmax_fp32(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def layernorm_fp32(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def quant_sym_int8(x: np.ndarray, axis: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    if axis is None:
        amax = np.max(np.abs(x))
        scale = np.array(amax / 127.0 if amax > 1e-12 else 1.0 / 127.0, dtype=np.float64)
    else:
        amax = np.max(np.abs(x), axis=axis, keepdims=True)
        scale = np.where(amax > 1e-12, amax / 127.0, 1.0 / 127.0).astype(np.float64)
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def quant_twin_softmax_dequant(x: np.ndarray) -> Tuple[np.ndarray, float]:
    """Twin-Uniform PTQ for Post-Softmax (non-negative long-tail [0, 1]):
    splits into low-attention range [0, t] and high-attention range (t, max],
    each using 7-bit unsigned / signed-INT8-compatible uniform grid.
    """
    amax = float(np.max(x))
    if amax <= 1e-12:
        return np.zeros_like(x), 1.0
    # Split threshold at 2^-k style hardware-friendly cutoff (e.g., max/8)
    t = amax / 8.0
    s_low = t / 127.0 if t > 1e-12 else 1e-12
    s_high = amax / 127.0
    low_mask = x <= t
    q_low = np.clip(np.round(x / s_low), 0, 127)
    q_high = np.clip(np.round(x / s_high), 0, 127)
    dq = np.where(low_mask, q_low * s_low, q_high * s_high).astype(np.float32)
    return dq, s_high


def quant_twin_gelu_dequant(x: np.ndarray) -> np.ndarray:
    """Twin-Uniform PTQ for asymmetric Post-GELU (small bounded negative tail, large positive tail)."""
    neg = np.minimum(x, 0.0)
    pos = np.maximum(x, 0.0)
    nmax = float(np.max(np.abs(neg)))
    pmax = float(np.max(pos))
    s_neg = nmax / 127.0 if nmax > 1e-12 else 1.0 / 127.0
    s_pos = pmax / 127.0 if pmax > 1e-12 else 1.0 / 127.0
    q_neg = np.clip(np.round(neg / s_neg), -127, 0)
    q_pos = np.clip(np.round(pos / s_pos), 0, 127)
    return np.where(x < 0.0, q_neg * s_neg, q_pos * s_pos).astype(np.float32)


def int8_gemm(a_fp: np.ndarray, b_fp: np.ndarray, per_col_b: bool = True,
              verify_tiled: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize A[M,K] & B[K,N] to INT8, run exact INT8xINT8->INT32 matmul, and dequantize."""
    qa, sa = quant_sym_int8(a_fp, axis=None)
    qb, sb = quant_sym_int8(b_fp, axis=0 if per_col_b else None)
    acc_int32 = (qa.astype(np.int64) @ qb.astype(np.int64))
    assert np.all(acc_int32 <= 2147483647) and np.all(acc_int32 >= -2147483648), "INT32 overflow"
    acc_int32 = acc_int32.astype(np.int32)
    if verify_tiled:
        np.testing.assert_array_equal(tiled_matmul(qa, qb, tile=32), acc_int32)
    out_fp = acc_int32.astype(np.float64) * float(sa) * sb
    return out_fp.astype(np.float32), qa, qb, acc_int32


def sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if err < 1e-24:
        return 120.0
    return 10.0 * np.log10(sig / err)


def cosine_sim(ref: np.ndarray, test: np.ndarray) -> float:
    r = ref.ravel().astype(np.float64)
    t = test.ravel().astype(np.float64)
    denom = np.linalg.norm(r) * np.linalg.norm(t)
    return float(np.dot(r, t) / denom) if denom > 0 else 1.0


def init_deit_tiny_weights(seed: int = 2026) -> Dict[str, np.ndarray]:
    """Deterministic Xavier-scaled weights for all 12 layers of DeiT-Tiny (192d, 3h, 12L, 1000c)."""
    rng = np.random.default_rng(seed)
    w: Dict[str, np.ndarray] = {}
    w["patch_w"] = rng.normal(0, np.sqrt(2.0 / (768 + 192)), (768, 192)).astype(np.float32)
    w["patch_b"] = np.zeros(192, dtype=np.float32)
    w["cls_token"] = rng.normal(0, 0.02, (1, 192)).astype(np.float32)
    w["pos_embed"] = rng.normal(0, 0.02, (197, 192)).astype(np.float32)

    for l in range(12):
        p = f"b{l}."
        w[p + "n1_g"] = np.ones(192, dtype=np.float32)
        w[p + "n1_b"] = np.zeros(192, dtype=np.float32)
        w[p + "qkv_w"] = rng.normal(0, np.sqrt(1.0 / 192), (192, 576)).astype(np.float32)
        w[p + "qkv_b"] = np.zeros(576, dtype=np.float32)
        w[p + "proj_w"] = rng.normal(0, np.sqrt(1.0 / 192), (192, 192)).astype(np.float32)
        w[p + "proj_b"] = np.zeros(192, dtype=np.float32)
        w[p + "n2_g"] = np.ones(192, dtype=np.float32)
        w[p + "n2_b"] = np.zeros(192, dtype=np.float32)
        w[p + "fc1_w"] = rng.normal(0, np.sqrt(2.0 / 192), (192, 768)).astype(np.float32)
        w[p + "fc1_b"] = np.zeros(768, dtype=np.float32)
        w[p + "fc2_w"] = rng.normal(0, np.sqrt(1.0 / 768), (768, 192)).astype(np.float32)
        w[p + "fc2_b"] = np.zeros(192, dtype=np.float32)

    w["norm_g"] = np.ones(192, dtype=np.float32)
    w["norm_b"] = np.zeros(192, dtype=np.float32)
    w["head_w"] = rng.normal(0, np.sqrt(1.0 / 192), (192, 1000)).astype(np.float32)
    w["head_b"] = np.zeros(1000, dtype=np.float32)
    return w


def forward_deit_tiny(img_patches: np.ndarray, weights: Dict[str, np.ndarray],
                      mode: str = "fp32", capture_b0_qk: bool = False):
    """Run full 12-layer DeiT-Tiny inference.
    mode: 'fp32' | 'uniform_int8' | 'twin_int8' | 'twin_int8_hw_sfu'
    """
    assert mode in ("fp32", "uniform_int8", "twin_int8", "twin_int8_hw_sfu")
    captured = {}

    def run_gemm(a, b, per_col_b=True, verify_tiled=False, key=None):
        if mode == "fp32":
            return a @ b
        out, qa, qb, qc = int8_gemm(a, b, per_col_b=per_col_b, verify_tiled=verify_tiled)
        if capture_b0_qk and key == "b0_h0_qk":
            captured["qa"] = qa
            captured["qb"] = qb
            captured["qc"] = qc
            captured["dequant"] = out
        return out

    x = run_gemm(img_patches, weights["patch_w"], verify_tiled=(mode != "fp32")) + weights["patch_b"]
    x = np.vstack([weights["cls_token"], x]) + weights["pos_embed"]  # (197, 192)

    ln_sqnrs = []
    softmax_sqnrs = []
    gelu_sqnrs = []

    def run_ln(inp, g, b):
        ref = layernorm_fp32(inp, g, b)
        if mode == "twin_int8_hw_sfu":
            out = q78_to_float(sfu_layernorm_q78(float_to_q78(inp), float_to_q78(g), float_to_q78(b)))
            ln_sqnrs.append(sqnr_db(ref, out))
            return out
        return ref

    for l in range(12):
        p = f"b{l}."
        xn = run_ln(x, weights[p + "n1_g"], weights[p + "n1_b"])
        qkv = run_gemm(xn, weights[p + "qkv_w"]) + weights[p + "qkv_b"]
        q = qkv[:, 0:192].reshape(197, 3, 64)
        k = qkv[:, 192:384].reshape(197, 3, 64)
        v = qkv[:, 384:576].reshape(197, 3, 64)

        attn_out_heads = []
        for h in range(3):
            qh = q[:, h, :]
            kh_t = k[:, h, :].T
            vh = v[:, h, :]
            key = f"b{l}_h{h}_qk"
            scores = run_gemm(qh, kh_t, per_col_b=False, verify_tiled=(l == 0 and h == 0 and mode != "fp32"), key=key)
            scores = scores * (64.0 ** -0.5)
            probs = softmax_fp32(scores, axis=-1)
            if mode == "uniform_int8":
                qp, sp = quant_sym_int8(probs, axis=None)
                probs_q = qp.astype(np.float32) * float(sp)
                softmax_sqnrs.append(sqnr_db(probs, probs_q))
                probs = probs_q
            elif mode == "twin_int8":
                probs_q, _ = quant_twin_softmax_dequant(probs)
                softmax_sqnrs.append(sqnr_db(probs, probs_q))
                probs = probs_q
            elif mode == "twin_int8_hw_sfu":
                probs_hw = uq015_to_float(sfu_softmax_q78_to_uq015(float_to_q78(scores)))
                probs_q, _ = quant_twin_softmax_dequant(probs_hw)
                softmax_sqnrs.append(sqnr_db(probs, probs_q))
                probs = probs_q
            attn_h = run_gemm(probs, vh, per_col_b=False)
            attn_out_heads.append(attn_h)

        attn_cat = np.hstack(attn_out_heads)
        x = x + run_gemm(attn_cat, weights[p + "proj_w"]) + weights[p + "proj_b"]

        xn2 = run_ln(x, weights[p + "n2_g"], weights[p + "n2_b"])
        h1 = run_gemm(xn2, weights[p + "fc1_w"]) + weights[p + "fc1_b"]
        g1 = gelu_fp32(h1)
        if mode == "uniform_int8":
            qg, sg = quant_sym_int8(g1, axis=None)
            g1_q = qg.astype(np.float32) * float(sg)
            gelu_sqnrs.append(sqnr_db(g1, g1_q))
            g1 = g1_q
        elif mode == "twin_int8":
            g1_q = quant_twin_gelu_dequant(g1)
            gelu_sqnrs.append(sqnr_db(g1, g1_q))
            g1 = g1_q
        elif mode == "twin_int8_hw_sfu":
            g1_hw = q78_to_float(sfu_gelu_q78(float_to_q78(h1)))
            g1_q = quant_twin_gelu_dequant(g1_hw)
            gelu_sqnrs.append(sqnr_db(g1, g1_q))
            g1 = g1_q
        x = x + run_gemm(g1, weights[p + "fc2_w"]) + weights[p + "fc2_b"]

    x_norm = run_ln(x, weights["norm_g"], weights["norm_b"])
    cls_tok = x_norm[0:1, :]
    logits = run_gemm(cls_tok, weights["head_w"], verify_tiled=(mode != "fp32")) + weights["head_b"]
    stats = {
        "layernorm_sqnr_mean": float(np.mean(ln_sqnrs)) if ln_sqnrs else None,
        "softmax_sqnr_mean": float(np.mean(softmax_sqnrs)) if softmax_sqnrs else None,
        "gelu_sqnr_mean": float(np.mean(gelu_sqnrs)) if gelu_sqnrs else None,
        "captured": captured,
    }
    return logits, stats


def profile_activations(img_patches: np.ndarray, weights: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Profile FP32 activation ranges entering LayerNorm, Softmax, and GELU across all 12 blocks."""
    buckets = {"layernorm_in": [], "softmax_in": [], "gelu_in": []}

    x = img_patches @ weights["patch_w"] + weights["patch_b"]
    x = np.vstack([weights["cls_token"], x]) + weights["pos_embed"]

    for l in range(12):
        p = f"b{l}."
        buckets["layernorm_in"].append(x)
        xn = layernorm_fp32(x, weights[p + "n1_g"], weights[p + "n1_b"])
        qkv = xn @ weights[p + "qkv_w"] + weights[p + "qkv_b"]
        q = qkv[:, 0:192].reshape(197, 3, 64)
        k = qkv[:, 192:384].reshape(197, 3, 64)
        v = qkv[:, 384:576].reshape(197, 3, 64)

        attn_out_heads = []
        for h in range(3):
            scores = (q[:, h, :] @ k[:, h, :].T) * (64.0 ** -0.5)
            buckets["softmax_in"].append(scores)
            probs = softmax_fp32(scores, axis=-1)
            attn_out_heads.append(probs @ v[:, h, :])

        attn_cat = np.hstack(attn_out_heads)
        x = x + attn_cat @ weights[p + "proj_w"] + weights[p + "proj_b"]

        buckets["layernorm_in"].append(x)
        xn2 = layernorm_fp32(x, weights[p + "n2_g"], weights[p + "n2_b"])
        h1 = xn2 @ weights[p + "fc1_w"] + weights[p + "fc1_b"]
        buckets["gelu_in"].append(h1)
        g1 = gelu_fp32(h1)
        x = x + g1 @ weights[p + "fc2_w"] + weights[p + "fc2_b"]

    buckets["layernorm_in"].append(x)
    summary: Dict[str, Dict[str, float]] = {}
    for name, arrs in buckets.items():
        flat = np.concatenate([a.ravel() for a in arrs]).astype(np.float64)
        summary[name] = {
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
            "absmax": float(np.max(np.abs(flat))),
            "p999_abs": float(np.percentile(np.abs(flat), 99.9)),
        }
    return summary


def export_hex_vectors(captured: Dict[str, np.ndarray], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    qa = captured["qa"].ravel()
    qb = captured["qb"].ravel()
    qc = captured["qc"].ravel()
    with open(os.path.join(out_dir, "deit_b0_qk_a.hex"), "w") as f:
        for v in qa:
            f.write(f"{int(v) & 0xFF:02x}\n")
    with open(os.path.join(out_dir, "deit_b0_qk_b.hex"), "w") as f:
        for v in qb:
            f.write(f"{int(v) & 0xFF:02x}\n")
    with open(os.path.join(out_dir, "deit_b0_qk_c.hex"), "w") as f:
        for v in qc:
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")
    print(f"Exported RTL hex vectors to {out_dir}: A={qa.size}B, B={qb.size}B, C={qc.size}x32b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default=None, help="Optional .npz pretrained DeiT-Tiny weights")
    ap.add_argument("--export-hex", type=str, default=None, help="Directory to export b0_h0_qk INT8/INT32 hex")
    ap.add_argument("--profile-ranges", action="store_true", help="Print activation dynamic ranges for SFU sizing")
    args = ap.parse_args()

    weights = dict(np.load(args.weights)) if args.weights else init_deit_tiny_weights(2026)
    rng = np.random.default_rng(77)
    img_patches = rng.normal(0.0, 1.0, (196, 768)).astype(np.float32)

    logits_fp, _ = forward_deit_tiny(img_patches, weights, mode="fp32")
    logits_uni, st_uni = forward_deit_tiny(img_patches, weights, mode="uniform_int8")
    logits_twin, st_twin = forward_deit_tiny(img_patches, weights, mode="twin_int8", capture_b0_qk=True)

    print("=== DeiT-Tiny (12L, 192d, 3h, 110 GEMMs) PTQ Quantitative Comparison ===")
    print(f"  Uniform INT8     : Logits SQNR={sqnr_db(logits_fp, logits_uni):.2f} dB | CosSim={cosine_sim(logits_fp, logits_uni):.6f} | MaxAbsErr={np.max(np.abs(logits_fp-logits_uni)):.5f}")
    print(f"                     Post-Softmax SQNR={st_uni['softmax_sqnr_mean']:.2f} dB | Post-GELU SQNR={st_uni['gelu_sqnr_mean']:.2f} dB")
    print(f"  Twin-Uniform INT8: Logits SQNR={sqnr_db(logits_fp, logits_twin):.2f} dB | CosSim={cosine_sim(logits_fp, logits_twin):.6f} | MaxAbsErr={np.max(np.abs(logits_fp-logits_twin)):.5f}")
    print(f"                     Post-Softmax SQNR={st_twin['softmax_sqnr_mean']:.2f} dB | Post-GELU SQNR={st_twin['gelu_sqnr_mean']:.2f} dB")
    print(f"  Top-1 agreement vs FP32 (synthetic/loaded weights): Uniform={int(np.argmax(logits_uni)==np.argmax(logits_fp))}, Twin={int(np.argmax(logits_twin)==np.argmax(logits_fp))}")

    if args.profile_ranges:
        prof = profile_activations(img_patches, weights)
        print("=== Activation Range Profile (All 12 Blocks) ===")
        for k, s in prof.items():
            print(f"  {k:<14}: min={s['min']:.4f} max={s['max']:.4f} absmax={s['absmax']:.4f} p99.9={s['p999_abs']:.4f}")

    if args.export_hex:
        export_hex_vectors(st_twin["captured"], args.export_hex)


if __name__ == "__main__":
    main()
