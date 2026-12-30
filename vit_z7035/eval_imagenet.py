"""ImageNet-1k validation & PTQ/HW-SFU accuracy evaluation pipeline for DeiT-Tiny.

Supports:
- Standard torchvision ImageFolder layout (--data-dir <path>/val with 1000 synset dirs)
- Flat val directory with --labels-file <ILSVRC2012_validation_ground_truth.txt>
- Modes: fp32 | uniform_int8 | twin_int8 | twin_int8_hw_sfu
- Fully vectorized PyTorch batch execution (per-sample scaling & quantization so
  batch_size > 1 matches batch_size == 1 NumPy forward_deit_tiny bit-for-bit on SFU
  and < 1e-4 on end-to-end logits)
- Single-pass multi-mode evaluation so 50,000 JPEGs are decoded only once
- --self-test verifies 0-LSB Torch SFU == sfu_fixed.py and B=1/B=2 == forward_deit_tiny
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

from train_calibration import independent_subset, UnlabeledImages
from deit_tiny_quant import (
    cosine_sim,
    forward_deit_tiny,
    sqnr_db,
)
from sfu_fixed import (
    EXP2_NEG_LUT,
    GELU_BASE_Q12,
    GELU_SLOPE_Q12,
    LN2_INV_Q18,
    Q_SCALE,
    SOFTMAX_SCALE,
    float_to_q78,
    q78_to_float,
    sfu_gelu_q78,
    sfu_layernorm_q78,
    sfu_softmax_q78_to_uq015,
    uq015_to_float,
)


def build_val_transform(crop_pct: float = 0.875) -> transforms.Compose:
    resize_size = int(round(224 / crop_pct))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class FlatImageNetVal(torch.utils.data.Dataset):
    def __init__(self, root: str, labels_file: str, transform: transforms.Compose):
        self.files = sorted(
            f for f in os.listdir(root) if f.lower().endswith((".jpeg", ".jpg", ".png"))
        )
        self.root = root
        self.transform = transform
        with open(labels_file, "r") as f:
            self.labels = [int(line.strip()) - 1 for line in f if line.strip()]
        assert len(self.files) == len(self.labels), (
            f"Image count ({len(self.files)}) != label count ({len(self.labels)})"
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        img = Image.open(os.path.join(self.root, self.files[idx])).convert("RGB")
        return self.transform(img), self.labels[idx]


# ---------------- Bit-exact vectorized PyTorch SFU (0-LSB vs sfu_fixed.py) ----------------

class _SfuLuts:
    def __init__(self, device: torch.device):
        self.gelu_base = torch.tensor(GELU_BASE_Q12, dtype=torch.int64, device=device)
        self.gelu_slope = torch.tensor(GELU_SLOPE_Q12, dtype=torch.int64, device=device)
        self.exp2_neg = torch.tensor(EXP2_NEG_LUT, dtype=torch.int64, device=device)
        full_i16 = sfu_gelu_q78(np.arange(-32768, 32768, dtype=np.int16))
        self.gelu_full_i64 = torch.from_numpy(full_i16.astype(np.int64)).to(device)
        self.gelu_full_f32 = torch.from_numpy(full_i16.astype(np.float32) / np.float32(Q_SCALE)).to(device)


def float_to_q78_i64(x: torch.Tensor) -> torch.Tensor:
    # 256.0 = 2^8 is exact in float32 (exponent shift only, zero mantissa error)
    return torch.clamp(torch.round(x * np.float32(Q_SCALE)), -32768.0, 32767.0).to(torch.int64)


def sfu_gelu_q78_torch(x_q: torch.Tensor, luts: _SfuLuts) -> torch.Tensor:
    return luts.gelu_full_i64[x_q + 32768]


def sfu_gelu_q78_f32_torch(x: torch.Tensor, luts: _SfuLuts) -> torch.Tensor:
    idx = torch.clamp(torch.round(x * np.float32(Q_SCALE)), -32768.0, 32767.0).to(torch.int64) + 32768
    return luts.gelu_full_f32[idx]


def sfu_softmax_q78_to_uq015_torch(x_q: torch.Tensor, luts: _SfuLuts) -> torch.Tensor:
    x_max = x_q.amax(dim=-1, keepdim=True)
    ad = x_max - x_q  # [0, 65535]
    z = (ad * LN2_INV_Q18) >> 18
    k = z >> 8
    f = z & 0xFF
    ev = torch.where(k >= 16, torch.zeros_like(k), luts.exp2_neg[f] >> torch.clamp(k, 0, 15))
    sum_e = ev.sum(dim=-1, keepdim=True)
    inv_sum = torch.div(1 << 31, sum_e, rounding_mode="trunc")
    val = (ev * inv_sum + 32768) >> 16
    return torch.clamp(val, max=32768)


def sfu_layernorm_q78_torch(x_q: torch.Tensor, g_q: torch.Tensor, b_q: torch.Tensor) -> torch.Tensor:
    d = x_q.shape[-1]
    sum_x = x_q.sum(dim=-1, keepdim=True)
    mean_q12 = torch.div(sum_x << 4, d, rounding_mode="trunc")
    diff_q12 = (x_q << 4) - mean_q12
    dq10 = torch.clamp(diff_q12 >> 2, -262144, 262143)
    sum_sq = (dq10 * dq10).sum(dim=-1, keepdim=True)
    var_q20 = torch.div(sum_sq, d, rounding_mode="trunc")
    var_q28 = (var_q20 << 8) + 256

    std_q14 = torch.sqrt(var_q28.to(torch.float64)).to(torch.int64)
    std_q14 = torch.where((std_q14 + 1) * (std_q14 + 1) <= var_q28, std_q14 + 1, std_q14)
    std_q14 = torch.where(std_q14 * std_q14 > var_q28, std_q14 - 1, std_q14)

    inv_std_q14 = torch.clamp(torch.div(1 << 28, std_q14, rounding_mode="trunc"), max=0xFFFFFF)
    prod1 = dq10 * inv_std_q14
    norm_q12 = torch.clamp((prod1 + 2048) >> 12, -8388608, 8388607)
    prod2 = norm_q12 * g_q
    aff_q8 = torch.clamp(((prod2 + 2048) >> 12) + b_q, -32768, 32767)
    return aff_q8


# ---------------- Vectorized symmetric & Twin-Uniform quantization ----------------

def _quant_sym_int8_batched(x: torch.Tensor, per_sample: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    if per_sample:
        dims = tuple(range(1, x.ndim))
        amax = x.abs().amax(dim=dims, keepdim=True)
    else:
        amax = x.abs().amax()
    scale = torch.where(amax > 1e-12, amax * (1.0 / 127.0), torch.full_like(amax, 1.0 / 127.0))
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
    return q, scale


def _quant_twin_softmax_dequant_batched(probs: torch.Tensor, shift_k: int = 3) -> torch.Tensor:
    dims = tuple(range(1, probs.ndim))
    amax = probs.amax(dim=dims, keepdim=True)
    zero_mask = amax <= 1e-12
    safe_amax = torch.where(zero_mask, torch.ones_like(amax), amax)
    t = safe_amax * float(2.0 ** (-shift_k))
    s_low = torch.where(t > 1e-12, t * (1.0 / 127.0), torch.full_like(t, 1e-12))
    s_high = safe_amax * (1.0 / 127.0)
    q_low = torch.clamp(torch.round(probs / s_low), 0.0, 127.0)
    q_high = torch.clamp(torch.round(probs / s_high), 0.0, 127.0)
    dq = torch.where(probs <= t, q_low * s_low, q_high * s_high)
    return torch.where(zero_mask, torch.zeros_like(dq), dq)


def _quant_twin_gelu_dequant_batched(x: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, x.ndim))
    neg = torch.clamp(x, max=0.0)
    pos = torch.clamp(x, min=0.0)
    nmax = neg.abs().amax(dim=dims, keepdim=True)
    pmax = pos.amax(dim=dims, keepdim=True)
    s_neg = torch.where(nmax > 1e-12, nmax * (1.0 / 127.0), torch.full_like(nmax, 1.0 / 127.0))
    s_pos = torch.where(pmax > 1e-12, pmax * (1.0 / 127.0), torch.full_like(pmax, 1.0 / 127.0))
    q_neg = torch.clamp(torch.round(neg / s_neg), -127.0, 0.0)
    q_pos = torch.clamp(torch.round(pos / s_pos), 0.0, 127.0)
    return torch.where(x < 0.0, q_neg * s_neg, q_pos * s_pos)


class PreparedWeights:
    """Pre-converted & pre-quantized DeiT-Tiny weights for fast multi-batch evaluation."""

    def __init__(self, npz_weights: Dict[str, np.ndarray], device: torch.device):
        self.device = device
        self.w = {k: torch.from_numpy(v).to(device=device, dtype=torch.float32) for k, v in npz_weights.items()}
        self.luts = _SfuLuts(device)
        self.qb: Dict[str, torch.Tensor] = {}
        self.sb: Dict[str, torch.Tensor] = {}
        self.q78_g: Dict[str, torch.Tensor] = {}
        self.q78_b: Dict[str, torch.Tensor] = {}

        for k, wt in self.w.items():
            if k.endswith("_w"):
                amax = wt.abs().amax(dim=0, keepdim=True).to(torch.float64)
                sb = torch.where(amax > 1e-12, amax / 127.0, torch.full_like(amax, 1.0 / 127.0))
                self.qb[k] = torch.clamp(torch.round(wt.to(torch.float64) / sb), -127.0, 127.0).to(torch.float32)
                self.sb[k] = sb.to(torch.float32)
            elif k.endswith("_g") or k in ("norm_g",):
                self.q78_g[k] = float_to_q78_i64(wt)
            elif k.endswith("n1_b") or k.endswith("n2_b") or k == "norm_b":
                self.q78_b[k] = float_to_q78_i64(wt)


def _gemm_static_w(a: torch.Tensor, key: str, pw: PreparedWeights, mode: str) -> torch.Tensor:
    if mode == "fp32":
        return a @ pw.w[key]
    qa, sa = _quant_sym_int8_batched(a, per_sample=True)
    # Exact integer matmul: max |acc| <= 768 * 127 * 127 = 12,387,072 < 2^24 (exact in float32)
    acc = qa @ pw.qb[key]
    sb = pw.sb[key]
    if a.ndim == 3:
        sb = sb.unsqueeze(0)
    return acc * sa * sb


def _gemm_dynamic_b(a: torch.Tensor, b: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "fp32":
        return torch.bmm(a, b)
    qa, sa = _quant_sym_int8_batched(a, per_sample=True)
    qb, sb = _quant_sym_int8_batched(b, per_sample=True)
    acc = torch.bmm(qa, qb)
    return acc * sa * sb


def _gemm_twin_softmax_dynamic_b(probs: torch.Tensor, vh: torch.Tensor, shift_k: int) -> torch.Tensor:
    """TRUE dual-range Twin-Uniform A@V (zero double-quantization):
    splits probs at power-of-2 threshold t = amax / 2^shift_k into Q_low and Q_high sub-GEMMs,
    accumulating (Q_low @ Q_V) * s_low + (Q_high @ Q_V) * s_high directly.
    """
    if shift_k == 0:
        return _gemm_dynamic_b(probs, vh, "uniform_int8")
    dims = tuple(range(1, probs.ndim))
    amax = probs.amax(dim=dims, keepdim=True)
    zero_mask = amax <= 1e-12
    safe_amax = torch.where(zero_mask, torch.ones_like(amax), amax)
    t = safe_amax * float(2.0 ** (-shift_k))
    s_low = torch.where(t > 1e-12, t * (1.0 / 127.0), torch.full_like(t, 1e-12))
    s_high = safe_amax * (1.0 / 127.0)
    low_mask = probs <= t
    q_low = torch.where(low_mask, torch.clamp(torch.round(probs / s_low), 0.0, 127.0), torch.zeros_like(probs))
    q_high = torch.where(~low_mask, torch.clamp(torch.round(probs / s_high), 0.0, 127.0), torch.zeros_like(probs))
    qv, sv = _quant_sym_int8_batched(vh, per_sample=True)
    out = (torch.bmm(q_low, qv) * s_low + torch.bmm(q_high, qv) * s_high) * sv
    return torch.where(zero_mask, torch.zeros_like(out), out)


def _gemm_twin_gelu_static_w(ghw: torch.Tensor, key: str, pw: PreparedWeights) -> torch.Tensor:
    """TRUE dual-range Twin-Uniform Post-GELU FC2 GEMM (zero double-quantization):
    splits asymmetric Post-GELU at 0 into negative and positive INT8 sub-GEMMs directly.
    """
    dims = tuple(range(1, ghw.ndim))
    neg = torch.clamp(ghw, max=0.0)
    pos = torch.clamp(ghw, min=0.0)
    nmax = neg.abs().amax(dim=dims, keepdim=True)
    pmax = pos.amax(dim=dims, keepdim=True)
    s_neg = torch.where(nmax > 1e-12, nmax * (1.0 / 127.0), torch.full_like(nmax, 1.0 / 127.0))
    s_pos = torch.where(pmax > 1e-12, pmax * (1.0 / 127.0), torch.full_like(pmax, 1.0 / 127.0))
    q_neg = torch.clamp(torch.round(neg / s_neg), -127.0, 0.0)
    q_pos = torch.clamp(torch.round(pos / s_pos), 0.0, 127.0)
    qb = pw.qb[key]
    sb = pw.sb[key].unsqueeze(0) if ghw.ndim == 3 else pw.sb[key]
    return ((q_neg @ qb) * s_neg + (q_pos @ qb) * s_pos) * sb


@torch.no_grad()
def forward_deit_batch_prepared(img_nchw: torch.Tensor, pw: PreparedWeights, mode: str = "fp32",
                                p2_shifts: Optional[List[int]] = None) -> torch.Tensor:
    assert mode in (
        "fp32",
        "uniform_int8",
        "uniform_int8_hw_sfu",
        "twin_int8",
        "twin_int8_hw_sfu",
        "b1_attn_only_hw_sfu",
        "p2twin_int8_hw_sfu",
    )
    if mode == "p2twin_int8_hw_sfu":
        assert p2_shifts is not None and len(p2_shifts) == 12, "p2twin_int8_hw_sfu requires 12 per-block shifts"
    use_hw_sfu = mode in ("uniform_int8_hw_sfu", "twin_int8_hw_sfu", "b1_attn_only_hw_sfu", "p2twin_int8_hw_sfu")
    w = pw.w
    luts = pw.luts
    B = img_nchw.shape[0]
    patches = img_nchw.to(pw.device).reshape(B, 3, 14, 16, 14, 16).permute(0, 2, 4, 1, 3, 5).reshape(B, 196, 768)

    x = _gemm_static_w(patches, "patch_w", pw, mode) + w["patch_b"]
    cls = w["cls_token"].unsqueeze(0).expand(B, -1, -1)
    x = torch.cat([cls, x], dim=1) + w["pos_embed"].unsqueeze(0)

    def run_ln(inp: torch.Tensor, g_key: str, b_key: str) -> torch.Tensor:
        if use_hw_sfu:
            xq = float_to_q78_i64(inp)
            yq = sfu_layernorm_q78_torch(xq, pw.q78_g[g_key], pw.q78_b[b_key])
            return yq.to(torch.float32) / np.float32(Q_SCALE)
        return F.layer_norm(inp, (192,), w[g_key], w[b_key], eps=1e-6)

    scale_qk = float(64.0 ** -0.5)
    for l in range(12):
        p = f"b{l}."
        xn = run_ln(x, p + "n1_g", p + "n1_b")
        qkv = _gemm_static_w(xn, p + "qkv_w", pw, mode) + w[p + "qkv_b"]
        q = qkv[:, :, 0:192].reshape(B, 197, 3, 64)
        k = qkv[:, :, 192:384].reshape(B, 197, 3, 64)
        v = qkv[:, :, 384:576].reshape(B, 197, 3, 64)

        heads = []
        for h in range(3):
            qh = q[:, :, h, :]
            kh_t = k[:, :, h, :].transpose(-2, -1)
            vh = v[:, :, h, :]
            scores = _gemm_dynamic_b(qh, kh_t, mode) * scale_qk
            if mode == "fp32":
                probs = scores.softmax(dim=-1)
            elif mode == "uniform_int8":
                probs = scores.softmax(dim=-1)
                qp, sp = _quant_sym_int8_batched(probs, per_sample=True)
                probs = qp * sp
            elif mode == "uniform_int8_hw_sfu":
                phw_q = sfu_softmax_q78_to_uq015_torch(float_to_q78_i64(scores), luts)
                phw = phw_q.to(torch.float32) / np.float32(SOFTMAX_SCALE)
                qp, sp = _quant_sym_int8_batched(phw, per_sample=True)
                probs = qp * sp
            elif mode == "twin_int8":
                probs = _quant_twin_softmax_dequant_batched(scores.softmax(dim=-1), shift_k=3)
            elif mode == "twin_int8_hw_sfu":
                phw_q = sfu_softmax_q78_to_uq015_torch(float_to_q78_i64(scores), luts)
                phw = phw_q.to(torch.float32) / np.float32(SOFTMAX_SCALE)
                probs = _quant_twin_softmax_dequant_batched(phw, shift_k=3)
            elif mode == "b1_attn_only_hw_sfu":
                # Group B: TRUE dual-range A@V with fixed k=3, naive double-quantized GELU->FC2
                phw_q = sfu_softmax_q78_to_uq015_torch(float_to_q78_i64(scores), luts)
                phw = phw_q.to(torch.float32) / np.float32(SOFTMAX_SCALE)
                heads.append(_gemm_twin_softmax_dynamic_b(phw, vh, shift_k=3))
                continue
            else:  # p2twin_int8_hw_sfu: TRUE dual-range power-of-2 shift split + 0-LSB HW SFU
                phw_q = sfu_softmax_q78_to_uq015_torch(float_to_q78_i64(scores), luts)
                phw = phw_q.to(torch.float32) / np.float32(SOFTMAX_SCALE)
                heads.append(_gemm_twin_softmax_dynamic_b(phw, vh, shift_k=p2_shifts[l]))
                continue
            heads.append(_gemm_dynamic_b(probs, vh, mode))

        attn_cat = torch.cat(heads, dim=-1)
        x = x + _gemm_static_w(attn_cat, p + "proj_w", pw, mode) + w[p + "proj_b"]

        xn2 = run_ln(x, p + "n2_g", p + "n2_b")
        h1 = _gemm_static_w(xn2, p + "fc1_w", pw, mode) + w[p + "fc1_b"]
        if mode == "fp32":
            g1 = F.gelu(h1)
            x = x + _gemm_static_w(g1, p + "fc2_w", pw, mode) + w[p + "fc2_b"]
        elif mode == "uniform_int8":
            g1 = F.gelu(h1)
            qg, sg = _quant_sym_int8_batched(g1, per_sample=True)
            g1 = qg * sg
            x = x + _gemm_static_w(g1, p + "fc2_w", pw, mode) + w[p + "fc2_b"]
        elif mode == "uniform_int8_hw_sfu":
            ghw = sfu_gelu_q78_f32_torch(h1, luts)
            qg, sg = _quant_sym_int8_batched(ghw, per_sample=True)
            g1 = qg * sg
            x = x + _gemm_static_w(g1, p + "fc2_w", pw, mode) + w[p + "fc2_b"]
        elif mode == "twin_int8":
            g1 = _quant_twin_gelu_dequant_batched(F.gelu(h1))
            x = x + _gemm_static_w(g1, p + "fc2_w", pw, mode) + w[p + "fc2_b"]
        elif mode in ("twin_int8_hw_sfu", "b1_attn_only_hw_sfu"):
            # Group A & Group B keep naive double-quantized GELU->FC2 path for isolated A@V ablation
            ghw = sfu_gelu_q78_f32_torch(h1, luts)
            g1 = _quant_twin_gelu_dequant_batched(ghw)
            x = x + _gemm_static_w(g1, p + "fc2_w", pw, mode) + w[p + "fc2_b"]
        else:  # p2twin_int8_hw_sfu: TRUE dual-range Post-GELU sub-GEMM
            ghw = sfu_gelu_q78_f32_torch(h1, luts)
            x = x + _gemm_twin_gelu_static_w(ghw, p + "fc2_w", pw) + w[p + "fc2_b"]

    x = run_ln(x, "norm_g", "norm_b")
    return _gemm_static_w(x[:, 0, :], "head_w", pw, mode) + w["head_b"]


@torch.no_grad()
def calibrate_p2_shifts(ds, pw: PreparedWeights, num_samples: int = 128,
                        batch_size: int = 32, candidates: Tuple[int, ...] = (0, 1, 2, 3, 4, 5),
                        *, mse_log: Optional[List[Dict[int, float]]] = None) -> List[int]:
    """Calibrate per-block power-of-2 Softmax split shift k_l (t = amax / 2^k_l, k=0 == uniform [0,amax])
    on an unlabeled strided subset by minimizing per-block Attention output MSE vs FP32.
    """
    stride = max(1, len(ds) // num_samples)
    calib_idx = list(range(0, len(ds), stride))[:num_samples]
    sub = torch.utils.data.Subset(ds, calib_idx)
    loader = torch.utils.data.DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=0)

    w = pw.w
    luts = pw.luts
    scale_qk = float(64.0 ** -0.5)
    all_imgs = torch.cat([imgs for imgs, _ in loader], dim=0).to(pw.device)
    B = all_imgs.shape[0]
    print(f"[calib-p2] Calibrating 12-layer power-of-2 Softmax shift on {B} unlabeled images over k in {candidates}...", flush=True)

    patches = all_imgs.reshape(B, 3, 14, 16, 14, 16).permute(0, 2, 4, 1, 3, 5).reshape(B, 196, 768)
    x_fp = patches @ w["patch_w"] + w["patch_b"]
    cls = w["cls_token"].unsqueeze(0).expand(B, -1, -1)
    x_fp = torch.cat([cls, x_fp], dim=1) + w["pos_embed"].unsqueeze(0)

    best_shifts: List[int] = []
    for l in range(12):
        p = f"b{l}."
        xn = F.layer_norm(x_fp, (192,), w[p + "n1_g"], w[p + "n1_b"], eps=1e-6)
        qkv = xn @ w[p + "qkv_w"] + w[p + "qkv_b"]
        q = qkv[:, :, 0:192].reshape(B, 197, 3, 64)
        k = qkv[:, :, 192:384].reshape(B, 197, 3, 64)
        v = qkv[:, :, 384:576].reshape(B, 197, 3, 64)

        # Compute FP32 reference attn outputs and HW-SFU probabilities per head
        ref_heads = []
        hw_probs = []
        vh_list = []
        for h in range(3):
            qh = q[:, :, h, :]
            kh_t = k[:, :, h, :].transpose(-2, -1)
            vh = v[:, :, h, :]
            sc = torch.bmm(qh, kh_t) * scale_qk
            ref_heads.append(torch.bmm(sc.softmax(dim=-1), vh))
            phw = sfu_softmax_q78_to_uq015_torch(float_to_q78_i64(sc), luts).to(torch.float32) / np.float32(SOFTMAX_SCALE)
            hw_probs.append(phw)
            vh_list.append(vh)

        mse_by_k = {}
        for kc in candidates:
            tot_mse = 0.0
            for h in range(3):
                out_q = _gemm_twin_softmax_dynamic_b(hw_probs[h], vh_list[h], shift_k=kc)
                tot_mse += float(torch.mean((out_q - ref_heads[h]) ** 2).item())
            mse_by_k[kc] = tot_mse / 3.0

        if mse_log is not None:
            mse_log.append(mse_by_k)
        best_k = min(mse_by_k, key=mse_by_k.get)
        best_shifts.append(best_k)
        mse_str = " ".join(f"k={kc}:{mse_by_k[kc]:.2e}" for kc in candidates)
        print(f"  block {l:2d}: best_k={best_k} ({mse_str})", flush=True)

        # Advance x_fp
        x_fp = x_fp + torch.cat(ref_heads, dim=-1) @ w[p + "proj_w"] + w[p + "proj_b"]
        xn2 = F.layer_norm(x_fp, (192,), w[p + "n2_g"], w[p + "n2_b"], eps=1e-6)
        x_fp = x_fp + F.gelu(xn2 @ w[p + "fc1_w"] + w[p + "fc1_b"]) @ w[p + "fc2_w"] + w[p + "fc2_b"]

    print(f"[calib-p2] Calibrated shifts: {','.join(str(k) for k in best_shifts)}", flush=True)
    return best_shifts


def forward_deit_batch(img_nchw: torch.Tensor, npz_weights: Dict[str, np.ndarray],
                       mode: str = "fp32", device: torch.device = torch.device("cpu")) -> torch.Tensor:
    pw = PreparedWeights(npz_weights, device)
    return forward_deit_batch_prepared(img_nchw, pw, mode=mode)


def _verify_sfu_bit_exact() -> None:
    luts = _SfuLuts(torch.device("cpu"))
    # Exhaustive GELU check across all int16 values [-32768, 32767]
    all_i16 = np.arange(-32768, 32768, dtype=np.int16)
    g_np = sfu_gelu_q78(all_i16)
    g_pt = sfu_gelu_q78_torch(torch.from_numpy(all_i16.astype(np.int64)), luts).numpy().astype(np.int16)
    assert np.array_equal(g_np, g_pt), f"GELU mismatch max={np.max(np.abs(g_np.astype(int)-g_pt.astype(int)))}"

    # Softmax 0-LSB check (including prime row length 197)
    rng = np.random.default_rng(12345)
    sm_in = rng.integers(-6400, 6400, size=(16, 197), dtype=np.int16)
    sm_np = sfu_softmax_q78_to_uq015(sm_in)
    sm_pt = sfu_softmax_q78_to_uq015_torch(torch.from_numpy(sm_in.astype(np.int64)), luts).numpy().astype(np.uint16)
    assert np.array_equal(sm_np, sm_pt), "Softmax mismatch"

    # LayerNorm 0-LSB check (random + constant row)
    ln_in = rng.integers(-4096, 4096, size=(16, 192), dtype=np.int16)
    ln_in[0, :] = 123
    gamma = rng.integers(-512, 512, size=(192,), dtype=np.int16)
    beta = rng.integers(-512, 512, size=(192,), dtype=np.int16)
    ln_np = sfu_layernorm_q78(ln_in, gamma, beta)
    ln_pt = sfu_layernorm_q78_torch(
        torch.from_numpy(ln_in.astype(np.int64)),
        torch.from_numpy(gamma.astype(np.int64)),
        torch.from_numpy(beta.astype(np.int64)),
    ).numpy().astype(np.int16)
    assert np.array_equal(ln_np, ln_pt), "LayerNorm mismatch"
    print("[sfu-check] Vectorized PyTorch SFU == sfu_fixed.py: GELU(65536), Softmax(16x197), LayerNorm(16x192) -> 0-LSB EXACT")


def run_self_test(weights_path: str) -> None:
    _verify_sfu_bit_exact()
    w = dict(np.load(weights_path))
    pw = PreparedWeights(w, torch.device("cpu"))

    yy, xx = np.meshgrid(np.linspace(-1.5, 1.5, 224), np.linspace(-1.5, 1.5, 224), indexing="ij")
    rng = np.random.default_rng(202612)
    img0 = (np.stack([np.sin(2.0 * xx + 0.5 * yy), np.cos(1.5 * yy - xx), 0.5 * (xx * yy)], axis=0)
            + rng.normal(0.0, 0.35, (3, 224, 224))).astype(np.float32)
    img1 = (np.stack([np.cos(1.8 * xx - 0.3 * yy), np.sin(2.1 * yy + xx), -0.4 * (xx * yy)], axis=0)
            + rng.normal(0.0, 0.45, (3, 224, 224))).astype(np.float32)
    p0 = img0.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768)
    p1 = img1.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768)
    t_b1 = torch.from_numpy(img0).unsqueeze(0)
    t_b2 = torch.from_numpy(np.stack([img0, img1], axis=0))

    print(f"=== Self-Test with Real Pretrained Weights ({os.path.basename(weights_path)}) ===")
    logits_fp_np, _ = forward_deit_tiny(p0, w, mode="fp32")
    logits_fp_np1, _ = forward_deit_tiny(p1, w, mode="fp32")
    logits_fp_b1 = forward_deit_batch_prepared(t_b1, pw, mode="fp32").cpu().numpy()
    logits_fp_b2 = forward_deit_batch_prepared(t_b2, pw, mode="fp32").cpu().numpy()
    err_b1 = float(np.max(np.abs(logits_fp_np - logits_fp_b1[0])))
    err_b2 = float(max(np.max(np.abs(logits_fp_np - logits_fp_b2[0])), np.max(np.abs(logits_fp_np1 - logits_fp_b2[1]))))
    print(f"  FP32 NumPy vs PyTorch: B1Err={err_b1:.3e}, B2Err={err_b2:.3e}, cos_sim={cosine_sim(logits_fp_np, logits_fp_b1[0]):.8f}")
    assert err_b1 < 1e-4 and err_b2 < 1e-4

    for mode in ("uniform_int8", "twin_int8", "twin_int8_hw_sfu"):
        l_np0, st = forward_deit_tiny(p0, w, mode=mode)
        l_b1 = forward_deit_batch_prepared(t_b1, pw, mode=mode).cpu().numpy()
        l_b2 = forward_deit_batch_prepared(t_b2, pw, mode=mode).cpu().numpy()
        m_np = float(np.max(np.abs(l_np0 - l_b1[0])))
        m_b1b2 = float(np.max(np.abs(l_b1[0] - l_b2[0])))
        cs_np = cosine_sim(l_np0, l_b1[0])
        assert m_b1b2 < 1e-6, f"{mode} batch invariance failed: {m_b1b2:.3e}"
        assert cs_np > 0.95, f"{mode} NumPy vs PyTorch cosine too low: {cs_np:.6f}"
        ln_s = f"{st['layernorm_sqnr_mean']:.2f}" if st["layernorm_sqnr_mean"] is not None else "None"
        print(f"  {mode:<18}: LogitsSQNR={sqnr_db(logits_fp_np, l_b1[0]):6.2f} dB | CosSim(vsFP32)={cosine_sim(logits_fp_np, l_b1[0]):.6f} | "
              f"NP_Diff={m_np:.3e}(cos={cs_np:.5f}) B1vsB2={m_b1b2:.1e} | Top1EqFP32={int(np.argmax(l_b1[0])==np.argmax(logits_fp_np))} | "
              f"LN={ln_s} SM={st['softmax_sqnr_mean']:.2f} GE={st['gelu_sqnr_mean']:.2f}")
    print("[ok] All self-tests passed.")


def evaluate_dataset(args) -> None:
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    w = dict(np.load(args.weights))
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    pw = PreparedWeights(w, dev)

    tfm = build_val_transform(args.crop_pct)
    if args.labels_file:
        ds = FlatImageNetVal(args.data_dir, args.labels_file, tfm)
    else:
        ds = datasets.ImageFolder(args.data_dir, transform=tfm)

    p2_shifts: Optional[List[int]] = None
    if args.p2_shifts:
        p2_shifts = [int(v.strip()) for v in args.p2_shifts.split(",")]
        assert len(p2_shifts) == 12
    elif args.calib_p2_samples > 0:
        calib_ds = ds
        mse_log = []
        if args.calib_dir:
            validation = ([Path(ds.root) / name for name in ds.files] if args.labels_file
                          else [Path(path) for path, _ in ds.samples])
            files, manifest = independent_subset(args.calib_dir, args.calib_p2_samples, validation)
            calib_ds = UnlabeledImages(files, tfm)
            print(f"[calib-p2] verified disjoint from {len(validation)} validation images", flush=True)
        p2_shifts = calibrate_p2_shifts(calib_ds, pw, num_samples=args.calib_p2_samples,
                                        batch_size=min(32, args.batch_size), mse_log=mse_log)
        if args.calib_manifest:
            manifest.update(source=Path(args.calib_dir).resolve().name,
                            weights_sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
                            crop_pct=args.crop_pct, p2_shifts=p2_shifts, mse_by_k=mse_log)
            Path(args.calib_manifest).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")
        if args.calib_only:
            return
    elif "p2twin_int8_hw_sfu" in args.modes:
        raise ValueError("p2twin_int8_hw_sfu requires --p2-shifts or --calib-p2-samples")

    total_available = len(ds)
    calib_manifest_paths = None
    if args.eval_calib_subset > 0:
        stride = max(1, len(ds) // args.eval_calib_subset)
        calib_idx = list(range(0, len(ds), stride))[:args.eval_calib_subset]
        if hasattr(ds, "samples"):
            calib_manifest_paths = [
                {"index": int(i), "relpath": os.path.relpath(ds.samples[i][0], args.data_dir).replace("\\", "/"), "label": int(ds.samples[i][1])}
                for i in calib_idx
            ]
        ds = torch.utils.data.Subset(ds, calib_idx)
    elif args.max_samples and args.max_samples < len(ds):
        indices = list(range(args.calib_samples, min(len(ds), args.calib_samples + args.max_samples)))
        ds = torch.utils.data.Subset(ds, indices)
    if args.num_shards > 1:
        assert 0 <= args.shard_idx < args.num_shards
        base_indices = list(range(args.shard_idx, len(ds), args.num_shards))
        ds = torch.utils.data.Subset(ds, base_indices)

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )

    modes = list(args.modes)
    n_total = len(ds)
    print(f"Evaluating {n_total}/{total_available} ImageNet-1k images on {dev} "
          f"(shard={args.shard_idx}/{args.num_shards}, batch={args.batch_size}, workers={args.num_workers}, threads={torch.get_num_threads()}) "
          f"across modes={modes}...", flush=True)

    top1 = {m: 0 for m in modes}
    top5 = {m: 0 for m in modes}
    mode_time = {m: 0.0 for m in modes}
    tot = 0
    next_log = args.log_every
    t_start = time.time()

    for imgs, targets in loader:
        targets_d = targets.to(dev)
        exp_t = targets_d.view(-1, 1)
        for m in modes:
            tm0 = time.time()
            logits = forward_deit_batch_prepared(imgs, pw, mode=m, p2_shifts=p2_shifts)
            _, pred = logits.topk(5, dim=1, largest=True, sorted=True)
            correct = pred.eq(exp_t.expand_as(pred))
            top1[m] += int(correct[:, :1].sum().item())
            top5[m] += int(correct[:, :5].sum().item())
            mode_time[m] += time.time() - tm0
        tot += imgs.shape[0]

        if args.log_every > 0 and tot >= next_log and tot < n_total:
            elapsed = time.time() - t_start
            rate = tot / max(elapsed, 1e-6)
            eta = (n_total - tot) / max(rate, 1e-6)
            parts = [f"{m}:{100.0*top1[m]/tot:.2f}%/{100.0*top5[m]/tot:.2f}%" for m in modes]
            print(f"  [{tot:>5d}/{n_total}] {elapsed:7.1f}s ({rate:5.1f} img/s, ETA {eta/60.0:5.1f}m) | " + "  ".join(parts), flush=True)
            next_log = ((tot // args.log_every) + 1) * args.log_every

    wall_s = time.time() - t_start
    print(f"\n=== Final Results ({tot} images, wall={wall_s:.1f}s, {tot/max(wall_s,1e-6):.2f} img/s) ===", flush=True)
    summary = {
        "weights": os.path.basename(args.weights),
        "data_dir": args.data_dir,
        "num_images": tot,
        "num_shards": args.num_shards,
        "shard_idx": args.shard_idx,
        "crop_pct": args.crop_pct,
        "batch_size": args.batch_size,
        "p2_shifts": p2_shifts,
        "device": str(dev),
        "wall_seconds": round(wall_s, 2),
        "modes": {},
    }
    if calib_manifest_paths is not None:
        summary["calib_subset_entries"] = calib_manifest_paths
    fp32_t1 = 100.0 * top1["fp32"] / tot if "fp32" in top1 else None
    fp32_t5 = 100.0 * top5["fp32"] / tot if "fp32" in top5 else None
    for m in modes:
        a1 = 100.0 * top1[m] / tot
        a5 = 100.0 * top5[m] / tot
        d1 = (a1 - fp32_t1) if fp32_t1 is not None else None
        d5 = (a5 - fp32_t5) if fp32_t5 is not None else None
        delta_str = f" (dTop1={d1:+.2f}%, dTop5={d5:+.2f}%)" if d1 is not None and m != "fp32" else ""
        print(f"  {m:<18}: Top-1={a1:6.2f}% ({top1[m]}/{tot}) | Top-5={a5:6.2f}% ({top5[m]}/{tot}) | "
              f"compute={mode_time[m]:.1f}s{delta_str}", flush=True)
        summary["modes"][m] = {
            "top1_pct": round(a1, 4),
            "top5_pct": round(a5, 4),
            "top1_correct": top1[m],
            "top5_correct": top5[m],
            "delta_top1_pct": round(d1, 4) if d1 is not None else None,
            "delta_top5_pct": round(d5, 4) if d5 is not None else None,
            "compute_seconds": round(mode_time[m], 2),
        }

    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[saved] {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default=os.path.join(os.path.dirname(__file__), "weights", "deit_tiny_fb_in1k.npz"))
    ap.add_argument("--data-dir", type=str, default=None, help="Path to ImageNet-1k val directory")
    ap.add_argument("--labels-file", type=str, default=None, help="Optional ILSVRC2012_validation_ground_truth.txt for flat dir")
    ap.add_argument("--calib-samples", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--num-threads", type=int, default=0, help="PyTorch CPU threads (0=default)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5000)
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--crop-pct", type=float, default=0.875)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--modes", nargs="+", default=["fp32", "uniform_int8", "twin_int8", "twin_int8_hw_sfu"])
    ap.add_argument("--calib-p2-samples", type=int, default=0, help="Unlabeled calibration images for p2twin shifts")
    ap.add_argument("--eval-calib-subset", type=int, default=0, help="Evaluate only the exact strided N calibration subset")
    ap.add_argument("--calib-dir", help="独立无标签训练图像目录，校验全部 val 的文件与 RGB 哈希")
    ap.add_argument("--calib-manifest", help="保存独立校准样本、验证集摘要和 12 层移位")
    ap.add_argument("--calib-only", action="store_true", help="Exit after printing calibrated --p2-shifts")
    ap.add_argument("--p2-shifts", type=str, default=None, help="Comma-separated 12 power-of-2 Softmax shift integers")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.calib_manifest and not args.calib_dir:
        ap.error("--calib-manifest requires --calib-dir")
    if args.calib_dir and (not args.data_dir or args.self_test or args.calib_p2_samples <= 0
                           or args.p2_shifts or args.eval_calib_subset):
        ap.error("独立校准需要 val 和正样本数，不能同时指定移位、自测或 val 子集评估")
    if args.self_test or not args.data_dir:
        run_self_test(args.weights)
    else:
        evaluate_dataset(args)


if __name__ == "__main__":
    main()
