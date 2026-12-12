"""ImageNet-1k validation & PTQ/HW-SFU accuracy evaluation pipeline for DeiT-Tiny.

Supports:
- Standard torchvision ImageFolder layout (--data-dir <path>/val with 1000 synset dirs)
- Flat val directory with --labels-file <ILSVRC2012_validation_ground_truth.txt>
- Modes: fp32 | uniform_int8 | twin_int8 | twin_int8_hw_sfu
- --self-test mode when ImageNet-1k validation images are not present locally:
  verifies batched PyTorch evaluator == pure-NumPy forward_deit_tiny on real
  timm/deit_tiny_patch16_224.fb_in1k weights across all quantization modes.
"""
import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

from deit_tiny_quant import (
    cosine_sim,
    forward_deit_tiny,
    quant_sym_int8,
    quant_twin_gelu_dequant,
    quant_twin_softmax_dequant,
    sqnr_db,
)
from sfu_fixed import (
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


def _int8_gemm_torch(a: torch.Tensor, b: torch.Tensor, per_col_b: bool = True) -> torch.Tensor:
    """Symmetric INT8xINT8->INT32 matmul in PyTorch matching deit_tiny_quant.int8_gemm."""
    amax_a = a.abs().max()
    sa = (amax_a / 127.0) if amax_a > 1e-12 else torch.tensor(1.0 / 127.0, device=a.device, dtype=a.dtype)
    qa = torch.clamp(torch.round(a / sa), -127, 127)

    if per_col_b:
        amax_b = b.abs().amax(dim=0, keepdim=True)
        sb = torch.where(amax_b > 1e-12, amax_b / 127.0, torch.full_like(amax_b, 1.0 / 127.0))
    else:
        amax_b = b.abs().max()
        sb = (amax_b / 127.0) if amax_b > 1e-12 else torch.tensor(1.0 / 127.0, device=b.device, dtype=b.dtype)
    qb = torch.clamp(torch.round(b / sb), -127, 127)

    acc = qa @ qb
    return acc * sa * sb


def _run_gemm_batch(a: torch.Tensor, b: torch.Tensor, mode: str, per_col_b: bool = True) -> torch.Tensor:
    if mode == "fp32":
        return a @ b
    if a.ndim == 2:
        return _int8_gemm_torch(a, b, per_col_b=per_col_b)
    # Batched (B, M, K) @ (K, N) or (B, M, K) @ (B, K, N)
    outs = []
    for i in range(a.shape[0]):
        bi = b if b.ndim == 2 else b[i]
        outs.append(_int8_gemm_torch(a[i], bi, per_col_b=per_col_b))
    return torch.stack(outs, dim=0)


@torch.no_grad()
def forward_deit_batch(img_nchw: torch.Tensor, npz_weights: Dict[str, np.ndarray],
                       mode: str = "fp32", device: torch.device = torch.device("cpu")) -> torch.Tensor:
    assert mode in ("fp32", "uniform_int8", "twin_int8", "twin_int8_hw_sfu")
    w = {k: torch.from_numpy(v).to(device) for k, v in npz_weights.items()}
    B = img_nchw.shape[0]
    patches = img_nchw.to(device).reshape(B, 3, 14, 16, 14, 16).permute(0, 2, 4, 1, 3, 5).reshape(B, 196, 768)

    x = _run_gemm_batch(patches, w["patch_w"], mode, per_col_b=True) + w["patch_b"]
    cls = w["cls_token"].unsqueeze(0).expand(B, -1, -1)
    x = torch.cat([cls, x], dim=1) + w["pos_embed"].unsqueeze(0)

    def run_ln(inp: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if mode == "twin_int8_hw_sfu":
            g_q = float_to_q78(g.cpu().numpy())
            b_q = float_to_q78(b.cpu().numpy())
            out_list = []
            for bi in range(inp.shape[0]):
                xi_q = float_to_q78(inp[bi].cpu().numpy())
                out_list.append(q78_to_float(sfu_layernorm_q78(xi_q, g_q, b_q)))
            return torch.from_numpy(np.stack(out_list, axis=0)).to(device)
        return F.layer_norm(inp, (192,), g, b, eps=1e-6)

    for l in range(12):
        p = f"b{l}."
        xn = run_ln(x, w[p + "n1_g"], w[p + "n1_b"])
        qkv = _run_gemm_batch(xn, w[p + "qkv_w"], mode, per_col_b=True) + w[p + "qkv_b"]
        q = qkv[:, :, 0:192].reshape(B, 197, 3, 64)
        k = qkv[:, :, 192:384].reshape(B, 197, 3, 64)
        v = qkv[:, :, 384:576].reshape(B, 197, 3, 64)

        heads = []
        for h in range(3):
            qh = q[:, :, h, :]
            kh_t = k[:, :, h, :].transpose(-2, -1)
            vh = v[:, :, h, :]
            scores = _run_gemm_batch(qh, kh_t, mode, per_col_b=False) * (64.0 ** -0.5)
            probs = scores.softmax(dim=-1)
            if mode == "uniform_int8":
                out_p = []
                for bi in range(B):
                    qp, sp = quant_sym_int8(probs[bi].cpu().numpy(), axis=None)
                    out_p.append(qp.astype(np.float32) * float(sp))
                probs = torch.from_numpy(np.stack(out_p, axis=0)).to(device)
            elif mode == "twin_int8":
                out_p = [quant_twin_softmax_dequant(probs[bi].cpu().numpy())[0] for bi in range(B)]
                probs = torch.from_numpy(np.stack(out_p, axis=0)).to(device)
            elif mode == "twin_int8_hw_sfu":
                out_p = []
                for bi in range(B):
                    phw = uq015_to_float(sfu_softmax_q78_to_uq015(float_to_q78(scores[bi].cpu().numpy())))
                    out_p.append(quant_twin_softmax_dequant(phw)[0])
                probs = torch.from_numpy(np.stack(out_p, axis=0)).to(device)
            heads.append(_run_gemm_batch(probs, vh, mode, per_col_b=False))

        attn_cat = torch.cat(heads, dim=-1)
        x = x + _run_gemm_batch(attn_cat, w[p + "proj_w"], mode, per_col_b=True) + w[p + "proj_b"]

        xn2 = run_ln(x, w[p + "n2_g"], w[p + "n2_b"])
        h1 = _run_gemm_batch(xn2, w[p + "fc1_w"], mode, per_col_b=True) + w[p + "fc1_b"]
        g1 = F.gelu(h1)
        if mode == "uniform_int8":
            out_g = []
            for bi in range(B):
                qg, sg = quant_sym_int8(g1[bi].cpu().numpy(), axis=None)
                out_g.append(qg.astype(np.float32) * float(sg))
            g1 = torch.from_numpy(np.stack(out_g, axis=0)).to(device)
        elif mode == "twin_int8":
            out_g = [quant_twin_gelu_dequant(g1[bi].cpu().numpy()) for bi in range(B)]
            g1 = torch.from_numpy(np.stack(out_g, axis=0)).to(device)
        elif mode == "twin_int8_hw_sfu":
            out_g = []
            for bi in range(B):
                ghw = q78_to_float(sfu_gelu_q78(float_to_q78(h1[bi].cpu().numpy())))
                out_g.append(quant_twin_gelu_dequant(ghw))
            g1 = torch.from_numpy(np.stack(out_g, axis=0)).to(device)
        x = x + _run_gemm_batch(g1, w[p + "fc2_w"], mode, per_col_b=True) + w[p + "fc2_b"]

    x = run_ln(x, w["norm_g"], w["norm_b"])
    return _run_gemm_batch(x[:, 0, :], w["head_w"], mode, per_col_b=True) + w["head_b"]


def run_self_test(weights_path: str) -> None:
    w = dict(np.load(weights_path))
    yy, xx = np.meshgrid(np.linspace(-1.5, 1.5, 224), np.linspace(-1.5, 1.5, 224), indexing="ij")
    rng = np.random.default_rng(202612)
    img = (np.stack([np.sin(2.0 * xx + 0.5 * yy), np.cos(1.5 * yy - xx), 0.5 * (xx * yy)], axis=0)
           + rng.normal(0.0, 0.35, (3, 224, 224))).astype(np.float32)
    patches = img.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768)
    img_t = torch.from_numpy(img).unsqueeze(0)

    print(f"=== Self-Test with Real Pretrained Weights ({os.path.basename(weights_path)}) ===")
    logits_fp_np, _ = forward_deit_tiny(patches, w, mode="fp32")
    logits_fp_pt = forward_deit_batch(img_t, w, mode="fp32").cpu().numpy()
    err_fp = float(np.max(np.abs(logits_fp_np - logits_fp_pt)))
    print(f"  FP32 NumPy vs PyTorch Batch: max_abs_err={err_fp:.3e}, cos_sim={cosine_sim(logits_fp_np, logits_fp_pt):.8f}")
    assert err_fp < 1e-4

    for mode in ("uniform_int8", "twin_int8", "twin_int8_hw_sfu"):
        l_np, st = forward_deit_tiny(patches, w, mode=mode)
        l_pt = forward_deit_batch(img_t, w, mode=mode).cpu().numpy()
        match_err = float(np.max(np.abs(l_np - l_pt)))
        print(f"  {mode:<18}: LogitsSQNR={sqnr_db(logits_fp_np, l_np):6.2f} dB | CosSim={cosine_sim(logits_fp_np, l_np):.6f} | "
              f"BatchMatchErr={match_err:.3e} | Top1EqFP32={int(np.argmax(l_np)==np.argmax(logits_fp_np))} | "
              f"LN={st['layernorm_sqnr_mean']} SM={st['softmax_sqnr_mean']:.2f} GE={st['gelu_sqnr_mean']:.2f}")
    print("[note] Local ImageNet-1k validation dataset not present; pass --data-dir <imagenet_val_dir> for Top-1/Top-5 evaluation.")


def evaluate_dataset(args) -> None:
    w = dict(np.load(args.weights))
    tfm = build_val_transform(args.crop_pct)
    if args.labels_file:
        ds = FlatImageNetVal(args.data_dir, args.labels_file, tfm)
    else:
        ds = datasets.ImageFolder(args.data_dir, transform=tfm)

    if args.max_samples and args.max_samples < len(ds):
        indices = list(range(args.calib_samples, min(len(ds), args.calib_samples + args.max_samples)))
        ds = torch.utils.data.Subset(ds, indices)

    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Evaluating {len(ds)} ImageNet images on {dev} across modes={args.modes}...")

    results: Dict[str, Tuple[float, float, float]] = {}
    for mode in args.modes:
        top1 = 0
        top5 = 0
        tot = 0
        t0 = time.time()
        for imgs, targets in loader:
            logits = forward_deit_batch(imgs, w, mode=mode, device=dev)
            _, pred = logits.topk(5, dim=1, largest=True, sorted=True)
            targets = targets.to(dev)
            correct = pred.eq(targets.view(-1, 1).expand_as(pred))
            top1 += int(correct[:, :1].sum().item())
            top5 += int(correct[:, :5].sum().item())
            tot += imgs.shape[0]
        dt = time.time() - t0
        acc1 = 100.0 * top1 / tot
        acc5 = 100.0 * top5 / tot
        results[mode] = (acc1, acc5, dt)
        print(f"  {mode:<18}: Top-1={acc1:6.2f}% | Top-5={acc5:6.2f}% | {tot} imgs in {dt:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default=os.path.join(os.path.dirname(__file__), "weights", "deit_tiny_fb_in1k.npz"))
    ap.add_argument("--data-dir", type=str, default=None, help="Path to ImageNet-1k val directory")
    ap.add_argument("--labels-file", type=str, default=None, help="Optional ILSVRC2012_validation_ground_truth.txt for flat dir")
    ap.add_argument("--calib-samples", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--crop-pct", type=float, default=0.875)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--modes", nargs="+", default=["fp32", "uniform_int8", "twin_int8", "twin_int8_hw_sfu"])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test or not args.data_dir:
        run_self_test(args.weights)
    else:
        evaluate_dataset(args)


if __name__ == "__main__":
    main()
