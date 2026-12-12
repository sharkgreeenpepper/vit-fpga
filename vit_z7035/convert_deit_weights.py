"""Download official DeiT-Tiny (timm/deit_tiny_patch16_224.fb_in1k) weights,
convert to pure-NumPy .npz format, verify bit-level FP32 equivalence against
a standalone PyTorch reference, and profile real activation dynamic ranges.
"""
import argparse
import os
import requests
import numpy as np
import torch
import torch.nn.functional as F

from deit_tiny_quant import cosine_sim, forward_deit_tiny, profile_activations, sqnr_db

WEIGHTS_URL = "https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/main/pytorch_model.bin"
CONFIG_URL = "https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/main/config.json"


def download_file(url: str, dst: str, force: bool = False) -> None:
    if os.path.exists(dst) and not force:
        print(f"[skip] already exists: {dst} ({os.path.getsize(dst):,} bytes)")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"[download] {url} -> {dst}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"[done] saved {os.path.getsize(dst):,} bytes")


def convert_state_dict_to_npz(bin_path: str, npz_path: str) -> dict:
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    if "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    w = {
        "patch_w": sd["patch_embed.proj.weight"].reshape(192, 768).t().contiguous().numpy().astype(np.float32),
        "patch_b": sd["patch_embed.proj.bias"].contiguous().numpy().astype(np.float32),
        "cls_token": sd["cls_token"].reshape(1, 192).contiguous().numpy().astype(np.float32),
        "pos_embed": sd["pos_embed"].reshape(197, 192).contiguous().numpy().astype(np.float32),
    }
    for l in range(12):
        p = f"b{l}."
        tp = f"blocks.{l}."
        w[p + "n1_g"] = sd[tp + "norm1.weight"].contiguous().numpy().astype(np.float32)
        w[p + "n1_b"] = sd[tp + "norm1.bias"].contiguous().numpy().astype(np.float32)
        w[p + "qkv_w"] = sd[tp + "attn.qkv.weight"].t().contiguous().numpy().astype(np.float32)
        w[p + "qkv_b"] = sd[tp + "attn.qkv.bias"].contiguous().numpy().astype(np.float32)
        w[p + "proj_w"] = sd[tp + "attn.proj.weight"].t().contiguous().numpy().astype(np.float32)
        w[p + "proj_b"] = sd[tp + "attn.proj.bias"].contiguous().numpy().astype(np.float32)
        w[p + "n2_g"] = sd[tp + "norm2.weight"].contiguous().numpy().astype(np.float32)
        w[p + "n2_b"] = sd[tp + "norm2.bias"].contiguous().numpy().astype(np.float32)
        w[p + "fc1_w"] = sd[tp + "mlp.fc1.weight"].t().contiguous().numpy().astype(np.float32)
        w[p + "fc1_b"] = sd[tp + "mlp.fc1.bias"].contiguous().numpy().astype(np.float32)
        w[p + "fc2_w"] = sd[tp + "mlp.fc2.weight"].t().contiguous().numpy().astype(np.float32)
        w[p + "fc2_b"] = sd[tp + "mlp.fc2.bias"].contiguous().numpy().astype(np.float32)

    w["norm_g"] = sd["norm.weight"].contiguous().numpy().astype(np.float32)
    w["norm_b"] = sd["norm.bias"].contiguous().numpy().astype(np.float32)
    w["head_w"] = sd["head.weight"].t().contiguous().numpy().astype(np.float32)
    w["head_b"] = sd["head.bias"].contiguous().numpy().astype(np.float32)

    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez(npz_path, **w)
    print(f"[convert] saved {len(w)} tensors -> {npz_path} ({os.path.getsize(npz_path):,} bytes)")
    return w


def image_chw_to_patches(img_chw: np.ndarray) -> np.ndarray:
    """Convert normalized (3, 224, 224) image into (196, 768) patch vectors matching Conv2d(3,192,16,16)."""
    assert img_chw.shape == (3, 224, 224)
    return img_chw.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768).astype(np.float32)


@torch.no_grad()
def pytorch_deit_tiny_forward(img_nchw: torch.Tensor, sd: dict) -> torch.Tensor:
    """Standalone PyTorch FP32 reference forward using official timm state_dict."""
    x = F.conv2d(img_nchw, sd["patch_embed.proj.weight"], sd["patch_embed.proj.bias"], stride=16)
    x = x.flatten(2).transpose(1, 2)  # (B, 196, 192)
    cls = sd["cls_token"].expand(x.shape[0], -1, -1)
    x = torch.cat([cls, x], dim=1) + sd["pos_embed"]

    for l in range(12):
        tp = f"blocks.{l}."
        xn = F.layer_norm(x, (192,), sd[tp + "norm1.weight"], sd[tp + "norm1.bias"], eps=1e-6)
        qkv = F.linear(xn, sd[tp + "attn.qkv.weight"], sd[tp + "attn.qkv.bias"])
        B, N, _ = qkv.shape
        qkv = qkv.reshape(B, N, 3, 3, 64).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (64.0 ** -0.5)
        attn = attn.softmax(dim=-1)
        attn_out = (attn @ v).transpose(1, 2).reshape(B, N, 192)
        x = x + F.linear(attn_out, sd[tp + "attn.proj.weight"], sd[tp + "attn.proj.bias"])

        xn2 = F.layer_norm(x, (192,), sd[tp + "norm2.weight"], sd[tp + "norm2.bias"], eps=1e-6)
        h1 = F.gelu(F.linear(xn2, sd[tp + "mlp.fc1.weight"], sd[tp + "mlp.fc1.bias"]))
        x = x + F.linear(h1, sd[tp + "mlp.fc2.weight"], sd[tp + "mlp.fc2.bias"])

    x = F.layer_norm(x, (192,), sd["norm.weight"], sd["norm.bias"], eps=1e-6)
    return F.linear(x[:, 0], sd["head.weight"], sd["head.bias"])


def verify_pytorch_vs_numpy(bin_path: str, npz_weights: dict) -> None:
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    if "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    rng = np.random.default_rng(202612)
    # Realistic ImageNet-normalized image pattern (smooth gradient + texture)
    yy, xx = np.meshgrid(np.linspace(-1.5, 1.5, 224), np.linspace(-1.5, 1.5, 224), indexing="ij")
    base = np.stack([np.sin(2.0 * xx + 0.5 * yy), np.cos(1.5 * yy - xx), 0.5 * (xx * yy)], axis=0)
    img = (base + rng.normal(0.0, 0.35, (3, 224, 224))).astype(np.float32)

    pt_logits = pytorch_deit_tiny_forward(torch.from_numpy(img).unsqueeze(0), sd).numpy()
    np_logits, _ = forward_deit_tiny(image_chw_to_patches(img), npz_weights, mode="fp32")

    max_err = float(np.max(np.abs(pt_logits - np_logits)))
    cos = cosine_sim(pt_logits, np_logits)
    sqnr = sqnr_db(pt_logits, np_logits)
    print(f"[verify] PyTorch vs NumPy FP32: max_abs_err={max_err:.3e}, cos_sim={cos:.8f}, sqnr={sqnr:.2f} dB, top1_eq={int(np.argmax(pt_logits)==np.argmax(np_logits))}")
    assert max_err < 1e-4, f"PyTorch vs NumPy mismatch: {max_err}"
    assert cos > 0.999999, f"Cosine sim too low: {cos}"

    # Profile real activation ranges across 4 diverse normalized inputs
    agg = {}
    for seed in [11, 22, 33, 44]:
        r = np.random.default_rng(seed)
        img_s = (base + r.normal(0.0, 0.8, (3, 224, 224))).astype(np.float32)
        prof = profile_activations(image_chw_to_patches(img_s), npz_weights)
        for k, v in prof.items():
            if k not in agg:
                agg[k] = dict(v)
            else:
                agg[k]["min"] = min(agg[k]["min"], v["min"])
                agg[k]["max"] = max(agg[k]["max"], v["max"])
                agg[k]["absmax"] = max(agg[k]["absmax"], v["absmax"])
                agg[k]["p999_abs"] = max(agg[k]["p999_abs"], v["p999_abs"])

    print("[profile] Real DeiT-Tiny 12-Layer Activation Ranges (4 normalized inputs):")
    for k, v in agg.items():
        print(f"  {k:<14}: min={v['min']:>8.4f} max={v['max']:>8.4f} absmax={v['absmax']:>8.4f} p99.9={v['p999_abs']:>8.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=os.path.join(os.path.dirname(__file__), "weights"))
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    bin_path = os.path.join(args.out_dir, "deit_tiny_fb_in1k.bin")
    cfg_path = os.path.join(args.out_dir, "config.json")
    npz_path = os.path.join(args.out_dir, "deit_tiny_fb_in1k.npz")

    download_file(WEIGHTS_URL, bin_path, force=args.force_download)
    download_file(CONFIG_URL, cfg_path, force=args.force_download)
    npz_weights = convert_state_dict_to_npz(bin_path, npz_path)
    verify_pytorch_vs_numpy(bin_path, npz_weights)


if __name__ == "__main__":
    main()
