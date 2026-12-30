"""B7 同口径 NumPy 参考。由 NPZ 独立计算，不读取 ARM 的中间值。"""
import numpy as np

from deit_tiny_quant import quant_sym_int8
from sfu_fixed import (float_to_q78, q78_to_float, sfu_gelu_q78, sfu_layernorm_q78,
                       sfu_softmax_q78_to_uq015, uq015_to_float)


def round_arm(x):
    return np.trunc(x + np.copysign(np.float32(0.5), x))


def activation(x):
    peak = np.max(np.abs(x))
    scale = np.float32(peak if peak > 1e-12 else 1) / np.float32(127)
    return round_arm(x * (np.float32(1) / scale)).clip(-127, 127), scale


def q78(x):
    return round_arm(x * np.float32(256)).clip(-32768, 32767).astype(np.int16)


def requant(acc, scale):
    shift = 30
    factor = np.float32(scale * np.float32(256))
    if not 0 < factor < 65536:
        raise ValueError("重定标系数越界")
    while factor >= 1:
        factor *= np.float32(0.5)
        shift -= 1
    mult = int(factor * np.float32(1 << 30) + np.float32(0.5))
    value = (acc.astype(np.int64) * mult + (1 << (shift - 1))) >> shift
    return value.clip(-32768, 32767).astype(np.int16)


def arm_logits(patches, weights, fused):
    w = {k: v.astype(np.float32) for k, v in weights.items()}

    def linear(x, name):
        a, sa = activation(x)
        b, sb = quant_sym_int8(weights[name + "_w"], axis=None if name.endswith("fc1") else 0)
        # K <= 768，整数累加绝对值小于 2^24。
        acc = a @ b.astype(np.float32)
        bias = w[name + "_b"]
        if fused and name.endswith("fc1"):
            scale = sa * np.float32(sb)
            return requant(acc + round_arm(bias / scale), scale)
        return acc * sa * sb.astype(np.float32) + bias

    def norm(x, name):
        y = sfu_layernorm_q78(q78(x), float_to_q78(weights[name + "_g"]),
                               float_to_q78(weights[name + "_b"]))
        return q78_to_float(y)

    x = np.vstack([w["cls_token"], linear(patches, "patch")]) + w["pos_embed"]
    for layer in range(12):
        p = f"b{layer}."
        qkv = linear(norm(x, p + "n1"), p + "qkv").reshape(197, 3, 3, 64)
        heads = []
        for h in range(3):
            q, sq = activation(qkv[:, 0, h])
            k, sk = activation(qkv[:, 1, h])
            v, sv = activation(qkv[:, 2, h])
            acc = q @ k.T
            scale = sq * sk * np.float32(0.125)
            scores = requant(acc, scale) if fused else q78(acc * scale)
            a, sa = activation(uq015_to_float(sfu_softmax_q78_to_uq015(scores)))
            heads.append((a @ v) * (sa * sv))
        x += linear(np.hstack(heads), p + "proj")
        fc1 = linear(norm(x, p + "n2"), p + "fc1")
        gelu = sfu_gelu_q78(fc1 if fused else q78(fc1))
        x += linear(q78_to_float(gelu), p + "fc2")
    return linear(norm(x[:1], "norm"), "head").ravel()
