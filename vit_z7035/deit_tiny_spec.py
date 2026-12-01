"""DeiT-Tiny (224x224, patch=16, batch=1) full-model GEMM operator specification
and exact INT8->INT32 golden vector generator for RTL verification.
"""
from dataclasses import dataclass
from typing import List
import math
import numpy as np
from baseline import tiled_matmul


@dataclass(frozen=True)
class GemmOp:
    name: str
    M: int
    K: int
    N: int
    count_per_infer: int
    category: str

    @property
    def macs_once(self) -> int:
        return self.M * self.K * self.N

    @property
    def total_macs(self) -> int:
        return self.macs_once * self.count_per_infer

    @property
    def ideal_bytes_once(self) -> int:
        # INT8 A + INT8 B + INT32 C
        return self.M * self.K + self.K * self.N + 4 * self.M * self.N


# DeiT-Tiny: image=224x224, patch=16 -> 196 patches + 1 CLS = 197 tokens
# embed_dim=192, depth=12, num_heads=3, head_dim=64, mlp_ratio=4 (768), num_classes=1000
DEIT_TINY_GEMMS: List[GemmOp] = [
    GemmOp("patch_embed",   196, 768,  192,  1, "stem"),
    GemmOp("attn_qkv",      197, 192,  576, 12, "attention"),
    GemmOp("attn_qk",       197,  64,  197, 36, "attention"),  # 12 blocks x 3 heads
    GemmOp("attn_av",       197, 197,   64, 36, "attention"),  # 12 blocks x 3 heads
    GemmOp("attn_proj",     197, 192,  192, 12, "attention"),
    GemmOp("mlp_fc1",       197, 192,  768, 12, "mlp"),
    GemmOp("mlp_fc2",       197, 768,  192, 12, "mlp"),
    GemmOp("cls_head",        1, 192, 1000,  1, "head"),
]


def deterministic_a(m: int, k: int) -> np.ndarray:
    idx = np.arange(m * k, dtype=np.int64)
    vals = ((idx * 17) % 256) - 128
    return vals.reshape(m, k).astype(np.int8)


def deterministic_b(k: int, n: int) -> np.ndarray:
    idx = np.arange(k * n, dtype=np.int64)
    vals = ((idx * 29) % 256) - 128
    return vals.reshape(k, n).astype(np.int8)


def tiled_traffic_bytes(M: int, K: int, N: int, tm: int, tk: int, tn: int):
    """Exact read/write bytes for output-stationary tiled GEMM with no out-of-bounds tail reads."""
    m_tiles = math.ceil(M / tm)
    n_tiles = math.ceil(N / tn)
    bytes_a = n_tiles * M * K
    bytes_b = m_tiles * K * N
    bytes_c = 4 * M * N
    return bytes_a, bytes_b, bytes_c


def print_summary(tm: int = 16, tk: int = 16, tn: int = 16):
    total_macs = sum(op.total_macs for op in DEIT_TINY_GEMMS)
    print(f"DeiT-Tiny GEMM Workload (batch=1, 224x224) | Tile=({tm},{tk},{tn})")
    print(f"{'Operator':<14} {'M':>4} {'K':>4} {'N':>4} {'Cnt':>4} {'MACs(M)':>9} {'Share':>7} {'ReadMB(tot)':>11}")
    tot_read = 0
    for op in DEIT_TINY_GEMMS:
        ba, bb, _ = tiled_traffic_bytes(op.M, op.K, op.N, tm, tk, tn)
        read_tot = (ba + bb) * op.count_per_infer
        tot_read += read_tot
        share = 100.0 * op.total_macs / total_macs
        print(f"{op.name:<14} {op.M:>4} {op.K:>4} {op.N:>4} {op.count_per_infer:>4} "
              f"{op.total_macs/1e6:>9.2f} {share:>6.2f}% {read_tot/(1024*1024):>11.2f}")
    print(f"TOTAL MACs = {total_macs:,} ({total_macs/1e9:.4f} GMACs) | Total Tiled Input Reads = {tot_read/(1024*1024):.2f} MB")


if __name__ == "__main__":
    print_summary(16, 16, 16)
    # Cross-check representative DeiT-Tiny shapes (including prime 197 and head 1x192x1000)
    for m, k, n in [(197, 64, 197), (197, 197, 64), (1, 192, 1000)]:
        a = deterministic_a(m, k)
        b = deterministic_b(k, n)
        c_tiled = tiled_matmul(a, b, tile=16)
        c_ref = a.astype(np.int64) @ b.astype(np.int64)
        np.testing.assert_array_equal(c_tiled, c_ref)
    print("PYTHON_DEIT_SHAPES_VERIFIED")
