"""Deterministically generate independent golden Q7.8 / UQ0.15 hex vectors
for mypaper/sim/tb_gemm_sfu_fused.sv using sfu_fixed.py.
"""
import argparse
import os
import numpy as np

from sfu_fixed import sfu_gelu_q78, sfu_softmax_q78_to_uq015


def _av(m: int, k: int) -> np.ndarray:
    idx = np.arange(m * k, dtype=np.int64).reshape(m, k)
    return (((idx * 17 + 5) % 255) - 127).astype(np.int8)


def _bv(k: int, n: int) -> np.ndarray:
    idx = np.arange(k * n, dtype=np.int64).reshape(k, n)
    return (((idx * 29 + 11) % 255) - 127).astype(np.int8)


def _requant_q78(acc: np.ndarray, mult: int, shift: int) -> np.ndarray:
    prod = acc.astype(np.int64) * np.int64(mult)
    rnd = (np.int64(1) << (shift - 1)) if shift > 0 else np.int64(0)
    shifted = (prod + rnd) >> shift
    return np.clip(shifted, -32768, 32767).astype(np.int16)


def _write_hex(path: str, arr: np.ndarray) -> None:
    u16 = arr.view(np.uint16).ravel()
    with open(path, "w", encoding="ascii") as f:
        for val in u16:
            f.write(f"{int(val):04x}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate golden hex vectors for tb_gemm_sfu_fused.sv")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated .hex files")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    specs = [
        ("fused_m1_64x64x192_gold.hex", "gelu", 64, 64, 192, 32, 10),
        ("fused_m1_197x64x197_gold.hex", "gelu", 197, 64, 197, 32, 10),
        ("fused_m2_70x32x197_gold.hex", "softmax", 70, 32, 197, 40, 10),
        ("fused_m2_197x64x197_gold.hex", "softmax", 197, 64, 197, 40, 10),
    ]
    for fname, op, m, k, n, mult, shift in specs:
        acc = _av(m, k).astype(np.int32) @ _bv(k, n).astype(np.int32)
        q = _requant_q78(acc, mult, shift)
        gold = sfu_gelu_q78(q) if op == "gelu" else sfu_softmax_q78_to_uq015(q)
        out_path = os.path.join(args.out_dir, fname)
        _write_hex(out_path, gold)
        print(f"GEN_FUSED_HEX {fname} op={op} shape={m}x{k}x{n} elems={gold.size}")


if __name__ == "__main__":
    main()
