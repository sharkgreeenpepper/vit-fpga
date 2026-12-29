"""Phase B5: Real AX7Z035B V2.0 (xc7z035ffg676-2) Silicon Bring-Up & Benchmark
for vit_soc_v4 (150 MHz, P=128, 64x32x128, Multi-Outstanding Read + 64B Write Burst GEMM/SFU @ HP0
                + 64B Read/Write Burst Unified SFU @ HP1).

Reuses verified XSDB/validation primitives from board_bench_vit_soc_v3.py while targeting
build/vit_soc_v4/vit_soc_v4.bit and 64x32x128 (P=128) tile configuration.

Usage:
  python board_bench_vit_soc_v4.py --smoke-only
  python board_bench_vit_soc_v4.py --all
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VIT_DIR = os.path.normpath(os.path.join(ROOT, "..", "vit_z7035"))
sys.path.insert(0, ROOT)
sys.path.insert(0, VIT_DIR)

import board_bench_vit_soc_v3 as v3
from deit_tiny_spec import DEIT_TINY_GEMMS
from sfu_fixed import sfu_gelu_q78, sfu_layernorm_q78, sfu_softmax_q78_to_uq015

BUILD_DIR = os.path.join(ROOT, "build", "vit_soc_v4")
BIT_PATH = os.path.join(BUILD_DIR, "vit_soc_v4.bit")
PS7_INIT_TCL = os.path.join(BUILD_DIR, "ps7_init.tcl")
PS7_GEN_REL = os.path.join(
    "vit_soc_v4.gen", "sources_1", "bd", "vit_soc_v4", "ip", "vit_soc_v4_ps7_0", "ps7_init.tcl"
)


def resolve_ps7_init_v4(build_dir: str = BUILD_DIR) -> str:
    xsa_path = os.path.join(build_dir, "vit_soc_v4.xsa")
    gen_path = os.path.join(build_dir, PS7_GEN_REL)
    dst_path = os.path.join(build_dir, "ps7_init.tcl")
    if os.path.isfile(xsa_path):
        try:
            with zipfile.ZipFile(xsa_path, "r") as zf:
                for name in zf.namelist():
                    if name == "ps7_init.tcl" or name.endswith("/ps7_init.tcl"):
                        xsa_mtime = os.path.getmtime(xsa_path)
                        gen_newer = os.path.isfile(gen_path) and os.path.getmtime(gen_path) > xsa_mtime
                        if not gen_newer:
                            if not os.path.isfile(dst_path) or xsa_mtime >= os.path.getmtime(dst_path):
                                os.makedirs(build_dir, exist_ok=True)
                                with open(dst_path, "wb") as f:
                                    f.write(zf.read(name))
                            return dst_path
        except zipfile.BadZipFile:
            pass
    if os.path.isfile(gen_path):
        if not os.path.isfile(dst_path) or os.path.getmtime(gen_path) >= os.path.getmtime(dst_path):
            os.makedirs(build_dir, exist_ok=True)
            shutil.copy2(gen_path, dst_path)
        return dst_path
    if os.path.isfile(dst_path):
        return dst_path
    raise FileNotFoundError(
        f"Missing ps7_init.tcl in {build_dir}. Rebuild with: vivado -mode batch -source build_vit_soc_v4.tcl"
    )


def check_prerequisites_v4(mode_all: bool, skip_program: bool, build_dir: str = BUILD_DIR) -> Tuple[str, str]:
    bit_path = os.path.join(build_dir, "vit_soc_v4.bit")
    if not skip_program and not os.path.isfile(bit_path):
        raise FileNotFoundError(f"Missing bitstream {bit_path}. Rebuild with build_vit_soc_v4.tcl")
    ps7_init_path = resolve_ps7_init_v4(build_dir)
    if mode_all:
        missing_hex = [
            name for name in v3.REQUIRED_SFU_HEX_FILES if not os.path.isfile(os.path.join(v3.SIM_DIR, name))
        ]
        if missing_hex:
            raise FileNotFoundError(
                f"Missing required SFU hex file(s) in {v3.SIM_DIR}: {', '.join(missing_hex)}"
            )
    return bit_path, ps7_init_path


def run_xsdb_v4(tcl_script: str, timeout_s: int = 600) -> str:
    os.makedirs(BUILD_DIR, exist_ok=True)
    script_path = os.path.join(BUILD_DIR, "_bench_xsdb.tcl")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(tcl_script)
    res = subprocess.run(
        [v3.XSDB_BAT, script_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
    )
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"xsdb exited with {res.returncode}:\n{out}")
    return out


def tcl_boot_header_v4(ps7_init_tcl: str = PS7_INIT_TCL, poll_limit: int = v3.POLL_LIMIT) -> str:
    """Boot header with clean PL reset isolation across ps7_init and post-config reset pulse.

    Zynq ps7_post_config enables PS-PL level shifters (0xF8000900=0xF) and deasserts
    FPGA_RST_CTRL (0xF8000240=0x0) without pulsing reset after level shifters stabilize.
    At 150 MHz with burst AXI masters on HP0/HP1, holding PL in reset across ps7_init and
    issuing a post-config FPGA_RST_CTRL 0xF->0x0 pulse guarantees clean AFI/auto_pc init.
    """
    base = v3.tcl_boot_header(ps7_init_tcl, poll_limit=poll_limit)
    needle = "ps7_init\nps7_post_config\nafter 200"
    patched = "\n".join([
        'catch {targets -set -nocase -filter {name =~ "ARM*#0"}; stop}',
        'targets -set -nocase -filter {name =~ "APU*"}',
        "mwr -force 0xF8000008 0xDF0D",
        "mwr -force 0xF8000240 0xF",
        "mwr -force 0xF8000900 0x0",
        "after 10",
        "ps7_init",
        "ps7_post_config",
        "after 50",
        "mwr -force 0xF8000008 0xDF0D",
        "mwr -force 0xF8000240 0xF",
        "after 20",
        "mwr -force 0xF8000240 0x0",
        "after 20",
        "mwr -force 0xF8000004 0x767B",
        "after 100",
    ])
    if needle not in base:
        raise RuntimeError("Unexpected tcl_boot_header format in board_bench_vit_soc_v3.py")
    return base.replace(needle, patched, 1)


def evaluate_bench_results_v4(
    out: str,
    gemm_jobs: List[Dict[str, Any]],
    sfu_jobs: List[Dict[str, Any]],
    freq_mhz: float,
    mode_all: bool,
    elapsed_wall: float = 0.0,
    poll_limit: int = v3.POLL_LIMIT,
    require_system_checks: bool = True,
    tm: int = 64,
    tk: int = 32,
    tn: int = 128,
) -> Dict[str, Any]:
    """Evaluate vit_soc_v4 results without attaching v3 (P=64, 8B-write) cost-model predictions."""
    result = v3.evaluate_bench_results(
        out=out,
        gemm_jobs=gemm_jobs,
        sfu_jobs=sfu_jobs,
        freq_mhz=freq_mhz,
        mode_all=mode_all,
        elapsed_wall=elapsed_wall,
        poll_limit=poll_limit,
        require_system_checks=require_system_checks,
        include_v3_cost_model=False,
    )
    result["design"] = "vit_soc_v4"
    result["tile_cfg"] = {"tm": tm, "tk": tk, "tn": tn, "p": 128}
    result["cost_model_note"] = (
        "Omitted v3 P=64/8B-write analytical cost-model fields until a v4 "
        "multi-outstanding-read/64B-write-burst model is calibrated; measured silicon cycles are preserved verbatim."
    )
    return result


def resolve_out_json_v4(
    mode_all: bool,
    replay_log: Optional[str],
    out_json: Optional[str] = None,
    build_dir: str = BUILD_DIR,
) -> str:
    """Choose output JSON path without overwriting raw silicon results during --replay-log."""
    if out_json:
        return out_json
    if replay_log:
        fname = "board_bench_results_replay.json" if mode_all else "board_smoke_results_replay.json"
    else:
        fname = "board_bench_results.json" if mode_all else "board_smoke_results.json"
    return os.path.join(build_dir, fname)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-program", action="store_true")
    ap.add_argument("--replay-log", type=str, default=None)
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--freq-mhz", type=float, default=150.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tm", type=int, default=64)
    ap.add_argument("--tk", type=int, default=32)
    ap.add_argument("--tn", type=int, default=128)
    args = ap.parse_args()

    if not args.smoke_only and not args.all:
        args.smoke_only = True

    data_dir = os.path.join(BUILD_DIR, "bench_data")
    os.makedirs(data_dir, exist_ok=True)

    ps7_init_path = PS7_INIT_TCL
    if not args.replay_log:
        bit_path, ps7_init_path = check_prerequisites_v4(args.all, args.skip_program)
        if not args.skip_program:
            print(f"Programming {bit_path} via Vivado Hardware Manager...")
            v3.program_bit_via_vivado(bit_path)

    tcl = [tcl_boot_header_v4(ps7_init_path, poll_limit=v3.POLL_LIMIT)]

    # 1) DDR3 smoke integrity at 3 physical addresses
    for addr in (0x02000000, 0x04000000, 0x10000000):
        pat = (addr ^ 0xA55A1234) & 0xFFFFFFFF
        tcl += [
            f"mwr {addr} {pat}",
            f"set rv [mrd_u32 {addr}]",
            f'puts "RES type=ddr addr={hex(addr)} exp={pat} got=$rv"',
        ]

    # 2) Illegal-parameter check (STATUS == 0x6)
    tcfg_hex = ((args.tn & 0xFF) << 16) | ((args.tk & 0xFF) << 8) | (args.tm & 0xFF)
    tcl += [
        f"mwr {v3.GEMM_BASE + 0x08} 1",
        f"mwr {v3.GEMM_BASE + 0x0C} 0",
        f"mwr {v3.GEMM_BASE + 0x10} 1",
        f"mwr {v3.GEMM_BASE + 0x14} {hex(tcfg_hex)}",
        f"mwr {v3.GEMM_BASE + 0x40} 1",
        f"mwr {v3.GEMM_BASE + 0x00} 1",
        "after 5",
        f"set st1 [mrd_u32 {v3.GEMM_BASE + 0x04}]",
        'puts "RES type=illegal tag=mode1_k0 st=$st1"',
        f"mwr {v3.GEMM_BASE + 0x0C} 1",
        f"mwr {v3.GEMM_BASE + 0x10} 257",
        f"mwr {v3.GEMM_BASE + 0x40} 2",
        f"mwr {v3.GEMM_BASE + 0x00} 1",
        "after 5",
        f"set st2 [mrd_u32 {v3.GEMM_BASE + 0x04}]",
        'puts "RES type=illegal tag=mode2_n257 st=$st2"',
        "log_xadc idle",
    ]

    gemm_jobs: List[Dict[str, Any]] = []
    sfu_jobs: List[Dict[str, Any]] = []

    def add_gemm_job(tag: str, fmode: int, m: int, k: int, n: int,
                     a: np.ndarray, b: np.ndarray, rq_m: int = 256, rq_s: int = 8,
                     gold_override: Optional[np.ndarray] = None,
                     reps: int = 1, op_count: int = 1) -> None:
        a_f = os.path.join(data_dir, f"{tag}_a.bin")
        b_f = os.path.join(data_dir, f"{tag}_b.bin")
        o_f = os.path.join(data_dir, f"{tag}_out.bin")
        if not args.replay_log:
            a.tofile(a_f)
            b.tofile(b_f)
            if os.path.exists(o_f):
                os.remove(o_f)
        if gold_override is not None:
            gold = gold_override
        elif fmode == 0:
            gold = (a.astype(np.int32) @ b.astype(np.int32)).astype(np.int32)
        elif fmode == 1:
            acc = (a.astype(np.int32) @ b.astype(np.int32)).astype(np.int32)
            gold = sfu_gelu_q78(v3.requant_q78(acc, rq_m, rq_s)).view(np.uint16)
        else:
            acc = (a.astype(np.int32) @ b.astype(np.int32)).astype(np.int32)
            gold = sfu_softmax_q78_to_uq015(v3.requant_q78(acc, rq_m, rq_s))
        out_bytes = gold.nbytes
        tcl.append(
            f'run_gemm "{tag}" {fmode} {m} {k} {n} {args.tm} {args.tk} {args.tn} {rq_m} {rq_s} '
            f'"{v3.tcl_path(a_f)}" "{v3.tcl_path(b_f)}" "{v3.tcl_path(o_f)}" {out_bytes} {reps}'
        )
        gemm_jobs.append({
            "tag": tag, "fmode": fmode, "M": m, "K": k, "N": n,
            "rq_m": rq_m, "rq_s": rq_s, "out_file": o_f, "gold": gold,
            "out_bytes": out_bytes, "op_count": op_count, "repeats": reps,
        })

    def add_sfu_job(tag: str, smode: int, x_q: np.ndarray,
                    gamma_q: Optional[np.ndarray] = None,
                    beta_q: Optional[np.ndarray] = None,
                    gold_override: Optional[np.ndarray] = None,
                    reps: int = 1, op_count: int = 1) -> None:
        num_rows, vec_len = x_q.shape
        in_f = os.path.join(data_dir, f"{tag}_in.bin")
        g_f = os.path.join(data_dir, f"{tag}_g.bin")
        b_f = os.path.join(data_dir, f"{tag}_b.bin")
        o_f = os.path.join(data_dir, f"{tag}_out.bin")
        if not args.replay_log:
            x_q.view(np.uint16).tofile(in_f)
            if smode == 2:
                assert gamma_q is not None and beta_q is not None
                gamma_q.view(np.uint16).tofile(g_f)
                beta_q.view(np.uint16).tofile(b_f)
            if os.path.exists(o_f):
                os.remove(o_f)
        if gold_override is not None:
            gold = gold_override
        elif smode == 0:
            gold = sfu_gelu_q78(x_q).view(np.uint16)
        elif smode == 1:
            gold = sfu_softmax_q78_to_uq015(x_q)
        else:
            assert gamma_q is not None and beta_q is not None
            gold = sfu_layernorm_q78(x_q, gamma_q, beta_q).view(np.uint16)
        out_bytes = gold.nbytes
        tcl.append(
            f'run_sfu "{tag}" {smode} {vec_len} {num_rows} '
            f'"{v3.tcl_path(in_f)}" "{v3.tcl_path(g_f)}" "{v3.tcl_path(b_f)}" "{v3.tcl_path(o_f)}" {out_bytes} {reps}'
        )
        sfu_jobs.append({
            "tag": tag, "smode": smode, "num_rows": num_rows, "vec_len": vec_len,
            "out_file": o_f, "gold": gold, "out_bytes": out_bytes,
            "op_count": op_count, "repeats": reps,
        })

    # Smoke GEMM crossing P=128 boundary (17x33x131)
    add_gemm_job("smoke_17x33x131", 0, 17, 33, 131, v3.av_mat(17, 33), v3.bv_mat(33, 131), reps=1)

    if args.all:
        reps = args.repeats
        for op in DEIT_TINY_GEMMS:
            if op.name == "attn_qk" and os.path.exists(os.path.join(v3.SIM_DIR, "deit_b0_qk_a.hex")):
                qa = v3.load_hex_i8(os.path.join(v3.SIM_DIR, "deit_b0_qk_a.hex"), 197, 64)
                qb = v3.load_hex_i8(os.path.join(v3.SIM_DIR, "deit_b0_qk_b.hex"), 64, 197)
                qc = v3.load_hex_i32(os.path.join(v3.SIM_DIR, "deit_b0_qk_c.hex"), 197, 197)
                add_gemm_job("deit_attn_qk", 0, op.M, op.K, op.N, qa, qb,
                             gold_override=qc, reps=reps, op_count=op.count_per_infer)
            else:
                add_gemm_job(f"deit_{op.name}", 0, op.M, op.K, op.N,
                             v3.av_mat(op.M, op.K), v3.bv_mat(op.K, op.N),
                             reps=reps, op_count=op.count_per_infer)

        add_gemm_job("fused_m1_qk_197x64x197", 1, 197, 64, 197,
                     v3.av_mat(197, 64), v3.bv_mat(64, 197), rq_m=32, rq_s=10, reps=reps, op_count=1)
        add_gemm_job("fused_m1_fc1_197x192x768", 1, 197, 192, 768,
                     v3.av_mat(197, 192), v3.bv_mat(192, 768), rq_m=24, rq_s=10, reps=reps, op_count=12)
        add_gemm_job("fused_m2_qk_197x64x197", 2, 197, 64, 197,
                     v3.av_mat(197, 64), v3.bv_mat(64, 197), rq_m=40, rq_s=10, reps=reps, op_count=36)

        ln_in = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_ln_in.hex"), (197, 192)).view(np.int16)
        ln_g = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_ln_gamma.hex"), (192,)).view(np.int16)
        ln_b = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_ln_beta.hex"), (192,)).view(np.int16)
        ln_gold = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_ln_gold.hex"), (197, 192))
        sm_in = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_sm_in.hex"), (197, 197)).view(np.int16)
        sm_gold = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_sm_gold.hex"), (197, 197))
        ge_in = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_ge_in.hex"), (197, 768)).view(np.int16)
        ge_gold = v3.load_hex_u16(os.path.join(v3.SIM_DIR, "sfu_ge_gold.hex"), (197, 768))

        add_sfu_job("sfu_b0_ln_197x192", 2, ln_in, ln_g, ln_b, gold_override=ln_gold, reps=reps, op_count=25)
        add_sfu_job("sfu_b0_sm_197x197", 1, sm_in, gold_override=sm_gold, reps=reps, op_count=36)
        add_sfu_job("sfu_b0_ge_197x768", 0, ge_in, gold_override=ge_gold, reps=reps, op_count=12)

        tcl.append("log_xadc load")

    tcl.append("disconnect")
    tcl.append("exit")

    if args.replay_log:
        print(f"Replaying XSDB log offline: {args.replay_log}")
        with open(args.replay_log, "r", encoding="utf-8", errors="replace") as f:
            out = f.read()
        elapsed_wall = 0.0
    else:
        print(f"Launching XSDB on real AX7Z035B vit_soc_v4 ({'all' if args.all else 'smoke-only'}, {args.tm}x{args.tk}x{args.tn})...")
        t0 = time.time()
        out = run_xsdb_v4("\n".join(tcl) + "\n", timeout_s=600)
        elapsed_wall = time.time() - t0
        log_path = os.path.join(BUILD_DIR, "_bench_xsdb_last.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"XSDB session completed in {elapsed_wall:.1f}s (raw log -> {log_path})")
        if "RES " not in out:
            print("=== RAW XSDB OUTPUT ===")
            print(out)

    result = evaluate_bench_results_v4(
        out=out,
        gemm_jobs=gemm_jobs,
        sfu_jobs=sfu_jobs,
        freq_mhz=args.freq_mhz,
        mode_all=args.all,
        elapsed_wall=elapsed_wall,
        poll_limit=v3.POLL_LIMIT,
        require_system_checks=True,
        tm=args.tm,
        tk=args.tk,
        tn=args.tn,
    )
    out_json = resolve_out_json_v4(args.all, args.replay_log, out_json=args.out_json, build_dir=BUILD_DIR)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved silicon results -> {out_json}")


if __name__ == "__main__":
    main()
