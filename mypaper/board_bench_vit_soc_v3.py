"""Phase B4: Real AX7Z035B V2.0 (xc7z035ffg676-2) Silicon Bring-Up & Benchmark
for vit_soc_v3 (150 MHz Fused Single-DSP GEMM/SFU @ HP0 + Unified SFU @ HP1).

Uses Xilinx XSDB (JTAG) to:
  1) Program vit_soc_v3.bit and run ps7_init/ps7_post_config (1 GB MT41J256M16 DDR3)
  2) Access physical DDR3 and AXI4-Lite registers directly via APU CoreSight DAP
  3) Download quantized INT8 / Q7.8 tensors, trigger real PL+DDR3 runs, read back
     outputs and hardware performance counters, and verify 0-LSB bit-exactness in Python
  4) Read Zynq-7000 PS-XADC die temperature and core supply voltages

Usage:
  python board_bench_vit_soc_v3.py --smoke-only
  python board_bench_vit_soc_v3.py --all
"""
import argparse
import json
import math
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
sys.path.insert(0, VIT_DIR)

from deit_tiny_spec import DEIT_TINY_GEMMS
from sfu_fixed import sfu_gelu_q78, sfu_layernorm_q78, sfu_softmax_q78_to_uq015
from cost_model import predict_axi_burst_metrics

XSDB_BAT = r"C:\AMDDesignTools\2025.2\Vivado\bin\xsdb.bat"
VIVADO_BAT = r"C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat"
BUILD_DIR = os.path.join(ROOT, "build", "vit_soc_v3")
BIT_PATH = os.path.join(BUILD_DIR, "vit_soc_v3.bit")
PS7_INIT_TCL = os.path.join(BUILD_DIR, "ps7_init.tcl")
SIM_DIR = os.path.join(ROOT, "sim")
POLL_LIMIT = 20000
PS7_GEN_REL = os.path.join(
    "vit_soc_v3.gen", "sources_1", "bd", "vit_soc_v3", "ip", "vit_soc_v3_ps7_0", "ps7_init.tcl"
)
REQUIRED_SFU_HEX_FILES = (
    "sfu_ln_in.hex",
    "sfu_ln_gamma.hex",
    "sfu_ln_beta.hex",
    "sfu_ln_gold.hex",
    "sfu_sm_in.hex",
    "sfu_sm_gold.hex",
    "sfu_ge_in.hex",
    "sfu_ge_gold.hex",
)

# AXI4-Lite bases
GEMM_BASE = 0x43C00000
SFU_BASE = 0x43C10000

# Physical DDR3 buffers (64B-aligned, safely above boot/OCM)
A_BASE = 0x04000000
B_BASE = 0x05000000
C_BASE = 0x06000000
SFU_IN_BASE = 0x07000000
SFU_OUT_BASE = 0x08000000
SFU_GAMMA_BASE = 0x08800000
SFU_BETA_BASE = 0x08801000

# Default XADC device config interface (UG585 Section 30.2)
XADCIF_CFG = 0xF8007100
XADCIF_CMDFIFO = 0xF8007110
XADCIF_RDFIFO = 0xF8007114


def av_mat(m: int, k: int) -> np.ndarray:
    idx = np.arange(m * k, dtype=np.int64).reshape(m, k)
    return (((idx * 17 + 5) % 255) - 127).astype(np.int8)


def bv_mat(k: int, n: int) -> np.ndarray:
    idx = np.arange(k * n, dtype=np.int64).reshape(k, n)
    return (((idx * 29 + 11) % 255) - 127).astype(np.int8)


def requant_q78(acc: np.ndarray, mult: int, shift: int) -> np.ndarray:
    prod = acc.astype(np.int64) * np.int64(mult)
    rnd = (np.int64(1) << (shift - 1)) if shift > 0 else np.int64(0)
    shifted = (prod + rnd) >> shift
    return np.clip(shifted, -32768, 32767).astype(np.int16)


def load_hex_i8(path: str, m: int, k: int) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in open(path, encoding="ascii") if line.strip()]
    return np.array(vals, dtype=np.uint8).view(np.int8).reshape(m, k)


def load_hex_i32(path: str, m: int, n: int) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in open(path, encoding="ascii") if line.strip()]
    return np.array(vals, dtype=np.uint32).view(np.int32).reshape(m, n)


def load_hex_u16(path: str, shape: Tuple[int, ...]) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in open(path, encoding="ascii") if line.strip()]
    return np.array(vals, dtype=np.uint16).reshape(shape)


def tcl_path(p: str) -> str:
    return p.replace("\\", "/")


def resolve_ps7_init_tcl(build_dir: str = BUILD_DIR) -> str:
    """Resolve ps7_init.tcl from XSA, Vivado generated BD IP dir, or build_dir."""
    xsa_path = os.path.join(build_dir, "vit_soc_v3.xsa")
    gen_path = os.path.join(build_dir, PS7_GEN_REL)
    dst_path = os.path.join(build_dir, "ps7_init.tcl")

    if os.path.isfile(xsa_path):
        try:
            with zipfile.ZipFile(xsa_path, "r") as zf:
                match = None
                for name in zf.namelist():
                    if name == "ps7_init.tcl" or name.endswith("/ps7_init.tcl"):
                        match = name
                        break
                if match is not None:
                    xsa_mtime = os.path.getmtime(xsa_path)
                    gen_newer = os.path.isfile(gen_path) and os.path.getmtime(gen_path) > xsa_mtime
                    if not gen_newer:
                        if not os.path.isfile(dst_path) or xsa_mtime >= os.path.getmtime(dst_path):
                            os.makedirs(build_dir, exist_ok=True)
                            with open(dst_path, "wb") as f:
                                f.write(zf.read(match))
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
        f"Missing ps7_init.tcl in {build_dir} (checked vit_soc_v3.xsa, {PS7_GEN_REL}, and ps7_init.tcl). "
        "Please rebuild with: vivado -mode batch -source build_vit_soc_v3.tcl"
    )


def check_prerequisites(
    mode_all: bool,
    skip_program: bool,
    build_dir: str = BUILD_DIR,
    sim_dir: str = SIM_DIR,
) -> Tuple[str, str]:
    """Validate bitstream, ps7_init.tcl, and required hex files before programming."""
    bit_path = os.path.join(build_dir, "vit_soc_v3.bit")
    if not skip_program and not os.path.isfile(bit_path):
        raise FileNotFoundError(
            f"Missing bitstream {bit_path}. "
            "Please rebuild with: vivado -mode batch -source build_vit_soc_v3.tcl"
        )

    ps7_init_path = resolve_ps7_init_tcl(build_dir)

    if mode_all:
        missing_hex = [
            name for name in REQUIRED_SFU_HEX_FILES if not os.path.isfile(os.path.join(sim_dir, name))
        ]
        if missing_hex:
            raise FileNotFoundError(
                f"Missing required SFU hex file(s) in {sim_dir}: {', '.join(missing_hex)}. "
                r"Regenerate with: python ..\vit_z7035\sfu_fixed.py --export-sfu-hex sim "
                r"(optional QK real vector: python ..\vit_z7035\deit_tiny_quant.py --export-hex sim)"
            )

    return bit_path, ps7_init_path


def program_bit_via_vivado(bit_path: str = BIT_PATH) -> None:
    tcl = "\n".join([
        "open_hw_manager",
        "connect_hw_server -allow_non_jtag",
        "open_hw_target",
        "current_hw_device [get_hw_devices xc7z035_1]",
        "set dev [current_hw_device]",
        f'set_property PROGRAM.FILE {{{tcl_path(bit_path)}}} $dev',
        "program_hw_devices $dev",
        "refresh_hw_device -update_hw_probes false $dev",
        "close_hw_target",
        "close_hw_manager",
        "exit",
    ]) + "\n"
    res = subprocess.run([VIVADO_BAT, "-mode", "tcl", "-nojournal", "-nolog"],
                         input=tcl, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or "End of startup status: HIGH" not in res.stdout:
        raise RuntimeError(f"Vivado bitstream programming failed:\n{res.stdout}\n{res.stderr}")


def run_xsdb(tcl_script: str, timeout_s: int = 300) -> str:
    os.makedirs(BUILD_DIR, exist_ok=True)
    script_path = os.path.join(BUILD_DIR, "_bench_xsdb.tcl")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(tcl_script)
    cmd = [XSDB_BAT, script_path]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"xsdb exited with {res.returncode}:\n{out}")
    return out


def parse_kv_lines(out: str, prefix: str = "RES ") -> List[Dict[str, str]]:
    rows = []
    for line in out.splitlines():
        s = line.strip()
        if s.startswith(prefix):
            d = {}
            for tok in s[len(prefix):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    d[k] = v
            rows.append(d)
    return rows


def tcl_boot_header(ps7_init_tcl: str = PS7_INIT_TCL, poll_limit: int = POLL_LIMIT) -> str:
    lines = [
        "connect",
        "configparams force-mem-access 1",
        "after 500",
        'targets -set -nocase -filter {name =~ "APU*"}',
        f'source "{tcl_path(ps7_init_tcl)}"',
        "ps7_init",
        "ps7_post_config",
        "after 200",
        'targets -set -nocase -filter {name =~ "APU*"}',
    ]
    lines += [
        "proc mrd_u32 {addr} {",
        "  set line [mrd -value $addr]",
        "  return [expr {$line & 0xFFFFFFFF}]",
        "}",
        "proc xadc_read {reg} {",
        "  while {([mrd_u32 0xF800710C] & 0x100) == 0} {",
        f"    catch {{mrd_u32 {XADCIF_RDFIFO}}}",
        "  }",
        f"  set cmd [expr {{0x04000000 | (($reg & 0x3FF) << 16)}}]",
        f"  mwr {XADCIF_CMDFIFO} $cmd",
        "  after 5",
        f"  mwr {XADCIF_CMDFIFO} 0x00000000",
        "  after 5",
        f"  catch {{mrd_u32 {XADCIF_RDFIFO}}}",
        "  after 2",
        f"  return [expr {{[mrd_u32 {XADCIF_RDFIFO}] & 0xFFFF}}]",
        "}",
        "proc log_xadc {tag} {",
        f"  set cfg [mrd_u32 {XADCIF_CFG}]",
        "  mwr 0xF8007118 0x00000000",
        f"  mwr {XADCIF_CFG} 0x80001114",
        "  after 30",
        "  set t [xadc_read 0]",
        "  set vi [xadc_read 1]",
        "  set va [xadc_read 2]",
        "  set vb [xadc_read 6]",
        "  set vpi [xadc_read 13]",
        "  set vpa [xadc_read 14]",
        "  set vdd [xadc_read 15]",
        '  puts "RES type=xadc tag=$tag raw_temp=$t raw_vccint=$vi raw_vccaux=$va raw_vccbram=$vb raw_vccpint=$vpi raw_vccpaux=$vpa raw_vccddr=$vdd cfg=$cfg"',
        "}",
        "proc run_gemm {tag fmode m k n tm tk tn rq_m rq_s a_file b_file out_file out_bytes repeats} {",
        f'  dow -data "$a_file" {A_BASE}',
        f'  dow -data "$b_file" {B_BASE}',
        "  set tcfg [expr {(($tn & 0xFF) << 16) | (($tk & 0xFF) << 8) | ($tm & 0xFF)}]",
        "  for {set rep 0} {$rep < $repeats} {incr rep} {",
        f"    mwr {GEMM_BASE + 0x08} $m",
        f"    mwr {GEMM_BASE + 0x0C} $k",
        f"    mwr {GEMM_BASE + 0x10} $n",
        f"    mwr {GEMM_BASE + 0x14} $tcfg",
        f"    mwr {GEMM_BASE + 0x18} {A_BASE}",
        f"    mwr {GEMM_BASE + 0x1C} {B_BASE}",
        f"    mwr {GEMM_BASE + 0x20} {C_BASE}",
        f"    mwr {GEMM_BASE + 0x40} $fmode",
        f"    mwr {GEMM_BASE + 0x44} [expr {{$rq_m & 0xFFFFFFFF}}]",
        f"    mwr {GEMM_BASE + 0x48} $rq_s",
        f"    mwr {GEMM_BASE + 0x00} 1",
        "    set st 0",
        "    set poll 0",
        f"    while {{(($st & 0x2) == 0) && ($poll < {poll_limit})}} {{",
        f"      set st [mrd_u32 {GEMM_BASE + 0x04}]",
        "      incr poll",
        "    }",
        f"    set clo [mrd_u32 {GEMM_BASE + 0x24}]",
        f"    set chi [mrd_u32 {GEMM_BASE + 0x28}]",
        f"    set ldc [mrd_u32 {GEMM_BASE + 0x2C}]",
        f"    set cpc [mrd_u32 {GEMM_BASE + 0x30}]",
        f"    set ovl [mrd_u32 {GEMM_BASE + 0x34}]",
        f"    set ba  [mrd_u32 {GEMM_BASE + 0x38}]",
        f"    set bb  [mrd_u32 {GEMM_BASE + 0x3C}]",
        f"    set fe  [mrd_u32 {GEMM_BASE + 0x4C}]",
        '    puts "RES type=gemm tag=$tag rep=$rep fmode=$fmode m=$m k=$k n=$n st=$st polls=$poll clo=$clo chi=$chi load=$ldc comp=$cpc ovl=$ovl ba=$ba bb=$bb fe=$fe"',
        f"    if {{$poll >= {poll_limit} || (($st & 0x7) != 0x2)}} {{",
        '      error "GEMM $tag rep=$rep failed: st=$st polls=$poll"',
        "    }",
        "    if {$fmode != 0 && $fe != ($m * $n)} {",
        '      error "GEMM $tag rep=$rep fuse_elems mismatch: got=$fe exp=[expr {$m * $n}]"',
        "    }",
        "  }",
        "  set nwords [expr {($out_bytes + 3) / 4}]",
        f'  mrd -bin -file "$out_file" {C_BASE} $nwords',
        "}",
        "proc run_sfu {tag smode vec_len num_rows in_file gamma_file beta_file out_file out_bytes repeats} {",
        f'  dow -data "$in_file" {SFU_IN_BASE}',
        '  if {$smode == 2} {',
        f'    dow -data "$gamma_file" {SFU_GAMMA_BASE}',
        f'    dow -data "$beta_file" {SFU_BETA_BASE}',
        "  }",
        "  for {set rep 0} {$rep < $repeats} {incr rep} {",
        f"    mwr {SFU_BASE + 0x08} $smode",
        f"    mwr {SFU_BASE + 0x0C} $vec_len",
        f"    mwr {SFU_BASE + 0x10} $num_rows",
        f"    mwr {SFU_BASE + 0x14} {SFU_IN_BASE}",
        f"    mwr {SFU_BASE + 0x18} {SFU_OUT_BASE}",
        f"    mwr {SFU_BASE + 0x1C} {SFU_GAMMA_BASE}",
        f"    mwr {SFU_BASE + 0x20} {SFU_BETA_BASE}",
        f"    mwr {SFU_BASE + 0x00} 1",
        "    set st 0",
        "    set poll 0",
        f"    while {{(($st & 0x2) == 0) && ($poll < {poll_limit})}} {{",
        f"      set st [mrd_u32 {SFU_BASE + 0x04}]",
        "      incr poll",
        "    }",
        f"    set tlo [mrd_u32 {SFU_BASE + 0x24}]",
        f"    set thi [mrd_u32 {SFU_BASE + 0x28}]",
        f"    set els [mrd_u32 {SFU_BASE + 0x2C}]",
        f"    set ccl [mrd_u32 {SFU_BASE + 0x30}]",
        '    puts "RES type=sfu tag=$tag rep=$rep smode=$smode vec_len=$vec_len num_rows=$num_rows st=$st polls=$poll tlo=$tlo thi=$thi els=$els ccl=$ccl"',
        f"    if {{$poll >= {poll_limit} || (($st & 0x7) != 0x2)}} {{",
        '      error "SFU $tag rep=$rep failed: st=$st polls=$poll"',
        "    }",
        "    if {$els != ($vec_len * $num_rows)} {",
        '      error "SFU $tag rep=$rep elems mismatch: got=$els exp=[expr {$vec_len * $num_rows}]"',
        "    }",
        "  }",
        "  set nwords [expr {($out_bytes + 3) / 4}]",
        f'  mrd -bin -file "$out_file" {SFU_OUT_BASE} $nwords',
        "}",
    ]
    return "\n".join(lines) + "\n"


def decode_xadc(row: Dict[str, str]) -> Dict[str, float]:
    rt = int(row["raw_temp"])
    rvi = int(row["raw_vccint"])
    rva = int(row["raw_vccaux"])
    rvb = int(row["raw_vccbram"])
    out = {
        "temp_c": round(((rt >> 4) * 503.975 / 4096.0) - 273.15, 2),
        "vccint_v": round((rvi >> 4) * 3.0 / 4096.0, 4),
        "vccaux_v": round((rva >> 4) * 3.0 / 4096.0, 4),
        "vccbram_v": round((rvb >> 4) * 3.0 / 4096.0, 4),
        "raw_temp": rt,
        "raw_vccint": rvi,
        "raw_vccaux": rva,
        "raw_vccbram": rvb,
    }
    for key, out_key in (("raw_vccpint", "vccpint_v"), ("raw_vccpaux", "vccpaux_v"), ("raw_vccddr", "vccddr_v")):
        if key in row:
            rv = int(row[key])
            out[out_key] = round((rv >> 4) * 3.0 / 4096.0, 4)
            out[key] = rv
    return out


def _validate_repeats(kind: str, tag: str, jrows: List[Dict[str, str]], expected_repeats: int) -> List[Dict[str, str]]:
    if len(jrows) != expected_repeats:
        raise RuntimeError(
            f"{kind} {tag} repeat count mismatch: got={len(jrows)} exp={expected_repeats}"
        )
    reps = [int(r["rep"]) for r in jrows]
    if len(set(reps)) != len(reps) or set(reps) != set(range(expected_repeats)):
        raise RuntimeError(
            f"{kind} {tag} repeat index mismatch: got={reps} exp={list(range(expected_repeats))}"
        )
    return sorted(jrows, key=lambda r: int(r["rep"]))


def validate_gemm_rows(
    job: Dict[str, Any],
    gemm_rows: List[Dict[str, str]],
    poll_limit: int = POLL_LIMIT,
) -> List[Dict[str, str]]:
    """Strictly validate per-repeat status, timeout, repeat coverage, and fused element count."""
    tag = job["tag"]
    expected_repeats = int(job["repeats"])
    jrows = [r for r in gemm_rows if r.get("tag") == tag]
    jrows = _validate_repeats("GEMM", tag, jrows, expected_repeats)
    exp_elems = int(job["M"]) * int(job["N"])
    for r in jrows:
        st = int(r["st"])
        polls = int(r["polls"])
        if polls >= poll_limit:
            raise RuntimeError(f"GEMM {tag} rep={r['rep']} timeout: polls={polls} limit={poll_limit}")
        if (st & 0x7) != 0x2:
            raise RuntimeError(
                f"GEMM {tag} rep={r['rep']} bad STATUS={hex(st)} (expected done=1,busy=0,err=0 -> 0x2)"
            )
        if int(job["fmode"]) != 0:
            fe = int(r["fe"])
            if fe != exp_elems:
                raise RuntimeError(
                    f"GEMM {tag} rep={r['rep']} fuse_elems mismatch: got={fe} exp={exp_elems}"
                )
    return jrows


def validate_sfu_rows(
    job: Dict[str, Any],
    sfu_rows: List[Dict[str, str]],
    poll_limit: int = POLL_LIMIT,
) -> List[Dict[str, str]]:
    """Strictly validate per-repeat status, timeout, repeat coverage, and SFU element count."""
    tag = job["tag"]
    expected_repeats = int(job["repeats"])
    jrows = [r for r in sfu_rows if r.get("tag") == tag]
    jrows = _validate_repeats("SFU", tag, jrows, expected_repeats)
    exp_elems = int(job["num_rows"]) * int(job["vec_len"])
    for r in jrows:
        st = int(r["st"])
        polls = int(r["polls"])
        els = int(r["els"])
        if polls >= poll_limit:
            raise RuntimeError(f"SFU {tag} rep={r['rep']} timeout: polls={polls} limit={poll_limit}")
        if (st & 0x7) != 0x2:
            raise RuntimeError(
                f"SFU {tag} rep={r['rep']} bad STATUS={hex(st)} (expected done=1,busy=0,err=0 -> 0x2)"
            )
        if els != exp_elems:
            raise RuntimeError(
                f"SFU {tag} rep={r['rep']} elems mismatch: got={els} exp={exp_elems}"
            )
    return jrows


def evaluate_bench_results(
    out: str,
    gemm_jobs: List[Dict[str, Any]],
    sfu_jobs: List[Dict[str, Any]],
    freq_mhz: float,
    mode_all: bool,
    elapsed_wall: float = 0.0,
    poll_limit: int = POLL_LIMIT,
    require_system_checks: bool = True,
    include_v3_cost_model: bool = True,
) -> Dict[str, Any]:
    """Parse, strictly validate, and aggregate XSDB benchmark output and output binaries."""
    rows = parse_kv_lines(out)
    ddr_rows = [r for r in rows if r.get("type") == "ddr"]
    ill_rows = [r for r in rows if r.get("type") == "illegal"]
    xadc_rows = {r["tag"]: decode_xadc(r) for r in rows if r.get("type") == "xadc"}
    gemm_rows = [r for r in rows if r.get("type") == "gemm"]
    sfu_rows = [r for r in rows if r.get("type") == "sfu"]

    # Verify DDR3 smoke
    if require_system_checks and len(ddr_rows) != 3:
        raise RuntimeError(f"Expected 3 DDR3 smoke records, got {len(ddr_rows)}")
    for r in ddr_rows:
        exp, got = int(r["exp"]), int(r["got"])
        if exp != got:
            raise RuntimeError(f"DDR3 mismatch at {r['addr']}: exp={hex(exp)} got={hex(got)}")
        print(f"[PASS] DDR3 {r['addr']} = {hex(got)}")

    # Verify illegal-parameter checks
    if require_system_checks:
        ill_tags = {r.get("tag") for r in ill_rows}
        expected_ill = {"mode1_k0", "mode2_n257"}
        if not expected_ill.issubset(ill_tags):
            raise RuntimeError(f"Missing illegal param checks: exp={sorted(expected_ill)} got={sorted(ill_tags)}")
    for r in ill_rows:
        st = int(r["st"])
        if st != 6:
            raise RuntimeError(f"Illegal param {r['tag']} expected STATUS=0x6 got={hex(st)}")
        print(f"[PASS] Illegal param {r['tag']} -> STATUS={hex(st)}")

    # Verify GEMM outputs 0-LSB & collect metrics
    gemm_summary = []
    for job in gemm_jobs:
        tag = job["tag"]
        if not os.path.exists(job["out_file"]):
            print("=== RAW XSDB OUTPUT ===")
            print(out)
            raise FileNotFoundError(f"Missing output file {job['out_file']}")
        jrows = validate_gemm_rows(job, gemm_rows, poll_limit=poll_limit)
        raw = open(job["out_file"], "rb").read()
        raw = raw[:job["out_bytes"]]
        got = np.frombuffer(raw, dtype=job["gold"].dtype).reshape(job["gold"].shape)
        mism = int(np.sum(got != job["gold"]))
        if mism != 0:
            idx = np.argwhere(got != job["gold"])[0]
            raise RuntimeError(
                f"0-LSB mismatch on silicon for {tag}: {mism}/{job['gold'].size} "
                f"first at {tuple(idx)}: got={got[tuple(idx)]} exp={job['gold'][tuple(idx)]}"
            )
        cycs = [(int(r["chi"]) << 32) | int(r["clo"]) for r in jrows]
        loads = [int(r["load"]) for r in jrows]
        comps = [int(r["comp"]) for r in jrows]
        ovls = [int(r["ovl"]) for r in jrows]
        ba = int(jrows[0]["ba"])
        bb = int(jrows[0]["bb"])
        fe = int(jrows[0]["fe"])
        cyc_mean = float(np.mean(cycs))
        lat_ms = cyc_mean / (freq_mhz * 1e3)
        wr_b = job["out_bytes"]
        tot_b = ba + bb + wr_b
        bw_mbs = (tot_b / 1e6) / (lat_ms / 1e3)
        bw_bclk = tot_b / cyc_mean
        macs = job["M"] * job["K"] * job["N"]
        gops = (2.0 * macs / 1e9) / (lat_ms / 1e3)

        rec: Dict[str, Any] = {
            "tag": tag, "fmode": job["fmode"],
            "M": job["M"], "K": job["K"], "N": job["N"],
            "op_count": job["op_count"],
            "elems": int(job["gold"].size),
            "mismatches": mism,
            "cycles_runs": cycs,
            "cycles_mean": cyc_mean,
            "cycles_min": int(min(cycs)),
            "cycles_max": int(max(cycs)),
            "load_cycles": int(np.mean(loads)),
            "comp_cycles": int(np.mean(comps)),
            "overlap_cycles": int(np.mean(ovls)),
            "bytes_a": ba, "bytes_b": bb, "bytes_out": wr_b,
            "fuse_elems": fe,
            "latency_ms": round(lat_ms, 5),
            "eff_bw_mbs": round(bw_mbs, 2),
            "eff_bw_bclk": round(bw_bclk, 3),
            "eff_gops": round(gops, 3),
        }
        # Compare Mode 0 against analytical v3 (P=64, 8B-write) burst cost model when applicable
        if include_v3_cost_model and job["fmode"] == 0 and tag.startswith("deit_"):
            pred = predict_axi_burst_metrics(job["M"], job["K"], job["N"], tm=64, tk=32, tn=64, p=64,
                                             a_base=A_BASE, b_base=B_BASE, c_base=C_BASE)
            rec["model_pred_cycles"] = pred.total_cycles
            rec["model_err_pct"] = round(100.0 * (pred.total_cycles - cyc_mean) / cyc_mean, 2)
            rec["model_ar_tx"] = pred.ar_tx
            rec["model_aw_tx"] = pred.aw_tx
        gemm_summary.append(rec)
        print(
            f"[PASS] SILICON {tag:<24} mode={job['fmode']} {job['M']}x{job['K']}x{job['N']} "
            f"cyc={cyc_mean:,.0f} (min={min(cycs):,},max={max(cycs):,}) "
            f"lat={lat_ms:.3f}ms BW={bw_mbs:.1f}MB/s GOPS={gops:.2f} 0-LSB!"
        )

    # Verify standalone SFU outputs 0-LSB & collect metrics
    sfu_summary = []
    for job in sfu_jobs:
        tag = job["tag"]
        if not os.path.exists(job["out_file"]):
            print("=== RAW XSDB OUTPUT ===")
            print(out)
            raise FileNotFoundError(f"Missing output file {job['out_file']}")
        jrows = validate_sfu_rows(job, sfu_rows, poll_limit=poll_limit)
        raw = open(job["out_file"], "rb").read()[:job["out_bytes"]]
        got = np.frombuffer(raw, dtype=np.uint16).reshape(job["gold"].shape)
        mism = int(np.sum(got != job["gold"]))
        if mism != 0:
            idx = np.argwhere(got != job["gold"])[0]
            raise RuntimeError(f"SFU 0-LSB mismatch on silicon for {tag}: {mism}/{job['gold'].size} first={tuple(idx)}")
        tcycs = [(int(r["thi"]) << 32) | int(r["tlo"]) for r in jrows]
        ccycs = [int(r["ccl"]) for r in jrows]
        cyc_mean = float(np.mean(tcycs))
        lat_ms = cyc_mean / (freq_mhz * 1e3)
        sfu_summary.append({
            "tag": tag, "smode": job["smode"],
            "num_rows": job["num_rows"], "vec_len": job["vec_len"],
            "op_count": job["op_count"],
            "elems": int(job["gold"].size),
            "mismatches": mism,
            "total_cycles_runs": tcycs,
            "total_cycles_mean": cyc_mean,
            "core_cycles_mean": float(np.mean(ccycs)),
            "latency_ms": round(lat_ms, 5),
        })
        print(
            f"[PASS] SILICON {tag:<24} mode={job['smode']} {job['num_rows']}x{job['vec_len']} "
            f"total_cyc={cyc_mean:,.0f} core_cyc={np.mean(ccycs):,.0f} lat={lat_ms:.3f}ms 0-LSB!"
        )

    for tag, xd in xadc_rows.items():
        print(
            f"[XADC] {tag}: temp={xd['temp_c']} C, VCCINT={xd['vccint_v']} V, "
            f"VCCAUX={xd['vccaux_v']} V, VCCBRAM={xd['vccbram_v']} V, "
            f"VCCPINT={xd.get('vccpint_v', 0)} V, VCCPAUX={xd.get('vccpaux_v', 0)} V, "
            f"VCCDDR={xd.get('vccddr_v', 0)} V"
        )

    # Full 12-layer DeiT-Tiny PL+DDR3 summary (if --all and all required tags are present)
    full_model = None
    if mode_all:
        gmap = {r["tag"]: r for r in gemm_summary}
        smap = {r["tag"]: r for r in sfu_summary}
        req_g = {f"deit_{op.name}" for op in DEIT_TINY_GEMMS} | {
            "fused_m2_qk_197x64x197", "fused_m1_fc1_197x192x768"
        }
        req_s = {"sfu_b0_ln_197x192"}
        if req_g.issubset(gmap) and req_s.issubset(smap):
            unfused_gemm_cyc = sum(gmap[f"deit_{op.name}"]["cycles_mean"] * op.count_per_infer for op in DEIT_TINY_GEMMS)
            unfused_sfu_cyc = sum(r["total_cycles_mean"] * r["op_count"] for r in sfu_summary)
            unfused_tot_cyc = unfused_gemm_cyc + unfused_sfu_cyc

            # Fused: replace deit_mlp_fc1 + sfu_b0_ge with fused_m1_fc1_197x192x768,
            #        replace deit_attn_qk + sfu_b0_sm with fused_m2_qk_197x64x197
            fused_tot_cyc = (
                gmap["deit_patch_embed"]["cycles_mean"] * 1
                + gmap["deit_attn_qkv"]["cycles_mean"] * 12
                + gmap["fused_m2_qk_197x64x197"]["cycles_mean"] * 36
                + gmap["deit_attn_av"]["cycles_mean"] * 36
                + gmap["deit_attn_proj"]["cycles_mean"] * 12
                + gmap["fused_m1_fc1_197x192x768"]["cycles_mean"] * 12
                + gmap["deit_mlp_fc2"]["cycles_mean"] * 12
                + gmap["deit_cls_head"]["cycles_mean"] * 1
                + smap["sfu_b0_ln_197x192"]["total_cycles_mean"] * 25
            )
            total_macs = sum(op.total_macs for op in DEIT_TINY_GEMMS)
            unfused_ms = unfused_tot_cyc / (freq_mhz * 1e3)
            fused_ms = fused_tot_cyc / (freq_mhz * 1e3)
            full_model = {
                "freq_mhz": freq_mhz,
                "total_macs": total_macs,
                "unfused_gemm_cycles": unfused_gemm_cyc,
                "unfused_sfu_cycles": unfused_sfu_cyc,
                "unfused_total_cycles": unfused_tot_cyc,
                "unfused_ms": round(unfused_ms, 3),
                "unfused_fps": round(1000.0 / unfused_ms, 3),
                "unfused_eff_gops": round((2.0 * total_macs / 1e9) / (unfused_ms / 1e3), 3),
                "fused_total_cycles": fused_tot_cyc,
                "fused_ms": round(fused_ms, 3),
                "fused_fps": round(1000.0 / fused_ms, 3),
                "fused_eff_gops": round((2.0 * total_macs / 1e9) / (fused_ms / 1e3), 3),
                "fused_speedup": round(unfused_tot_cyc / fused_tot_cyc, 4),
            }
            print("\n=== FULL 12-LAYER DEIT-TINY SILICON PL+DDR3 SUMMARY ===")
            print(json.dumps(full_model, indent=2))

    return {
        "board": "ALINX AX7Z035B V2.0 (xc7z035ffg676-2)",
        "design": "vit_soc_v3",
        "freq_mhz": freq_mhz,
        "mode": "all" if mode_all else "smoke",
        "xsdb_wall_s": round(elapsed_wall, 2),
        "ddr_checks": ddr_rows,
        "illegal_checks": ill_rows,
        "xadc": xadc_rows,
        "gemm": gemm_summary,
        "sfu": sfu_summary,
        "full_model_12layer_pl_ddr3": full_model,
        "raw_res_rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-program", action="store_true")
    ap.add_argument("--replay-log", type=str, default=None,
                    help="Offline replay/audit a saved XSDB stdout log against existing bench_data/*.bin")
    ap.add_argument("--freq-mhz", type=float, default=150.0)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    if not args.smoke_only and not args.all:
        args.smoke_only = True

    data_dir = os.path.join(BUILD_DIR, "bench_data")
    os.makedirs(data_dir, exist_ok=True)

    ps7_init_path = PS7_INIT_TCL
    if not args.replay_log:
        bit_path, ps7_init_path = check_prerequisites(args.all, args.skip_program)
        if not args.skip_program:
            print(f"Programming {bit_path} via Vivado Hardware Manager...")
            program_bit_via_vivado(bit_path)

    tcl = [tcl_boot_header(ps7_init_path, poll_limit=POLL_LIMIT)]

    # 1) DDR3 smoke integrity at 3 physical addresses
    for addr in (0x02000000, 0x04000000, 0x10000000):
        pat = (addr ^ 0xA55A1234) & 0xFFFFFFFF
        tcl += [
            f"mwr {addr} {pat}",
            f"set rv [mrd_u32 {addr}]",
            f'puts "RES type=ddr addr={hex(addr)} exp={pat} got=$rv"',
        ]

    # 2) AXI-Lite register echo + PR #8 illegal-parameter check (STATUS == 0x6)
    tcl += [
        f"mwr {GEMM_BASE + 0x08} 1",
        f"mwr {GEMM_BASE + 0x0C} 0",
        f"mwr {GEMM_BASE + 0x10} 1",
        f"mwr {GEMM_BASE + 0x14} 0x00402040",
        f"mwr {GEMM_BASE + 0x40} 1",
        f"mwr {GEMM_BASE + 0x00} 1",
        "after 5",
        f"set st1 [mrd_u32 {GEMM_BASE + 0x04}]",
        'puts "RES type=illegal tag=mode1_k0 st=$st1"',
        f"mwr {GEMM_BASE + 0x0C} 1",
        f"mwr {GEMM_BASE + 0x10} 257",
        f"mwr {GEMM_BASE + 0x40} 2",
        f"mwr {GEMM_BASE + 0x00} 1",
        "after 5",
        f"set st2 [mrd_u32 {GEMM_BASE + 0x04}]",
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
            gold = sfu_gelu_q78(requant_q78(acc, rq_m, rq_s)).view(np.uint16)
        else:
            acc = (a.astype(np.int32) @ b.astype(np.int32)).astype(np.int32)
            gold = sfu_softmax_q78_to_uq015(requant_q78(acc, rq_m, rq_s))
        out_bytes = gold.nbytes
        tcl.append(
            f'run_gemm "{tag}" {fmode} {m} {k} {n} 64 32 64 {rq_m} {rq_s} '
            f'"{tcl_path(a_f)}" "{tcl_path(b_f)}" "{tcl_path(o_f)}" {out_bytes} {reps}'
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
            f'"{tcl_path(in_f)}" "{tcl_path(g_f)}" "{tcl_path(b_f)}" "{tcl_path(o_f)}" {out_bytes} {reps}'
        )
        sfu_jobs.append({
            "tag": tag, "smode": smode, "num_rows": num_rows, "vec_len": vec_len,
            "out_file": o_f, "gold": gold, "out_bytes": out_bytes,
            "op_count": op_count, "repeats": reps,
        })

    # Always run small smoke GEMM
    add_gemm_job("smoke_17x33x65", 0, 17, 33, 65, av_mat(17, 33), bv_mat(33, 65), reps=1)

    if args.all:
        reps = args.repeats
        # 1) All 8 unique DeiT-Tiny GEMM shapes (Mode 0, INT8->INT32)
        for op in DEIT_TINY_GEMMS:
            if op.name == "attn_qk" and os.path.exists(os.path.join(SIM_DIR, "deit_b0_qk_a.hex")):
                qa = load_hex_i8(os.path.join(SIM_DIR, "deit_b0_qk_a.hex"), 197, 64)
                qb = load_hex_i8(os.path.join(SIM_DIR, "deit_b0_qk_b.hex"), 64, 197)
                qc = load_hex_i32(os.path.join(SIM_DIR, "deit_b0_qk_c.hex"), 197, 197)
                add_gemm_job("deit_attn_qk", 0, op.M, op.K, op.N, qa, qb,
                             gold_override=qc, reps=reps, op_count=op.count_per_infer)
            else:
                add_gemm_job(f"deit_{op.name}", 0, op.M, op.K, op.N,
                             av_mat(op.M, op.K), bv_mat(op.K, op.N),
                             reps=reps, op_count=op.count_per_infer)

        # 2) On-Chip Fused Mode 1: GEMM -> Requant -> GELU (Q7.8)
        add_gemm_job("fused_m1_qk_197x64x197", 1, 197, 64, 197,
                     av_mat(197, 64), bv_mat(64, 197), rq_m=32, rq_s=10, reps=reps, op_count=1)
        add_gemm_job("fused_m1_fc1_197x192x768", 1, 197, 192, 768,
                     av_mat(197, 192), bv_mat(192, 768), rq_m=24, rq_s=10, reps=reps, op_count=12)

        # 3) On-Chip Fused Mode 2: GEMM -> Requant -> Softmax (UQ0.15)
        add_gemm_job("fused_m2_qk_197x64x197", 2, 197, 64, 197,
                     av_mat(197, 64), bv_mat(64, 197), rq_m=40, rq_s=10, reps=reps, op_count=36)

        # 4) Standalone sfu_0 (HP1) on real DeiT-Tiny Block-0 vectors (227,929 elements)
        ln_in = load_hex_u16(os.path.join(SIM_DIR, "sfu_ln_in.hex"), (197, 192)).view(np.int16)
        ln_g = load_hex_u16(os.path.join(SIM_DIR, "sfu_ln_gamma.hex"), (192,)).view(np.int16)
        ln_b = load_hex_u16(os.path.join(SIM_DIR, "sfu_ln_beta.hex"), (192,)).view(np.int16)
        ln_gold = load_hex_u16(os.path.join(SIM_DIR, "sfu_ln_gold.hex"), (197, 192))
        sm_in = load_hex_u16(os.path.join(SIM_DIR, "sfu_sm_in.hex"), (197, 197)).view(np.int16)
        sm_gold = load_hex_u16(os.path.join(SIM_DIR, "sfu_sm_gold.hex"), (197, 197))
        ge_in = load_hex_u16(os.path.join(SIM_DIR, "sfu_ge_in.hex"), (197, 768)).view(np.int16)
        ge_gold = load_hex_u16(os.path.join(SIM_DIR, "sfu_ge_gold.hex"), (197, 768))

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
        print(f"Launching XSDB on real AX7Z035B ({'all' if args.all else 'smoke-only'})...")
        t0 = time.time()
        out = run_xsdb("\n".join(tcl) + "\n", timeout_s=600)
        elapsed_wall = time.time() - t0
        log_path = os.path.join(BUILD_DIR, "_bench_xsdb_last.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"XSDB session completed in {elapsed_wall:.1f}s (raw log -> {log_path})")
        if "RES " not in out:
            print("=== RAW XSDB OUTPUT ===")
            print(out)

    result = evaluate_bench_results(
        out=out,
        gemm_jobs=gemm_jobs,
        sfu_jobs=sfu_jobs,
        freq_mhz=args.freq_mhz,
        mode_all=args.all,
        elapsed_wall=elapsed_wall,
        poll_limit=POLL_LIMIT,
        require_system_checks=True,
    )
    out_json = os.path.join(BUILD_DIR, "board_bench_results.json" if args.all else "board_smoke_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved silicon results -> {out_json}")


if __name__ == "__main__":
    main()
