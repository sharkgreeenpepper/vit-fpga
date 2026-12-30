"""AX7Z035B 上的 B6 回归。逐轮检查输出，区分 GEMM 核周期和写响应排空后的总周期。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

import board_bench_vit_soc_v3 as v3
import board_bench_vit_soc_v4 as v4
from deit_tiny_spec import DEIT_TINY_GEMMS
from sfu_fixed import sfu_gelu_q78, sfu_layernorm_q78, sfu_softmax_q78_to_uq015

BUILD = Path(__file__).resolve().parent / "build" / "vit_soc_v5"
STAGES = {"service": 0x50, "blocked": 0x54, "overlap": 0x58, "wall": 0x5C}
AFI_ADDRS = ("0xF800800C", "0xF800900C", "0xF800A00C")


def read_xsa_clock_mhz(zf, instances=("gemm_0", "sfu_0")):
    """从 XSA 的 .hwh 读取并核对算子时钟频率（MHz）。"""
    hwh_files = [name for name in zf.namelist() if name.endswith(".hwh")]
    if len(hwh_files) != 1:
        raise RuntimeError(f"XSA 中应包含恰好 1 个 .hwh 文件，实际为 {hwh_files}")
    root = ET.fromstring(zf.read(hwh_files[0]))
    freqs = {}
    for mod in root.findall(".//MODULE"):
        inst = mod.attrib.get("INSTANCE", "")
        if inst in instances:
            for port in mod.findall(".//PORT"):
                if port.attrib.get("NAME") == "aclk":
                    raw = port.attrib.get("CLKFREQUENCY")
                    if raw is None:
                        raise RuntimeError(f"HWH 中 {inst}.aclk 缺少 CLKFREQUENCY")
                    try:
                        hz = int(raw)
                    except ValueError as exc:
                        raise RuntimeError(f"HWH 中 {inst}.aclk CLKFREQUENCY 非整数: {raw}") from exc
                    freqs[inst] = hz
    missing = [inst for inst in instances if inst not in freqs]
    if missing:
        raise RuntimeError(f"HWH 中缺少算子时钟端口: {missing}")
    unique_hz = set(freqs.values())
    if len(unique_hz) != 1:
        raise RuntimeError(f"HWH 中算子时钟频率不一致: {freqs}")
    hz = unique_hz.pop()
    if hz <= 0 or hz % 1_000_000 != 0:
        raise RuntimeError(f"HWH 算子时钟频率非法: {hz} Hz")
    return hz // 1_000_000


def identify_build(directory):
    """防止板测混入其他构建的比特流、板级初始化文件或频率记录。"""
    bit = (directory / "vit_soc_v5.bit").read_bytes()
    init = (directory / "ps7_init.tcl").read_bytes()
    mhz = int((directory / "fabric_mhz.txt").read_text().strip())
    if mhz not in (150, 175) or not bit or not init:
        raise RuntimeError("构建信息错误")
    with zipfile.ZipFile(directory / "vit_soc_v5.xsa") as zf:
        for suffix, data in [(".bit", bit), ("ps7_init.tcl", init)]:
            files = [name for name in zf.namelist() if name.endswith(suffix)]
            if len(files) != 1 or zf.read(files[0]) != data:
                raise RuntimeError(f"XSA 和本地 {suffix} 不一致")
        xsa_mhz = read_xsa_clock_mhz(zf)
        if xsa_mhz != mhz:
            raise RuntimeError(f"fabric_mhz.txt ({mhz} MHz) 与 XSA HWH 时钟 ({xsa_mhz} MHz) 不一致")
    return mhz, hashlib.sha256(bit).hexdigest()


def isolate_before_programming():
    """热重配前隔离旧设计，避免 PS 端在时钟切换时接收不完整的 HP 事务。"""
    script = BUILD / "isolate.tcl"
    script.write_text("""connect
configparams force-mem-access 1
after 500
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 1200
catch {targets -set -nocase -filter {name =~ "ARM*#0"}; stop}
targets -set -nocase -filter {name =~ "APU*"}
mwr -force 0xF8000008 0xDF0D
mwr -force 0xF8000240 0xF
after 20
mwr -force 0xF8000900 0x0
after 20
mwr -force 0xF8000004 0x767B
puts "B6_ISOLATED"
disconnect
exit
""", encoding="utf8")
    proc = subprocess.run([v3.XSDB_BAT, str(script)], capture_output=True, text=True,
                          encoding="utf8", errors="replace", timeout=60)
    if proc.returncode or "B6_ISOLATED" not in proc.stdout:
        raise RuntimeError(proc.stdout + proc.stderr)


def boot_header(init):
    """沿用 B5 的 PS 隔离和二次复位，增加阶段计数及每轮输出快照。"""
    text = v4.tcl_boot_header_v4(str(init))
    fields = " ".join(f"{name}=[mrd_u32 {v3.GEMM_BASE + offset}]"
                      for name, offset in STAGES.items())
    if text.count(' fe=$fe"') != 1:
        raise RuntimeError("GEMM 日志格式不匹配")
    text = text.replace(' fe=$fe"', f' fe=$fe {fields}"')
    for base in (v3.C_BASE, v3.SFU_OUT_BASE):
        final = ('  }\n  set nwords [expr {($out_bytes + 3) / 4}]\n'
                 f'  mrd -bin -file "$out_file" {base} $nwords')
        if final not in text:
            raise RuntimeError("XSDB 输出格式不匹配")
        text = text.replace(final, '    set nwords [expr {($out_bytes + 3) / 4}]\n'
                            '    set dst "$out_file.$rep"\n'
                            '    if {$rep == $repeats-1} {set dst $out_file}\n'
                            f'    mrd -bin -file "$dst" {base} $nwords\n  }}')
    return text + """
foreach addr {0xF800800C 0xF800900C 0xF800A00C} {
  set level [mrd_u32 $addr]
  puts "B6_AFI addr=$addr level=$level"
  if {$level != 0} {error "HP FIFO not empty at $addr"}
}
"""


def validate_stages(row):
    try:
        svc, stall, overlap, wall = (int(row[key]) for key in STAGES)
        core = (int(row["chi"]) << 32) + int(row["clo"])
        mode = int(row["fmode"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("阶段计数器缺失或损坏") from exc
    if not (0 < core <= wall <= 0xffffffff and 0 <= overlap <= min(svc, core)
            and stall >= 0 and svc + stall <= wall and svc + core - overlap <= wall):
        raise RuntimeError(f"阶段计数器不一致 {row}")
    if (mode == 2 and not svc) or (mode != 2 and (svc or stall or overlap)):
        raise RuntimeError(f"Softmax 计数器与模式不符 {row}")


def check_snapshots(job):
    for rep in range(job["repeats"]):
        name = job["out_file"] + (f".{rep}" if rep + 1 < job["repeats"] else "")
        raw = Path(name).read_bytes()
        if len(raw) != (job["out_bytes"] + 3) // 4 * 4:
            raise RuntimeError(f"{name} 回读长度错误")
        if raw[:job["out_bytes"]] != job["gold"].tobytes():
            raise RuntimeError(f"{job['tag']} 第 {rep} 轮 0-LSB 比对失败")


def validate_session_log(out):
    """检查运行日志是否完整结束，且 HP0/1/2 三个读队列各记录一次并均为零。"""
    lines = [line.strip() for line in out.splitlines()]
    if "B6_FINISHED" not in lines:
        raise RuntimeError("日志缺少完整的 B6_FINISHED 结束标志")
    afi_rows = v3.parse_kv_lines(out, prefix="B6_AFI ")
    expected = {addr.upper() for addr in AFI_ADDRS}
    seen = [row.get("addr", "").upper() for row in afi_rows]
    if len(afi_rows) != len(AFI_ADDRS) or set(seen) != expected:
        raise RuntimeError(f"B6_AFI 记录缺失或重复: got={seen} exp={sorted(expected)}")
    for row in afi_rows:
        try:
            level = int(row["level"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"B6_AFI 队列深度缺失或损坏: {row}") from exc
        if level != 0:
            raise RuntimeError(f"B6_AFI 队列非空: {row}")


def resolve_run_paths(full, replay_log, build_dir=BUILD):
    """确定输入快照目录和输出 JSON 路径；回放时严格绑定日志所在归档目录。"""
    stem = "board_bench" if full else "board_smoke"
    if replay_log is not None:
        archive_dir = Path(replay_log).resolve().parent
        data_dir = archive_dir / (stem + "_data")
        if not data_dir.is_dir():
            raise FileNotFoundError(f"回放缺少快照目录: {data_dir}")
        out_json = archive_dir / (stem + "_replay_results.json")
        return archive_dir, data_dir, out_json, stem
    base = Path(build_dir)
    data_dir = base / (stem + "_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    out_json = base / (stem + "_results.json")
    return base, data_dir, out_json, stem


def evaluate(out, gemm, sfu, mhz, seconds, full):
    validate_session_log(out)
    rows = v3.parse_kv_lines(out)
    gr = [r for r in rows if r["type"] == "gemm"]
    sr = [r for r in rows if r["type"] == "sfu"]
    if len(gr) != sum(j["repeats"] for j in gemm) or len(sr) != sum(j["repeats"] for j in sfu):
        raise RuntimeError("回读记录数与计划不符")
    for job in gemm:
        for row in v3.validate_gemm_rows(job, gr):
            if tuple(int(row[k]) for k in ("fmode", "m", "k", "n")) != tuple(
                    job[k] for k in ("fmode", "M", "K", "N")):
                raise RuntimeError("GEMM 维度或模式不匹配")
            validate_stages(row)
    for job in sfu:
        for row in v3.validate_sfu_rows(job, sr):
            if any(int(row[k]) != job[k] for k in ("smode", "vec_len", "num_rows")):
                raise RuntimeError("SFU 维度或模式不匹配")
    for job in gemm + sfu:
        check_snapshots(job)
    result = v3.evaluate_bench_results(out, gemm, sfu, mhz, full, seconds,
                                       include_v3_cost_model=False)
    result["design"] = "vit_soc_v5"
    result["tile_cfg"] = dict(tm=64, tk=32, tn=128, p=128)
    if not {"idle", "load"}.issubset(result["xadc"]):
        raise RuntimeError("缺少 PS-XADC 采样")
    for op in result["gemm"]:
        runs = [r for r in gr if r["tag"] == op["tag"]]
        op["stage_cycles_mean"] = {k: float(np.mean([int(r[k]) for r in runs])) for k in STAGES}
    model = result.pop("full_model_12layer_pl_ddr3")
    result["core_based_model"] = model
    if full:
        if not model or len(gemm) != 12 or len(sfu) != 3:
            raise RuntimeError("全量测试应包含 15 项算子")
        wall = {op["tag"]: op["stage_cycles_mean"]["wall"] for op in result["gemm"]}
        replacements = {"mlp_fc1": "fused_m1_fc1_197x192x768", "attn_qk": "fused_m2_qk_197x64x197"}
        ln = next(op for op in result["sfu"] if op["smode"] == 2)["total_cycles_mean"] * 25
        fused = ln + sum(wall[replacements.get(op.name, "deit_" + op.name)] * op.count_per_infer
                         for op in DEIT_TINY_GEMMS)
        unfused = model["unfused_sfu_cycles"] + sum(
            wall["deit_" + op.name] * op.count_per_infer for op in DEIT_TINY_GEMMS)
        result["wall_model"] = {
            "fused_cycles": fused, "unfused_cycles": unfused,
            "fused_fps": mhz * 1e6 / fused, "unfused_fps": mhz * 1e6 / unfused,
            "qk_softmax_and_ln_share": (wall[replacements["attn_qk"]] * 36 + ln) / fused,
        }
        print("含写回尾部的 PL+DDR3 算子加权结果", result["wall_model"])
    return result


def build_jobs(full, repeats, directory, replay):
    jobs, sfus, calls = [], [], []

    def files(tag, arrays, count):
        paths = []
        for label, arr in arrays.items():
            path = directory / f"{tag}_{label}.bin"
            if not replay and arr is not None:
                arr.tofile(path)
            paths.append(f'"{path.as_posix()}"')
        output = directory / f"{tag}_out.bin"
        if not replay:
            output.unlink(missing_ok=True)
            for rep in range(count - 1):
                Path(f"{output}.{rep}").unlink(missing_ok=True)
        return str(output), " ".join(paths + [f'"{output.as_posix()}"'])

    def gemm(tag, m, k, n, mode=0, mult=256, shift=8, times=1, count=repeats):
        if tag == "deit_attn_qk":
            a = v3.load_hex_i8(Path(v3.SIM_DIR) / "deit_b0_qk_a.hex", m, k)
            b = v3.load_hex_i8(Path(v3.SIM_DIR) / "deit_b0_qk_b.hex", k, n)
        else:
            a, b = v3.av_mat(m, k), v3.bv_mat(k, n)
        gold = a.astype(np.int32) @ b.astype(np.int32)
        if tag == "deit_attn_qk":
            np.testing.assert_array_equal(gold, v3.load_hex_i32(Path(v3.SIM_DIR) / "deit_b0_qk_c.hex", m, n))
        if mode:
            q = v3.requant_q78(gold, mult, shift)
            gold = (sfu_gelu_q78(q) if mode == 1 else sfu_softmax_q78_to_uq015(q)).view(np.uint16)
        dst, args = files(tag, {"a": a, "b": b}, count)
        jobs.append(dict(tag=tag, fmode=mode, M=m, K=k, N=n, gold=gold, out_file=dst,
                         out_bytes=gold.nbytes, repeats=count, op_count=times))
        calls.append(f"run_gemm {tag} {mode} {m} {k} {n} 64 32 128 {mult} {shift} "
                     f"{args} {gold.nbytes} {count}")

    gemm("smoke_17x33x131", 17, 33, 131, count=1)
    if full:
        for op in DEIT_TINY_GEMMS:
            gemm("deit_" + op.name, op.M, op.K, op.N, times=op.count_per_infer)
        gemm("fused_m1_qk_197x64x197", 197, 64, 197, 1, 32, 10)
        gemm("fused_m1_fc1_197x192x768", 197, 192, 768, 1, 24, 10, 12)
        gemm("fused_m2_qk_197x64x197", 197, 64, 197, 2, 40, 10, 36)

        def load(name, shape):
            return v3.load_hex_u16(Path(v3.SIM_DIR) / f"sfu_{name}.hex", shape).view(np.int16)

        for name, mode, length, times in [("ln", 2, 192, 25), ("sm", 1, 197, 36), ("ge", 0, 768, 12)]:
            tag = f"sfu_b0_{name}_197x{length}"
            x = load(name + "_in", (197, length))
            g = b = None
            if mode == 2:
                g, b = load("ln_gamma", (length,)), load("ln_beta", (length,))
                gold = sfu_layernorm_q78(x, g, b)
            else:
                gold = sfu_softmax_q78_to_uq015(x) if mode else sfu_gelu_q78(x)
            gold = gold.view(np.uint16)
            np.testing.assert_array_equal(gold, load(name + "_gold", x.shape).view(np.uint16))
            dst, args = files(tag, {"in": x, "g": g, "b": b}, repeats)
            sfus.append(dict(tag=tag, smode=mode, num_rows=197, vec_len=length, out_file=dst,
                             gold=gold, out_bytes=gold.nbytes, op_count=times, repeats=repeats))
            calls.append(f"run_sfu {tag} {mode} {length} 197 {args} {gold.nbytes} {repeats}")
    return jobs, sfus, calls


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--replay-log", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("重复次数必须为正")
    if args.replay_log:
        out = args.replay_log.read_text(encoding="utf8")
        validate_session_log(out)
        meta, = v3.parse_kv_lines(out, prefix="B6_BUILD ")
        mhz, digest = int(meta["mhz"]), meta["sha256"]
        if mhz not in (150, 175):
            raise RuntimeError("日志中的频率错误")
    else:
        mhz, digest = identify_build(BUILD)
    _, data, out_json, stem = resolve_run_paths(args.all, args.replay_log, build_dir=BUILD)
    jobs, sfus, calls = build_jobs(args.all, args.repeats, data, bool(args.replay_log))
    elapsed = 0
    if not args.replay_log:
        init = BUILD / "ps7_init.tcl"
        if not init.is_file():
            raise FileNotFoundError(init)
        script = [boot_header(init), f'puts "B6_BUILD mhz={mhz} sha256={digest}"']
        for addr in (0x02000000, 0x04000000, 0x10000000):
            pat = addr ^ 0xA55A1234
            script += [f"mwr {addr} {pat}", f'puts "RES type=ddr addr={addr:#x} exp={pat} got=[mrd_u32 {addr}]"']
        for tag, k, n, mode in [("mode1_k0", 0, 1, 1), ("mode2_n257", 1, 257, 2)]:
            for offset, val in [(8, 1), (12, k), (16, n), (20, 0x802040), (64, mode), (0, 1)]:
                script.append(f"mwr {v3.GEMM_BASE + offset} {val}")
            script += ["after 5", f'puts "RES type=illegal tag={tag} st=[mrd_u32 {v3.GEMM_BASE+4}]"']
        script += ["log_xadc idle", *calls, "log_xadc load", 'puts "B6_FINISHED"', "disconnect", "exit"]
        path = BUILD / (stem + ".tcl")
        path.write_text("\n".join(script) + "\n", encoding="utf8")
        isolate_before_programming()
        v3.program_bit_via_vivado(str(BUILD / "vit_soc_v5.bit"))
        started = time.monotonic()
        proc = subprocess.run([v3.XSDB_BAT, str(path)], capture_output=True, text=True,
                              encoding="utf8", errors="replace", timeout=600)
        elapsed = time.monotonic() - started
        out = proc.stdout + "\n" + proc.stderr
        (BUILD / (stem + ".log")).write_text(out, encoding="utf8")
        if proc.returncode:
            raise RuntimeError(out[-2000:])
        validate_session_log(out)
    result = evaluate(out, jobs, sfus, mhz, elapsed, args.all)
    result["bit_sha256"] = digest
    result["replay"] = bool(args.replay_log)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
