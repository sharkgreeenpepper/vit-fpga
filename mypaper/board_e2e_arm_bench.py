"""AX7Z035B 上交替执行两种 12 层推理，回读每轮原始计时和 logits。"""
import argparse
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

import numpy as np
from PIL import Image

import board_bench_vit_soc_v5 as b6
from arm_reference import arm_logits
from deit_tiny_quant import forward_deit_tiny
from deit_tiny_spec import DEIT_TINY_GEMMS, tiled_traffic_bytes
from export_vit_runtime import pack_deit_tiny_runtime
from sw.build_arm_runtime import BUILD, SW, build

SLOT = 4096
TIMES = ("t_e2e", "t_pl_gemm", "t_pl_sfu", "t_arm_post_quant", "t_cache_maint")
STATS = struct.Struct("<9QIIif")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patches(image):
    with Image.open(image) as im:
        w, h = im.size
        im = im.convert("RGB").resize((256*w//min(w, h), 256*h//min(w, h)), Image.Resampling.BICUBIC)
        x, y = round((im.width-224)/2), round((im.height-224)/2)
        rgb = np.asarray(im.crop((x, y, x+224, y+224)), np.float32) / np.float32(255)
    rgb -= np.float32([0.485, 0.456, 0.406])
    rgb /= np.float32([0.229, 0.224, 0.225])
    return rgb.reshape(14, 16, 14, 16, 3).transpose(0, 2, 4, 1, 3).reshape(196, 768)


def session(init, repeats, weights, image, elf, output):
    return b6.boot_header(init) + f"""
targets -set -nocase -filter {{name =~ "ARM*#0"}}
catch {{stop}}
rst -processor
after 200
catch {{stop}}
dow -data {{{weights.as_posix()}}} 0x02000000
dow -data {{{image.as_posix()}}} 0x03000000
dow {{{elf.as_posix()}}}
mwr 0x08000000 0
mwr 0x08000004 {repeats}
mwr 0x08000008 0
con
targets -set -nocase -filter {{name =~ "APU*"}}
set status 0
for {{set i 0}} {{$i < {200*repeats} && !$status}} {{incr i}} {{
    after 100
    set status [mrd_u32 0x08000000]
}}
set count [mrd_u32 0x08000008]
puts [format "B7 status=0x%08x rounds=%d" $status $count]
targets -set -nocase -filter {{name =~ "ARM*#0"}}
catch {{stop}}
puts [rrd pc]
if {{$status != 0xB7000001 || $count != {2*repeats}}} {{error "B7 incomplete"}}
targets -set -nocase -filter {{name =~ "APU*"}}
mrd -bin -file {{{output.as_posix()}}} 0x08001000 {2*repeats*SLOT//4}
puts "B6_FINISHED"
disconnect
exit
"""


def compare(ref, logits):
    a, b = ref.astype(np.float64), logits.astype(np.float64)
    signal, err = a @ a, (a-b) @ (a-b)
    if not (np.isfinite(signal) and signal > 0 and np.isfinite(b @ b) and b @ b > 0):
        raise ValueError("无效 logits")
    return dict(top1_match=bool(a.argmax() == b.argmax()),
                cosine=float(a @ b / np.sqrt(signal * (b @ b))),
                sqnr_db=float(10 * np.log10(signal / err)) if err else "inf")


def expected_workload(fused):
    """按 B7 调度推导 GEMM 的 A/B 有效读字节数和独立 SFU 元素数。"""
    gemm_bytes = 0
    sfu_elems = (2 * 12 + 1) * 197 * 192  # 每层两次 LayerNorm，分类前再做一次
    for op in DEIT_TINY_GEMMS:
        # 融合 FC1 额外使用一个 K 瓦片编码偏置。
        k = op.K + 32 if fused and op.name == "mlp_fc1" else op.K
        a, b, _ = tiled_traffic_bytes(op.M, k, op.N, tm=64, tk=32, tn=128)
        gemm_bytes += (a + b) * op.count_per_infer
        if not fused and op.name in ("attn_qk", "mlp_fc1"):
            sfu_elems += op.M * op.N * op.count_per_infer
    return gemm_bytes, sfu_elems


def evaluate(raw, repeats, freq, ref, quantized):
    if repeats < 1 or freq <= 0 or len(raw) != 2*repeats*SLOT or ref.shape != (1000,):
        raise ValueError("邮箱或参考结果尺寸错误")
    workloads = (expected_workload(False), expected_workload(True))
    rows = []
    for i in range(2*repeats):
        offset = i*SLOT
        if struct.unpack_from("<II", raw, offset + SLOT-8) != (i, i % 2):
            raise ValueError("回读轮次或模式错误")
        fields = STATS.unpack_from(raw, offset)
        gemm_cycles, gemm_bytes, sfu_cycles, sfu_elems = fields[:4]
        ticks = dict(zip(TIMES, fields[4:9]))
        gemm, sfu, pred, score = fields[9:]
        if (gemm, sfu) != (122, 25 if i % 2 else 73) or not gemm_cycles or not sfu_cycles:
            raise ValueError(f"调度计数错误 {fields}")
        expected_bytes, expected_elems = workloads[i % 2]
        if gemm_bytes != expected_bytes:
            raise ValueError(f"邮箱槽 {i} gemm_bytes={gemm_bytes}，预期 {expected_bytes}")
        if sfu_elems != expected_elems:
            raise ValueError(f"邮箱槽 {i} sfu_elems={sfu_elems}，预期 {expected_elems}")
        if not all(ticks.values()) or sum(fields[5:9]) != fields[4]:
            raise ValueError("计时不完整")
        logits = np.frombuffer(raw, "<f4", 1000, offset+STATS.size)
        if pred != logits.argmax() or score != logits.max():
            raise ValueError("ARM 分类与回读不符")
        expected = quantized[i % 2]
        if expected.shape != (1000,) or not np.array_equal(logits, expected):
            raise ValueError(f"第 {i} 轮与同口径量化参考不符，最大误差 {np.max(np.abs(logits-expected))}")
        rows.append(dict(round=i//2, fused=bool(i % 2), ticks=ticks,
                         gemm_calls=gemm, sfu_calls=sfu, gemm_cycles=gemm_cycles,
                         gemm_bytes=gemm_bytes, sfu_cycles=sfu_cycles, sfu_elems=sfu_elems,
                         top1=pred, score=score, logits_sha256=hashlib.sha256(logits).hexdigest(),
                         quantized_top1=int(expected.argmax()), max_abs_vs_quantized=0.0,
                         vs_fp32=compare(ref, logits)))
    summary = {}
    for mode, name in enumerate(("unfused", "fused")):
        runs = rows[mode::2]
        if len({r["logits_sha256"] for r in runs}) != 1:
            raise ValueError(f"{name} 重复推理结果不一致")
        summary[name] = {t: sum(r["ticks"][t] for r in runs)*1000/(freq*repeats) for t in TIMES}
    return dict(reference_top1=int(ref.argmax()), timer_hz=freq, mean_ms=summary, runs=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("重复次数应在 1 到 100 之间")
    mhz, bit_sha = b6.identify_build(b6.BUILD)
    init = b6.BUILD / "ps7_init.tcl"
    if mhz != 175 or not re.search(r"^set APU_FREQ\s+666666666\s*$", init.read_text(), re.M):
        raise ValueError("需要 175 MHz v5 和 666666666 Hz APU")
    elf = build()
    weights = BUILD / "deit_tiny_weights.bin"
    header = BUILD / "vit_model_layout.h"
    image = BUILD / "patches.bin"
    output = BUILD / "mail.bin"
    w = dict(np.load(args.weights))
    pack_deit_tiny_runtime(w, weights, header, shared_fc1=True)
    if header.read_text() != (SW / header.name).read_text():
        raise ValueError("权重布局与 ELF 不匹配")
    inputs = patches(args.image)
    inputs.tofile(image)
    ref = forward_deit_tiny(inputs, w, mode="fp32")[0].reshape(1000)
    quantized = [arm_logits(inputs, w, fused) for fused in (False, True)]
    print("Python FP32 Top-1", ref.argmax(), "bit", bit_sha)
    script = BUILD / "e2e.tcl"
    script.write_text(session(init, args.repeats, weights, image, elf, output), encoding="utf8")
    output.unlink(missing_ok=True)
    b6.isolate_before_programming()
    with chdir(BUILD):
        b6.v3.program_bit_via_vivado(str(b6.BUILD / "vit_soc_v5.bit"))
    proc = subprocess.run([b6.v3.XSDB_BAT, str(script)], capture_output=True, text=True,
                          encoding="utf8", errors="replace", timeout=240+25*args.repeats)
    log = proc.stdout + "\n" + proc.stderr
    (BUILD / "e2e.log").write_text(log, encoding="utf8")
    if proc.returncode or "B6_FINISHED" not in log:
        raise RuntimeError(log[-1500:])
    b6.validate_session_log(log)
    result = evaluate(output.read_bytes(), args.repeats, 333333333, ref, quantized)
    result.update(bit_sha256=bit_sha, fabric_mhz=mhz, image=args.image.name,
                  image_sha256=digest(args.image), elf_sha256=digest(elf),
                  weights_sha256=digest(weights), patches_sha256=digest(image),
                  npz_sha256=digest(args.weights), mailbox_sha256=digest(output),
                  afi=b6.v3.parse_kv_lines(log, prefix="B6_AFI "))
    (BUILD / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result["mean_ms"])
    for row in result["runs"][:2]:
        print(row)


if __name__ == "__main__":
    main()
