"""Master's Thesis High-Resolution Vector Figure Generator (9 Figures for Appendix A).

Generates 9 publication-grade vector (PDF) + 300 DPI PNG figures strictly aligned with
verified experimental reports (M1–M4, Direction A/B, Phase B1–B7) and repository JSON
artifacts (`imagenet_eval_50k.json`, `b7_00000293.json`, `b7_00002138.json`).

Every figure explicitly annotates its evidence boundary (Analytical / Python 50k Eval /
XSim 2025.2 / Vivado OOC or Full-SoC P&R / AX7Z035B V2.0 Silicon Measurement) and never
mixes vectorless power estimates with real-board GOPS/W.

Usage:
    python vit_z7035/plot_thesis_figures.py
    python vit_z7035/plot_thesis_figures.py --out-dir mypaper/build/thesis_figures --formats pdf png
"""
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "mypaper" / "build" / "thesis_figures"

# Cohesive Okabe-Ito / IEEE academic palette (colorblind-safe)
C_NAVY = "#1F4E79"
C_BLUE = "#2E86AB"
C_TEAL = "#1B9E77"
C_ORANGE = "#D95F02"
C_PURPLE = "#7570B3"
C_RED = "#C0392B"
C_SLATE = "#6C7A89"
C_LIGHT = "#D6EAF8"
C_GOLD = "#E6A817"


def configure_matplotlib_style() -> str:
    """Configure Chinese + English academic typography with graceful fallback."""
    available = {f.name for f in fm.fontManager.ttflist}
    cjk_candidates = ["SimSun", "Microsoft YaHei", "Noto Serif SC", "Noto Sans SC", "SimHei"]
    chosen_cjk = next((name for name in cjk_candidates if name in available), "DejaVu Sans")
    sans_list = [chosen_cjk, "Times New Roman", "DejaVu Sans"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans_list,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "figure.titlesize": 12.5,
        "figure.titleweight": "bold",
        "axes.linewidth": 0.9,
        "grid.linestyle": "--",
        "grid.alpha": 0.45,
        "grid.linewidth": 0.6,
    })
    return chosen_cjk


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, formats: Sequence[str], dpi: int = 300) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
        saved.append(p)
    plt.close(fig)
    return saved


def _clean_axes(ax: plt.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _add_boundary_note(fig: plt.Figure, note: str) -> None:
    fig.text(
        0.5, -0.02, note,
        ha="center", va="top", fontsize=8.0, color="#4A5568", style="italic"
    )


def load_imagenet_50k() -> Dict:
    path = REPO_ROOT / "vit_z7035" / "imagenet_eval_50k.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_b7_mean_breakdown() -> Dict[str, Dict[str, float]]:
    """Compute equal-weight 6-frame average across b7_00000293.json and b7_00002138.json."""
    files = [
        REPO_ROOT / "mypaper" / "b7_00000293.json",
        REPO_ROOT / "mypaper" / "b7_00002138.json",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        "unfused": {k: [] for k in ("t_e2e", "t_pl_gemm", "t_pl_sfu", "t_arm_post_quant", "t_cache_maint")},
        "fused": {k: [] for k in ("t_e2e", "t_pl_gemm", "t_pl_sfu", "t_arm_post_quant", "t_cache_maint")},
    }
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        for mode in ("unfused", "fused"):
            for k in agg[mode]:
                agg[mode][k].append(float(data["mean_ms"][mode][k]))
    return {
        mode: {k: float(np.mean(vals)) for k, vals in d.items()}
        for mode, d in agg.items()
    }


# ---------------------------------------------------------------------------
# Fig 3-1: DeiT-Tiny 8-class 122 GEMM workload (MMACs & Input Read MB)
# ---------------------------------------------------------------------------
def plot_fig3_1_deit_workload(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    ops = [
        "patch_embed\n(1×)",
        "attn_qkv\n(12×)",
        "attn_qk\n(36×)",
        "attn_av\n(36×)",
        "attn_proj\n(12×)",
        "mlp_fc1\n(12×)",
        "mlp_fc2\n(12×)",
        "cls_head\n(1×)",
    ]
    mmacs = np.array([28.90, 261.44, 89.42, 89.42, 87.15, 348.59, 348.59, 0.19])
    read_mb = np.array([3.55, 32.04, 11.25, 10.96, 10.68, 42.71, 42.71, 0.19])

    x = np.arange(len(ops))
    w = 0.38
    fig, ax1 = plt.subplots(figsize=(8.6, 4.2))
    _clean_axes(ax1, keep_right=True)

    b1 = ax1.bar(x - w / 2, mmacs, width=w, color=C_NAVY, label="计算量 (MMACs)", zorder=3)
    ax1.set_ylabel("单帧计算量 (MMACs)", color=C_NAVY)
    ax1.tick_params(axis="y", labelcolor=C_NAVY)
    ax1.set_ylim(0, 420)
    ax1.grid(axis="y")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w / 2, read_mb, width=w, color=C_ORANGE, alpha=0.88,
                 label="16³ 分块输入读量 (MB)", zorder=3)
    ax2.set_ylabel("16×16×16 分块输入读量 (MB)", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2.set_ylim(0, 52)

    for rect, v in zip(b1, mmacs):
        pct = v / mmacs.sum() * 100.0
        lbl = f"{v:.1f}\n({pct:.1f}%)" if v >= 10 else f"{v:.2f}"
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 6, lbl,
                 ha="center", va="bottom", fontsize=7.6, color=C_NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ops)
    ax1.set_title("图 3-1  DeiT-Tiny（224×224, batch=1）8 类 122 次 GEMM 计算量与访存读量分布")

    handles = [b1, b2]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    _add_boundary_note(fig, "数据口径：DeiT-Tiny 解析统计（合计 1.254 GMACs / 154.10 MB），MLP 占 55.6%，Attention 占 42.1%。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_1_deit_workload", formats)


# ---------------------------------------------------------------------------
# Fig 3-2: 12-Layer Per-Block P2-Twin Calibration MSE Reduction
# ---------------------------------------------------------------------------
def plot_fig3_2_p2_calib_mse(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    blocks = np.arange(12)
    mse_k0 = np.array([
        5.05e-4, 5.18e-4, 1.69e-4, 1.83e-4, 1.95e-4, 9.27e-4,
        9.95e-4, 1.15e-3, 1.45e-3, 9.80e-4, 6.00e-4, 1.95e-4,
    ])
    mse_opt = np.array([
        2.19e-5, 1.43e-5, 1.26e-5, 7.19e-6, 5.35e-6, 9.71e-6,
        1.08e-5, 1.05e-5, 9.22e-6, 6.21e-6, 5.24e-6, 5.55e-6,
    ])
    best_k = [4, 4, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4]
    ratio = mse_k0 / mse_opt

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    _clean_axes(ax)
    ax.plot(blocks, mse_k0, marker="s", color=C_RED, linewidth=2.0, markersize=6,
            label="均匀量化基线 (k=0)")
    ax.plot(blocks, mse_opt, marker="o", color=C_TEAL, linewidth=2.2, markersize=6.5,
            label="真双子矩阵纯移位校准 (最优 k*)")
    ax.fill_between(blocks, mse_opt, mse_k0, color=C_TEAL, alpha=0.10)
    ax.set_yscale("log")
    ax.set_ylim(2.5e-6, 4.0e-3)
    ax.set_yticks([1e-5, 1e-4, 1e-3])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"$10^{{{int(round(np.log10(y)))}}}$"))
    ax.set_xticks(blocks)
    ax.set_xticklabels([f"B{i}\n(k={best_k[i]})" for i in blocks])
    ax.set_ylabel("三头平均 Attention 输出 MSE（对数坐标）")
    ax.set_xlabel("Transformer Block 序号与校准最优右移位 k*")
    ax.set_title("图 3-2  消除二次量化后 12 层纯移位校准的 Attention 输出 MSE 降幅")
    ax.grid(True, which="both", axis="y")

    for i in blocks:
        y_pos = np.sqrt(mse_k0[i] * mse_opt[i])
        ax.text(i, y_pos, f"{ratio[i]:.1f}×", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.78))

    ax.legend(loc="upper right", frameon=True, facecolor="white")
    _add_boundary_note(fig, "数据口径：Python 128 张无标签样本校准（降幅 13.4×–157.8×）；独立 128 张零重叠训练图复核得到相同序列 4,4,3,3,3,4,4,4,4,4,4,4。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_2_p2_calib_mse", formats)


# ---------------------------------------------------------------------------
# Fig 3-3: Full 50k / Heldout 49,872 ImageNet-1k 8-Mode & A->B->C->D Ablation
# ---------------------------------------------------------------------------
def plot_fig3_3_imagenet_50k_ablation(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    data = load_imagenet_50k()
    order = [
        ("fp32", "FP32\n基线", C_SLATE),
        ("uniform_int8", "Uniform\nINT8", C_BLUE),
        ("uniform_int8_hw_sfu", "Uniform\n+SFU", C_BLUE),
        ("twin_int8", "朴素 Twin\n(反例)", C_RED),
        ("twin_int8_hw_sfu", "A: 朴素\n+SFU", C_RED),
        ("b1_attn_only_hw_sfu", "B: 真 A@V\n(k=3)", C_ORANGE),
        ("p2twin_k3_hw_sfu", "C: +真GELU\n(k=3)", C_PURPLE),
        ("p2twin_int8_hw_sfu", "D: +校准k*\n(本文)", C_TEAL),
    ]
    top1_50k = [data["modes"][k]["top1_pct"] for k, _, _ in order]
    top1_49k = [data["heldout_49872"][k]["top1_pct"] for k, _, _ in order]
    labels = [lbl for _, lbl, _ in order]
    colors = [c for _, _, c in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: 8-mode Top-1 comparison (50k vs 49,872)
    _clean_axes(ax1)
    x = np.arange(len(order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, top1_50k, width=w, color=colors, edgecolor="#222222", linewidth=0.5,
                 label="全量 50,000 张", zorder=3)
    b2 = ax1.bar(x + w / 2, top1_49k, width=w, color=colors, alpha=0.45, hatch="///",
                 edgecolor="#222222", linewidth=0.5, label="严格留出 49,872 张", zorder=3)
    ax1.axhline(top1_50k[0], color=C_SLATE, linestyle=":", linewidth=1.2, zorder=2)
    ax1.set_ylim(71.30, 72.42)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("ImageNet-1k Top-1 准确率 (%)")
    ax1.set_title("(a) 8 模式全量 50k 与 49,872 留出集对比")
    ax1.grid(axis="y")
    for rect, v in zip(b1, top1_50k):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.025, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Right: A -> B -> C -> D causal step gain (+209 images total)
    _clean_axes(ax2)
    steps = ["B-A\n真 A@V\n(消除二次量化)", "C-B\n真 GELU→FC2\n(消除二次量化)", "D-C\n逐层校准\n纯移位 k*", "D-A\n组合总增益"]
    deltas = [0.268, 0.110, 0.040, 0.418]
    counts = ["+134张\n(64.1%)", "+55张\n(26.3%)", "+20张\n(9.6%)", "+209张\n(总计)"]
    step_colors = [C_ORANGE, C_PURPLE, C_TEAL, C_NAVY]
    sx = np.arange(len(steps))
    bars = ax2.bar(sx, deltas, width=0.55, color=step_colors, zorder=3)
    ax2.set_ylim(0, 0.52)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(steps, fontsize=7.8)
    ax2.set_ylabel("全量 50k ΔTop-1 增益 (%)")
    ax2.set_title("(b) A→B→C→D 控制变量增量拆解")
    ax2.grid(axis="y")
    for rect, dv, cnt in zip(bars, deltas, counts):
        ax2.text(rect.get_x() + rect.get_width() / 2, dv + 0.012, f"+{dv:.3f}%\n{cnt}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    fig.suptitle("图 3-3  DeiT-Tiny 完整 ImageNet-1k 8 模式精度评测与二次量化消除因果拆解")
    _add_boundary_note(fig, "数据口径：Python 精确 INT8×INT8→INT32 与 0-LSB 定点硬件 SFU 黄金模型（timm/deit_tiny_patch16_224.fb_in1k）；D 组相对 FP32 仅 -0.06% Top-1。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_3_imagenet_50k_ablation", formats)


# ---------------------------------------------------------------------------
# Fig 4-1: Three-Way Memory-Constrained Ablation (M1)
# ---------------------------------------------------------------------------
def plot_fig4_1_memory_ablation(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    cases = [
        "4×8×4\nBW=1, L=1",
        "4×8×4\nBW=2, L=1",
        "4×8×4\nBW=4, L=1",
        "4×8×4\nBW=2, L=3",
        "8×16×8\nBW=2, L=1",
    ]
    cache_gain = np.array([4.85, 5.56, 5.85, 7.27, 6.34])
    par_gain = np.array([1.36, 1.53, 1.58, 1.28, 2.31])

    x = np.arange(len(cases))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.1))
    _clean_axes(ax)
    b1 = ax.bar(x - w / 2, cache_gain, width=w, color=C_NAVY, label="片上缓存复用 + 打包收益 (serial / cached-1MAC)", zorder=3)
    b2 = ax.bar(x + w / 2, par_gain, width=w, color=C_ORANGE, label="4× 计算并行度增量 (cached-1MAC / HG-PIPE 4MAC)", zorder=3)
    ax.axhline(4.0, color=C_RED, linestyle="--", linewidth=1.1, label="理想 4× 并行度上限")
    ax.set_ylim(0, 8.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cases)
    ax.set_ylabel("周期加速比 (×)")
    ax.set_title("图 4-1  存储约束三路消融：缓存复用收益与计算并行度增量分离")
    ax.grid(axis="y")

    for rect, v in zip(b1, cache_gain):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.14, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_NAVY)
    for rect, v in zip(b2, par_gain):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.14, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_ORANGE)

    ax.legend(loc="upper left", frameon=True, facecolor="white")
    _add_boundary_note(fig, "数据口径：Vivado XSim 2025.2 行为级共享存储模型仿真（阶段 M1，5/5 用例通过，非 DDR/板测数据）。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_1_memory_ablation", formats)


# ---------------------------------------------------------------------------
# Fig 4-2: Vitis HLS Estimate vs Unified Vivado OOC Synthesis (M2)
# ---------------------------------------------------------------------------
def plot_fig4_2_hls_vs_vivado_ooc(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    labels = [
        "hg_top 4×8×4\n(4 MAC, 固定)",
        "hg_top 8×16×8\n(4 MAC, 固定)",
        "matmul_serial_wait\n(1 MAC, 任意维)",
        "gemm_tiled_core\n(8 MAC, 任意维分块)",
    ]
    hls_lut = np.array([1360, 1431, 0, 0])
    vivado_lut = np.array([481, 544, 319, 2038])
    hls_ff = np.array([779, 809, 0, 0])
    vivado_ff = np.array([284, 314, 356, 1012])

    x = np.arange(len(labels))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1))

    # Left: LUT
    _clean_axes(ax1)
    b_hls = ax1.bar(x[:2] - w / 2, hls_lut[:2], width=w, color=C_RED, alpha=0.82, label="Vitis HLS 原估算", zorder=3)
    b_viv = ax1.bar(x + np.array([w / 2, w / 2, 0.0, 0.0]), vivado_lut, width=w, color=C_NAVY, label="Vivado 统一 OOC 综合", zorder=3)
    ax1.set_ylim(0, 2450)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Slice LUTs")
    ax1.set_title("(a) Slice LUT 对比（HLS 偏高 2.63×–2.83×）")
    ax1.grid(axis="y")
    for rect, v in zip(b_hls, hls_lut[:2]):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 35, f"{int(v)}", ha="center", va="bottom", fontsize=8.2, color=C_RED, fontweight="bold")
    for rect, v in zip(b_viv, vivado_lut):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 35, f"{int(v)}", ha="center", va="bottom", fontsize=8.2, color=C_NAVY, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Right: FF
    _clean_axes(ax2)
    b_hls_f = ax2.bar(x[:2] - w / 2, hls_ff[:2], width=w, color=C_ORANGE, alpha=0.85, label="Vitis HLS 原估算", zorder=3)
    b_viv_f = ax2.bar(x + np.array([w / 2, w / 2, 0.0, 0.0]), vivado_ff, width=w, color=C_TEAL, label="Vivado 统一 OOC 综合", zorder=3)
    ax2.set_ylim(0, 1220)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Slice FF")
    ax2.set_title("(b) Slice FF 对比（含 9 DSP 分块核心）")
    ax2.grid(axis="y")
    for rect, v in zip(b_hls_f, hls_ff[:2]):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 20, f"{int(v)}", ha="center", va="bottom", fontsize=8.2, color=C_ORANGE, fontweight="bold")
    for rect, v in zip(b_viv_f, vivado_ff):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 20, f"{int(v)}", ha="center", va="bottom", fontsize=8.2, color=C_TEAL, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    fig.suptitle("图 4-2  Vitis HLS 估计口径与 Vivado 2025.2 统一 OOC 综合资源对比")
    _add_boundary_note(fig, "数据口径：Vivado 2025.2 OOC 综合（xc7z035fbg676-2，阶段 M2）；gemm_tiled_core 仅占 1.19% LUT 与 1.00% DSP，100 MHz WNS=+3.591 ns。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_2_hls_vs_vivado_ooc", formats)


# ---------------------------------------------------------------------------
# Fig 4-3: P ∈ {8, 16, 32, 64} Roofline Knee & Pareto Curve (Direction A)
# ---------------------------------------------------------------------------
def plot_fig4_3_pareto_roofline(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    ps = np.array([8, 16, 32, 64])
    gops_bw2 = np.array([1.45, 2.75, 4.97, 6.93])
    gops_bw4 = np.array([1.45, 2.79, 5.15, 8.82])
    gops_bw8 = np.array([1.45, 2.80, 5.21, 9.09])

    luts = np.array([6.948, 7.310, 8.987, 11.303])  # kLUT
    gops_per_klut = np.array([0.209, 0.382, 0.573, 0.781])
    dsps = np.array([10, 18, 34, 66])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))

    # Left: P x BW Roofline scaling
    _clean_axes(ax1)
    ax1.plot(ps, gops_bw8, marker="^", color=C_TEAL, linewidth=2.0, label="BW = 8 B/clk (理想)")
    ax1.plot(ps, gops_bw4, marker="o", color=C_NAVY, linewidth=2.2, label="BW = 4 B/clk")
    ax1.plot(ps, gops_bw2, marker="s", color=C_RED, linewidth=2.2, linestyle="--", label="BW = 2 B/clk (受限)")
    ax1.annotate("Roofline 拐点\nLoad/Comp=1.53×\n(进入带宽受限区)",
                 xy=(64, 6.93), xytext=(36, 7.45),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 fontsize=8.0, color=C_RED, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor=C_RED, lw=0.7))
    ax1.set_xticks(ps)
    ax1.set_xlabel("MAC 并行度 P（32×32×64 分块，100 MHz）")
    ax1.set_ylabel("DeiT-Tiny 全网有效算力 (GOPS)")
    ax1.set_ylim(0, 10.6)
    ax1.set_title("(a) 不同带宽下的并行度扩展与拐点切换")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Right: Pareto frontier (kLUT vs GOPS, color/annotate GOPS/kLUT & DSP)
    _clean_axes(ax2)
    ax2.plot(luts, gops_bw4, color=C_BLUE, linewidth=1.8, linestyle="-", zorder=2)
    sc = ax2.scatter(luts, gops_bw4, s=dsps * 4.2 + 40, c=gops_per_klut, cmap="viridis",
                     edgecolors="#111111", linewidth=0.9, zorder=4)
    offsets = [(0.18, -0.52), (0.28, -0.25), (0.25, -0.35), (-3.55, -0.38)]
    for p, kl, g, eff, dsp, (dx, dy) in zip(ps, luts, gops_bw4, gops_per_klut, dsps, offsets):
        tag = f"P={p} ({dsp} DSP)\n{eff:.3f} GOPS/kLUT"
        if p == 64:
            tag = f"P=64 最优拐点 ({dsp} DSP)\n{eff:.3f} GOPS/kLUT (3.74×)"
        ax2.text(kl + dx, g + dy, tag, fontsize=7.8,
                 fontweight="bold" if p == 64 else "normal",
                 color=C_NAVY if p == 64 else "#222222")
    ax2.set_xlim(6.2, 12.6)
    ax2.set_ylim(0.5, 10.2)
    ax2.set_xlabel("布局布线后 Slice LUTs (kLUT)")
    ax2.set_ylabel("有效算力 GOPS@100M (BW=4)")
    ax2.set_title("(b) 面积—性能 Pareto 前沿（气泡大小∝DSP 数）")
    ax2.grid(True)
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("面积效率 (GOPS/kLUT)", fontsize=8.5)

    fig.suptitle("图 4-3  P ∈ {8, 16, 32, 64} Roofline 带宽拐点扫描与统一布局布线 Pareto 评估")
    _add_boundary_note(fig, "数据口径：解析代价模型（16 组 XSim 校核均值误差 0.02%，最大 0.13%）与 Vivado 2025.2 OOC 布局布线（xc7z035fbg676-2, 100 MHz）。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_3_pareto_roofline", formats)


# ---------------------------------------------------------------------------
# Fig 4-4: Prime Token Dimension T ∈ {197, 257, 577} Burst Ablation (Phase B1-B)
# ---------------------------------------------------------------------------
def plot_fig4_4_prime_burst_ablation(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    tokens = ["T = 197\n(DeiT-16)", "T = 257\n(ViT-14)", "T = 577\n(ViT-384)"]
    cyc_single = np.array([267372, 452547, 2134987])
    cyc_pad16 = np.array([103481, 170833, 761333])
    cyc_pad64 = np.array([136549, 212671, 847021])
    cyc_zpad = np.array([102928, 170109, 764939])

    spd_pad16 = cyc_single / cyc_pad16
    spd_pad64 = cyc_single / cyc_pad64
    spd_zpad = cyc_single / cyc_zpad

    # Model prediction errors on the 9 burst cases (%)
    err_labels = ["197\npad16", "197\npad64", "197\nzero", "257\npad16", "257\npad64", "257\nzero", "577\npad16", "577\npad64", "577\nzero"]
    cyc_errs = np.array([1.37, 0.07, 0.97, 1.10, 0.03, 0.56, 0.54, 0.01, 0.10])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Speedup over no_pad_single
    _clean_axes(ax1)
    x = np.arange(len(tokens))
    w = 0.25
    b1 = ax1.bar(x - w, spd_pad64, width=w, color=C_SLATE, label="pad64_burst (补齐 64B)", zorder=3)
    b2 = ax1.bar(x, spd_pad16, width=w, color=C_BLUE, label="pad16_burst (补齐 16B)", zorder=3)
    b3 = ax1.bar(x + w, spd_zpad, width=w, color=C_TEAL, edgecolor="#111111", linewidth=0.6,
                 label="zero_pad_burst (本文零填充突发)", zorder=3)
    ax1.axhline(1.0, color=C_RED, linestyle=":", linewidth=1.1, label="no_pad_single 基线 (1.00×)")
    ax1.set_ylim(0, 3.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tokens)
    ax1.set_ylabel("相对单拍访问 (no_pad_single) 加速比 (×)")
    ax1.set_title("(a) 质数维度四路突发策略加速比")
    ax1.grid(axis="y")
    for bars, col in ((b1, C_SLATE), (b2, C_BLUE), (b3, C_TEAL)):
        for rect in bars:
            v = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.2f}×",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    # Right: Burst cost model relative error across 9 cases
    _clean_axes(ax2)
    ex = np.arange(len(err_labels))
    bars_e = ax2.bar(ex, cyc_errs, width=0.58, color=C_NAVY, zorder=3)
    ax2.axhline(0.53, color=C_ORANGE, linestyle="--", linewidth=1.4, label="9 组均值误差 = 0.53%")
    ax2.set_ylim(0, 1.75)
    ax2.set_xticks(ex)
    ax2.set_xticklabels(err_labels, fontsize=7.3)
    ax2.set_ylabel("总周期预测相对误差 (%)")
    ax2.set_title("(b) 突发感知代价模型周期误差（AR/AW 均为 0.00%）")
    ax2.grid(axis="y")
    for rect, ev in zip(bars_e, cyc_errs):
        ax2.text(rect.get_x() + rect.get_width() / 2, ev + 0.04, f"{ev:.2f}%",
                 ha="center", va="bottom", fontsize=7.2)
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle("图 4-4  质数序列维度 T ∈ {197, 257, 577} 零填充跨 64B 突发消融与代价模型校核")
    _add_boundary_note(fig, "数据口径：Vivado XSim 2025.2 0-LSB 协同仿真（RD_LAT=4, WR_LAT=2, P=64，阶段 B1-B）；zero_pad_burst 较 pad64_burst 提速 1.11×–1.33×。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_4_prime_burst_ablation", formats)


# ---------------------------------------------------------------------------
# Fig 4-5: BRAM36 + Native Single-DSP48E1 Refactoring (Phase B2–B3)
# ---------------------------------------------------------------------------
def plot_fig4_5_bram_dsp_fmax(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    configs = [
        "wide\nP=64",
        "B2 bram\nP=64",
        "B3 单DSP\nP=64",
        "wide\nP=128",
        "B2 bram\nP=128",
        "B3 单DSP\nP=128",
    ]
    luts_k = np.array([15.791, 5.284, 3.628, 21.763, 9.641, 6.318])
    lutmem_k = np.array([9.976, 0.674, 0.072, 10.656, 1.362, 0.072])
    dsps = np.array([66, 130, 66, 130, 258, 130])
    fmax = np.array([102.7, 210.2, 217.7, 103.2, 206.2, 210.8])

    x = np.arange(len(configs))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # Left: LUT & LUTMem collapse
    _clean_axes(ax1)
    w = 0.36
    b1 = ax1.bar(x - w / 2, luts_k, width=w, color=C_NAVY, label="Slice LUTs (k)", zorder=3)
    b2 = ax1.bar(x + w / 2, lutmem_k, width=w, color=C_ORANGE, label="LUTMem (k)", zorder=3)
    ax1.axvline(2.5, color="#AAAAAA", linestyle="--", linewidth=0.9)
    ax1.set_ylim(0, 25.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=8.0)
    ax1.set_ylabel("逻辑资源占用 (kLUT)")
    ax1.set_title("(a) 分 Bank SDP BRAM 带来的 LUT/LUTMem 骤降")
    ax1.grid(axis="y")
    for rect, v in zip(b1, luts_k):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.4, f"{v:.1f}k", ha="center", va="bottom", fontsize=7.5, color=C_NAVY, fontweight="bold")
    for rect, v in zip(b2, lutmem_k):
        lbl = f"{v:.2f}k" if v < 1.0 else f"{v:.1f}k"
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.4, lbl, ha="center", va="bottom", fontsize=7.3, color=C_ORANGE)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Right: DSP count + Fmax dual-axis
    _clean_axes(ax2, keep_right=True)
    bd = ax2.bar(x, dsps, width=0.48, color=C_LIGHT, edgecolor=C_BLUE, linewidth=1.0, label="DSP48E1 数量", zorder=2)
    ax2.axvline(2.5, color="#AAAAAA", linestyle="--", linewidth=0.9)
    ax2.set_ylim(0, 310)
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=8.0)
    ax2.set_ylabel("DSP48E1 数量", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.grid(axis="y")
    for xi, (rect, v) in enumerate(zip(bd, dsps)):
        dy = 14 if xi == 0 else 6
        ax2.text(rect.get_x() + rect.get_width() / 2, v + dy, f"{int(v)}", ha="center", va="bottom", fontsize=8.0, color=C_BLUE, fontweight="bold")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ln = ax2r.plot(x, fmax, marker="o", color=C_RED, linewidth=2.2, markersize=6.5, label="推导 Fmax (MHz)", zorder=4)
    ax2r.set_ylim(60, 255)
    ax2r.set_ylabel("布局布线推导 Fmax (MHz)", color=C_RED)
    ax2r.tick_params(axis="y", labelcolor=C_RED)
    for xi, fm_v in zip(x, fmax):
        if fm_v < 150:
            ax2r.text(xi, fm_v - 9.0, f"{fm_v:.1f}", ha="center", va="top", fontsize=7.8,
                      color=C_RED, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
        else:
            ax2r.text(xi, fm_v + 6.5, f"{fm_v:.1f}", ha="center", va="bottom", fontsize=7.8,
                      color=C_RED, fontweight="bold")
    ax2.set_title("(b) 单 DSP 打包（-49.6% DSP）与主频突破 210 MHz")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", fontsize=8.0)

    fig.suptitle("图 4-5  BRAM36 同步读与原生单 DSP48E1 打包重构的资源与主频对比")
    _add_boundary_note(fig, "数据口径：Vivado 2025.2 OOC 布局布线（xc7z035ffg676-2，阶段 B2–B3，0 违例端点）；B3 P=128 理论峰值达 51.2 GOPS @ 200 MHz。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_5_bram_dsp_fmax", formats)


# ---------------------------------------------------------------------------
# Fig 5-1: AX7Z035B Silicon Evolution (v3->v4->v5) + B7 ARM E2E Breakdown
# ---------------------------------------------------------------------------
def plot_fig5_1_soc_board_evolution(out_dir: Path, formats: Sequence[str]) -> List[Path]:
    b7 = load_b7_mean_breakdown()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.3, 0.95, 1.1]})

    # Panel (a): PL+DDR3 real-board weighted FPS progression
    _clean_axes(ax1)
    stages = ["v3 未融合\n150M P64", "v3 融合\n150M P64", "v4 未融合\n150M P128", "v4 融合\n150M P128", "v5 未融合\n175M 2HP", "v5 融合\n175M 2HP"]
    fps_vals = np.array([1.231, 1.771, 3.159, 3.255, 6.272, 7.363])
    bar_cols = [C_SLATE, C_BLUE, C_SLATE, C_ORANGE, C_BLUE, C_TEAL]
    sx = np.arange(len(stages))
    bars = ax1.bar(sx, fps_vals, width=0.58, color=bar_cols, edgecolor="#222222", linewidth=0.5, zorder=3)
    ax1.set_ylim(0, 8.6)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(stages, fontsize=7.4)
    ax1.set_ylabel("PL+DDR3 算子加权吞吐 (FPS)")
    ax1.set_title("(a) AX7Z035B 三代实板吞吐跃升 (5.98×)")
    ax1.grid(axis="y")
    for rect, v in zip(bars, fps_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.16, f"{v + 1e-9:.2f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel (b): Nonlinear wall collapse (B5 v4 vs B6 v5 wall)
    _clean_axes(ax2)
    cats = ["B5 v4 融合\n(307.2 ms)", "B6 v5 融合\n(135.8 ms)"]
    gemm_other = np.array([43.0, 82.53])
    sm_ln = np.array([57.0, 17.47])
    cx = np.arange(2)
    ax2.bar(cx, gemm_other, width=0.52, color=C_NAVY, label="其余 GEMM + FC1→GELU", zorder=3)
    ax2.bar(cx, sm_ln, width=0.52, bottom=gemm_other, color=C_RED, alpha=0.86, label=r"$QK^T$→SM + LayerNorm", zorder=3)
    ax2.set_ylim(0, 118)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylabel("12 层周期占比 (%)")
    ax2.set_title("(b) 非线性墙压缩 (57.0%→17.5%)")
    ax2.grid(axis="y")
    for i in range(2):
        ax2.text(i, gemm_other[i] / 2, f"{gemm_other[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax2.text(i, gemm_other[i] + sm_ln[i] / 2, f"{sm_ln[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.legend(loc="upper center", frameon=True, facecolor="white", fontsize=7.4)

    # Panel (c): B7 ARM Cortex-A9 12-layer E2E stacked latency breakdown
    _clean_axes(ax3)
    modes = ["未融合\n(0.583 FPS)", "融合\n(0.768 FPS)"]
    pl_gemm = np.array([b7["unfused"]["t_pl_gemm"], b7["fused"]["t_pl_gemm"]])
    pl_sfu = np.array([b7["unfused"]["t_pl_sfu"], b7["fused"]["t_pl_sfu"]])
    cache_m = np.array([b7["unfused"]["t_cache_maint"], b7["fused"]["t_cache_maint"]])
    arm_sw = np.array([b7["unfused"]["t_arm_post_quant"], b7["fused"]["t_arm_post_quant"]])
    totals = np.array([b7["unfused"]["t_e2e"], b7["fused"]["t_e2e"]])

    mx = np.arange(2)
    ax3.bar(mx, pl_gemm, width=0.50, color=C_NAVY, label="PL GEMM", zorder=3)
    ax3.bar(mx, pl_sfu, width=0.50, bottom=pl_gemm, color=C_TEAL, label="PL 独立 SFU", zorder=3)
    ax3.bar(mx, cache_m, width=0.50, bottom=pl_gemm + pl_sfu, color=C_GOLD, label="L1 Cache 维护", zorder=3)
    ax3.bar(mx, arm_sw, width=0.50, bottom=pl_gemm + pl_sfu + cache_m, color=C_ORANGE, alpha=0.88, label="ARM 后处理/量化", zorder=3)
    ax3.set_ylim(0, 2080)
    ax3.set_xticks(mx)
    ax3.set_xticklabels(modes, fontsize=8.3)
    ax3.set_ylabel("端到端实板延迟 (ms)")
    ax3.set_title("(c) B7 ARM 12 层端到端分项耗时")
    ax3.grid(axis="y")
    for i, tot in enumerate(totals):
        arm_pct = arm_sw[i] / tot * 100.0
        ax3.text(i, tot + 35, f"{tot:.1f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax3.text(i, pl_gemm[i] + pl_sfu[i] + cache_m[i] + arm_sw[i] / 2,
                 f"ARM\n{arm_pct:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.2)

    fig.suptitle("图 5-1  ALINX AX7Z035B V2.0 实物硅片多代演进与 ARM Cortex-A9 端到端瓶颈剖析")
    _add_boundary_note(fig, "数据口径：全部为 AX7Z035B 实物硅片实测；(a)(b) 为纯 PL+DDR3 算子加权（v5 含写回尾），(c) 为 B7 完整 ARM+PL 端到端 6 帧均值（12,000 logits 逐项相等）。")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_1_soc_board_evolution", formats)


ALL_GENERATORS = [
    ("fig3_1_deit_workload", plot_fig3_1_deit_workload),
    ("fig3_2_p2_calib_mse", plot_fig3_2_p2_calib_mse),
    ("fig3_3_imagenet_50k_ablation", plot_fig3_3_imagenet_50k_ablation),
    ("fig4_1_memory_ablation", plot_fig4_1_memory_ablation),
    ("fig4_2_hls_vs_vivado_ooc", plot_fig4_2_hls_vs_vivado_ooc),
    ("fig4_3_pareto_roofline", plot_fig4_3_pareto_roofline),
    ("fig4_4_prime_burst_ablation", plot_fig4_4_prime_burst_ablation),
    ("fig4_5_bram_dsp_fmax", plot_fig4_5_bram_dsp_fmax),
    ("fig5_1_soc_board_evolution", plot_fig5_1_soc_board_evolution),
]


def generate_all_figures(out_dir: Path = DEFAULT_OUT_DIR, formats: Sequence[str] = ("pdf", "png")) -> Dict[str, List[Path]]:
    font_used = configure_matplotlib_style()
    results: Dict[str, List[Path]] = {}
    for stem, fn in ALL_GENERATORS:
        results[stem] = fn(out_dir, formats)
    print(f"[plot_thesis_figures] Generated {len(results)} figures ({', '.join(formats)}) in {out_dir} using font '{font_used}'.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 9 Master's thesis vector figures (Appendix A).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory (default: mypaper/build/thesis_figures)")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"], help="Output formats")
    args = parser.parse_args()
    generate_all_figures(args.out_dir, args.formats)


if __name__ == "__main__":
    main()
