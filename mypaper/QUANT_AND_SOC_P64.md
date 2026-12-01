# 方向 B 与 `P=64` 全系统升级：DeiT-Tiny 完整 PTQ 参考、软硬件 0-LSB 闭环与 `gemm_soc_p64` 布局布线

2026-12-01，Vivado/XSim 2025.2（`xc7z035fbg676-2`）+ Python 3.13 / NumPy 2.3.5。严格区分：软件量化误差对比（确定性结构基准）、Python→RTL XSim 协同仿真、Vivado 全系统布局布线结果与无向量功耗估计；均非实物板测数据或 ImageNet-1k 实测 Top-1 准确率。

---

## 一、DeiT-Tiny 完整 12 层 PTQ 软件参考（方向 B）

在 `big/project/vit_z7035/deit_tiny_quant.py` 中实现完整 12 层 DeiT-Tiny（`224×224, patch=16 -> 197 tokens, embed_dim=192, depth=12, heads=3, head_dim=64, mlp_ratio=4, num_classes=1000`）全部 110 次 GEMM 与非线性算子（LayerNorm / Softmax / GELU），并对全部 INT8 线性/注意力乘法使用精确 `INT8×INT8→INT32` 累加（抽样与 `baseline.tiled_matmul` 逐元素比对一致）：

| 量化方案 | Logits SQNR (dB) | Logits 余弦相似度 | Logits 最大绝对误差 | Post-Softmax 均值 SQNR | Post-GELU 均值 SQNR |
|---|---:|---:|---:|---:|---:|
| `Uniform INT8`（每通道权重 + 每张量激活） | 24.12 | 0.998065 | 0.21525 | 29.45 dB | 36.47 dB |
| **`Twin-Uniform INT8`**（双区间激活缩放） | **24.79** | **0.998338** | **0.20157** | **40.62 dB (+11.17 dB)** | **39.60 dB (+3.13 dB)** |

- **单元测试**：`python -m unittest discover -s tests -v`（覆盖 `test_integer.py` 与 `test_quant.py`）**5/5 全部通过（2.348 s）**。
- **诚实边界声明**：因本地缺少 ImageNet-1k 验证集与官方预训练 `.npz` 权重，本表验证的是完整 12 层结构、确定性 Xavier 权重下的量化保真度及无溢出整数计算链路；`deit_tiny_quant.py` 已预留 `--weights <model.npz>` 接口，待接入真实权重与验证集后即可直接测得真实 Top-1 准确率。

---

## 二、Python 量化向量 → `P=64` AXI4 硬件 0-LSB 逐元素闭环

由 `deit_tiny_quant.py --export-hex` 导出 Twin-Uniform INT8 路径下 Block-0 Head-0 `attn_qk (197×64×197)` 的真实量化输入 `A`（12,608 B）、`B`（12,608 B）及 `INT32` 参考输出 `C`（38,809 元素），经 `sim/tb_gemm_axi_p64.sv`（脚本 `test_gemm_axi_p64.tcl`，日志 `gemm_axi_p64_test.log`）在 `gemm_axi_wrapper (MAX_TM=32, MAX_TK=32, MAX_TN=64, P=64, BEAT_BYTES=8)` 上完成 AXI4-Lite 控制 + 64-bit AXI4-Full DDR 回读逐元素比对：

- **验证结果**：`AXI_P64_DEIT_PASS`（退出码 0），**全部 38,809 个 INT32 输出与 Python 参考 0-LSB 完全一致**；
- **硬件计数器实测**：总周期 `174,236`，`load = 62,256`，`comp = 53,584`，双缓冲隐藏访存 **`overlap = 58,052`（93.2% 装填周期被重叠隐藏）**，实读 `bytesA = 50,432`、`bytesB = 88,256`。

---

## 三、`gemm_soc_p64` 全系统布局布线与 M4 (`P=16`) 对比

通过 `build_gemm_soc_p64.tcl`（日志 `gemm_soc_p64_build.log`）独立构建 PS7 + AXI Interconnect + `gemm_axi_wrapper (P=64, 32×32×64)` 并完成综合、布局布线与硬件平台导出（`build/gemm_soc_p64/gemm_soc_p64.xsa`）：

| 全系统配置 (`xc7z035fbg676-2`, 100 MHz) | Slice LUTs (占比) | LUTRAM | Slice FF (占比) | BRAM36 | DSP48E1 (占比) | Setup WNS | Hold WHS | 估算总功耗* | PL 动态功耗* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 `gemm_soc` (`P=16, 32×32×32`) | 6,092 (3.54%) | 3,046 | 2,498 (0.73%) | 0 | 19 (2.11%) | +0.758 ns | +0.054 ns | 1.793 W | ~0.047 W |
| **本次 `gemm_soc_p64` (`P=64, 32×32×64`)** | **12,276 (7.14%)** | **5,606** | **4,032 (1.17%)** | **0** | **67 (7.44%)** | **+0.370 ns** | **+0.042 ns** | **1.884 W** | **~0.137 W** |

\*注：`估算功耗` 为 Vivado `report_power` 无向量静态估算（PS7 均为 `1.533 W`，静态 `0.213–0.214 W`），不可替代真实板测功耗。

- **结论**：将计算阵列从 `P=16` 扩大 4 倍至 `P=64` 并扩展片上输出瓦片宽度至 `TN=64` 后，**全系统仍保持 100 MHz 布局布线时序全收敛（0 Failing Endpoints）**，仅占用 XC7Z035 **7.14% LUT** 与 **7.44% DSP**；配套 Vitis 裸机测试程序 `sw/gemm_soc_test.c` 已同步更新为 `1×32×64` / `32×32×64` 分块配置。
