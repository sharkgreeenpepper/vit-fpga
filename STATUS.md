# 项目变更与实验状态流水（STATUS.md）

本文件按时间顺序记录每次实质性工程改动、验证命令与结果边界，便于追踪进度与核对实验证据。

---

## [2026-12-12] 确认目标器件封装为 `xc7z035ffg676-2` 并完成脚本统一与 `gemm_soc_p64` 重建复核
- **器件封装核实**：
  - 实物确认目标开发板为 **ALINX AX7Z035B V2.0**（保留原装散热风扇未拆），依据官方手册第 6 页定为 `XC7Z035-2FFG676I`，经本机 Vivado 2025.2 `get_parts` / `report_property` 核验对应标准 1.0V `-2` 速度等级器件 **`xc7z035ffg676-2`**（与 `xc7z035fbg676-2` 拥有相同芯片内核资源与 `-2` 速度等级，差异在于封装引脚定义及封装延迟）。
- **变更内容**：
  - 将 `mypaper/` 及 `mypaper/hls/` 下全部 20 个构建/仿真/综合/HLS Tcl 脚本默认器件切换为 `xc7z035ffg676-2`（`build_gemm_soc_p64.tcl` 与 `build_gemm_soc.tcl` 保留 `-tclargs <part>` 覆盖能力），同步更新 `mypaper/sw/gemm_soc_test.c` 头部注释。
  - 更新活文档：[README.md](README.md)、[TODO.md](TODO.md)、[STATUS.md](STATUS.md) 及 [mypaper/QUANT_AND_SOC_P64.md](mypaper/QUANT_AND_SOC_P64.md)（追加复核章节，完整保留历史 `fbg676` 数据记录）。
  - 早期 GUI 归档工程（`mypaper.xpr`、`dma_system_export.tcl`、`dma_system` BD/XCI）与历史 M1–M4 / 方向 A 阶段报告保持 `xc7z035fbg676-2` 归档状态不变，严守实验证据边界。
- **验证命令与实测结果**：
  - `python -m unittest discover -s tests -v`（`vit_z7035/`）：**5/5 全部通过**（`2.294 s`）；`python deit_tiny_quant.py --export-hex ..\mypaper\sim` 正常导出 3 个 `.hex` 向量。
  - `vivado -mode batch -nolog -nojournal -source test_gemm_axi_p64.tcl`（`xc7z035ffg676-2`）：`AXI_P64_DEIT_PASS`，38,809 个 INT32 输出 0-LSB 完全一致（`cycles=174236, load=62256, comp=53584, overlap=58052, bytesA=50432, bytesB=88256`）。
  - `vivado -mode batch -nolog -nojournal -source build_gemm_soc_p64.tcl`（`xc7z035ffg676-2`）：`GEMM_SOC_P64_IMPL_DONE`，已生成 `build/gemm_soc_p64/gemm_soc_p64.xsa` 且 PS7 `PCW_PACKAGE_NAME=ffg676`；100 MHz 时序全收敛（LUT `12,276 (7.14%)`、LUTRAM `5,606`、FF `4,032 (1.17%)`、BRAM36 `0`、DSP `67 (7.44%)`、`WNS=+0.370 ns`、`WHS=+0.042 ns`、`WPWS=+4.232 ns`，0 Failing Endpoints，无向量估算总功耗 `1.884 W`，其中 PS7 `1.533 W`、PL 动态 `0.137 W`、Device Static `0.214 W`）。
- **证据边界**：仍为仿真与 Vivado 综合/布局布线及无向量功耗估算结果，尚未生成最终上板 `.bit` 或完成实物板测。

---

## [2026-12-02] 中文项目文档体系与 PR 协作规范建立（分支 `feat/quant-and-soc-p64`）
- **变更内容**：
  - 将 [AGENTS.md](AGENTS.md) 更新为全中文规范，明确禁止直接向 `main` 推送、要求全部文档与 PR 简介以中文为主。
  - 新增根目录全中文文档：[README.md](README.md)、[STATUS.md](STATUS.md)、[TODO.md](TODO.md)。
- **目标**：统一仓库入口、改动记录与下一步任务追踪，并发起本阶段 PR 合并。

---

## [2026-12-01] 方向 B 量化闭环、`P=64` 全系统 SoC 实现与 Git 仓库建立
- **Commit `2261e48`（`feat/quant-and-soc-p64`）— 方向 B 与 `gemm_soc_p64` 升级**：
  - 新增 `vit_z7035/deit_tiny_quant.py` 与 `vit_z7035/tests/test_quant.py`：实现完整 12 层 DeiT-Tiny FP32 / Uniform INT8 / Twin-Uniform INT8 PTQ 参考；`unittest` **5/5 通过**；Twin-Uniform 相比 Uniform 将 Post-Softmax 均值 SQNR 从 `29.45 dB` 提至 `40.62 dB`，Post-GELU 均值 SQNR 从 `36.47 dB` 提至 `39.60 dB`。
  - 新增 `mypaper/sim/tb_gemm_axi_p64.sv` 与 `mypaper/test_gemm_axi_p64.tcl`：使用 Python 导出的 Block-0 `attn_qk (197×64×197)` 真实量化向量进行 AXI4 仿真，全部 **38,809 个 INT32 输出 0-LSB 完全一致**（`AXI_P64_DEIT_PASS`，`174,236` 周期，双缓冲重叠率 `93.2%`）。
  - 新增 `mypaper/build_gemm_soc_p64.tcl` 并更新 `mypaper/sw/gemm_soc_test.c`：完成 `P=64, 32×32×64` 全系统 PS7+GEMM 综合、布局布线与 `.xsa` 导出，100 MHz 时序收敛（LUT `12,276 (7.14%)`、FF `4,032 (1.17%)`、DSP `67 (7.44%)`、`WNS=+0.370 ns`、`WHS=+0.042 ns`、无向量估算总功耗 `1.884 W`）。
  - 归档报告：`mypaper/QUANT_AND_SOC_P64.md`。
- **Commit `876da57`（`main`）— 方向 A Roofline/Pareto 消融与 Git 仓库初始化**：
  - 初始化本地仓库并推送至 `sharkgreeenpepper/vit-fpga`（90 个自研文件、15,829 行），`.gitignore` 隔离第三方代码与 Vivado 临时产物。
  - 新增 `vit_z7035/pareto_roofline.py`、`mypaper/sim/tb_p_sweep.sv`、`mypaper/test_p_sweep.tcl`、`mypaper/impl_p_sweep.tcl`：完成 `P ∈ {8, 16, 32, 64}` 16 组 XSim 仿真（模型平均误差 `0.02%`，最大 `0.13%`）及 4 组统一布局布线（全部 100 MHz 收敛，`P=64` 为当前 Pareto 最优拐点）。
  - 归档报告：`mypaper/PARETO_SCALING_A.md`。

---

## [2026-11-30] M2 / M3 / M4 连续推进：可分块核、宽总线双缓冲、代价模型与 `gemm_soc`
- **M4 系统集成**：新增 `mypaper/rtl/gemm_axi_wrapper.v`、`mypaper/sim/tb_gemm_axi.sv`、`mypaper/test_gemm_axi.tcl`、`mypaper/build_gemm_soc.tcl` 与 `mypaper/sw/gemm_soc_test.c`。AXI 仿真 3/3 通过（含非对齐 DDR 基址）；`gemm_soc (P=16)` 布局布线 100 MHz 收敛（LUT `6,092 (3.54%)`、DSP `19 (2.11%)`、`WNS=+0.758 ns`）。归档 `mypaper/SOC_INTEGRATION_M4.md`。
- **M3 宽总线双缓冲与解析代价模型**：新增 `mypaper/rtl/gemm_tiled_wide.v`、`mypaper/sim/tb_gemm_tiled_wide.sv`、`vit_z7035/cost_model.py`。XSim 11/11 通过；M2 模型误差 `0.00%`，M3 模型平均误差 `0.21%`（最大 `1.29%`）。归档 `mypaper/COST_MODEL_M3.md`。
- **M2 统一综合与任意维分块核心**：新增 `mypaper/synth_ablation_baselines.tcl`、`vit_z7035/deit_tiny_spec.py`、`mypaper/rtl/gemm_tiled_core.v` 与 `mypaper/sim/tb_gemm_tiled.sv`。验证 HLS LUT 估计比 Vivado 综合高出 2.6×–2.8×；`gemm_tiled_core` 通过 8/8 仿真（含 `197×64×197`）。归档 `mypaper/GEMM_TILED_M2.md`。

---

## [2026-11-26] 项目全面审计与 M1 三路存储约束消融
- 交叉审计开题报告 `v4.0`、开题评审表、中期答辩 PPT、10 月月报及 AX7Z035B 手册，识别出“器件封装待核实（`ffg676` vs `fbg676`）”、“原有对照混淆复用与并行度”等关键缺口。
- 新增 `mypaper/rtl/matmul_serial_cached.v`、`mypaper/sim/tb_ablation_memory.sv`、`mypaper/test_ablation.tcl` 完成三路消融（5/5 `ABLATION_PASS`），分离缓存+打包收益（4.85×–7.27×）与 4-MAC 并行度增量（1.28×–2.31×）。归档 `mypaper/ABLATION_MEMORY.md`。

---

## [2026-11-04] 初始基线建立（原始项目基础）
- 建立串行 INT8 矩阵乘 RTL 基线（`matmul_serial.v` / `matmul_serial_wait.v`）、接入 HG-PIPE 小矩阵模板（`hls/hg_matmul.cpp`）、完成行为级带宽模型（`operand_memory_model.sv`）、AXIS 回环 OOC 布线与 PS/DMA 回环系统综合（`dma_system`），以及 `vit_z7035/baseline.py` 整数参考。
