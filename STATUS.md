# 项目变更与实验状态流水（STATUS.md）

本文件按时间顺序记录每次实质性工程改动、验证命令与结果边界，便于追踪进度与核对实验证据。

---

## [2027-01-02] P2 硕士学位论文全稿初稿与 9 组高清矢量图表脚本（分支 `docs/p2-thesis-core-draft`）

- 新增完整 Markdown 版硕士学位论文初稿 [THESIS_CORE_DRAFT.md](mypaper/THESIS_CORE_DRAFT.md)（v1.1），包含中英文摘要、全书第一至六章正文（整合 M1–M4、方向 A/B 及 B1–B7 全部自研实测与仿真/综合证据）、18 条 GB/T 7714 参考文献初稿与附录 A/B；严格区分软件评测、XSim 仿真、Vivado 综合/布线、无向量功耗估算与 AX7Z035B 实物板测五类口径，未用估算功耗折算实板 GOPS/W，外接 DC 12V 功率计实测与文献横评表留显式待补标注。
- 新增自动化矢量出图脚本 `vit_z7035/plot_thesis_figures.py` 与单测 `vit_z7035/tests/test_plot_thesis_figures.py`：直接绑定 `imagenet_eval_50k.json` 与 `b7_00000293.json`/`b7_00002138.json` 等仓库原始数据，一键生成附录 A 全部 9 组高清 PDF + 300 DPI PNG 图表至 `mypaper/build/thesis_figures/`（受 `.gitignore` 隔离，零字体告警）。
- 更新 `TODO.md` P2 进度；在 `vit_z7035` 下通过 `python -m unittest discover -s tests -v` 全套回归测试。未改 RTL/SoC，未重新运行 XSim、Vivado 综合布线或实物板测。

---

## [2026-12-30] 阶段 B7  ARM 裸机整网实测与独立校准

- Windows 安装 Arm GNU 12.2.1，生成 Cortex-A9 hard-float ELF。复用 B6 的 175 MHz 比特流和隔离复位流程，HP0/1/2 的 AFI 读队列均为零。
- 两张 ImageNet val 图分别烧录，每张两种模式交替各 3 轮。未融合 1715.33 ms，融合 1302.30 ms，按 DDR patch 至 Top-1 计时。共 12,000 个 logits 与各自的量化参考数值相等。图 293 未融合预测 0，FP32 预测 391。详见 [B7 报告](mypaper/PHASE_B7_ARM_E2E_AND_CALIB.md)。
- 从 Imagenette 原尺寸训练图中筛选 128 张，与 50,000 张 val 的文件及解码像素哈希交集均为零。[12 层移位](vit_z7035/p2_calib_train128_manifest.json)仍为 `4,4,3,3,3,4,4,4,4,4,4,4`，未重跑 50k。校准与 ARM 对称量化是两个独立实验。
- 在 `vit_z7035` 下运行 `python -m unittest discover -s tests -v`，36 项通过。未改 RTL 或 SoC，未新增 XSim、综合、布线及整板功耗结果。

## [2026-12-29] 阶段 B6 并行 SFU 与双 HP 读通路

[阶段 B6 实验报告](mypaper/PHASE_B6_PARALLEL_SFU_SOC_V5.md)记录了 `vit_soc_v5` 的双 HP 读通路、8 路 Softmax 和 4 路 LayerNorm。175 MHz 全系统布线后时序违例端点为 0，AX7Z035B 两次独立烧录均通过 15 项算子 0-LSB 回归。计入写回尾部后，实板算子周期加权估计为 **7.36 FPS**，未测端到端分类帧率。

Python 29 项单测与 3 组 XSim 回归通过。B5 同口径的融合 QKᵀ → Softmax 与 LayerNorm 周期占比从 57.0% 降至 16.71%，B6 计入写回尾部后为 17.47%。

---

## [2026-12-29] 阶段 B5（任务 A）：多在途读突发、64B 写突发、`sfu_0` 全突发、`P=128` 融合 SoC 与 AX7Z035B 实板闭环（`vit_soc_v4 @ 150 MHz`，分支 `feat/b5-burst-write-sfu-and-p128-soc`）
- **独立 SFU 64B 全突发封装（`mypaper/rtl/sfu_axi_burst_wrapper.v`）**：寄存器完全兼容 `0x43C10000`，读侧实现 2 槽 64B `ARLEN=7` 乒乓缓存 + 严格有界下一行预取，写侧实现解耦 Staging+TX 64B `AWLEN=0..7` 写突发合并 + 16 笔在途 `BRESP`。在真实 DDR3 延迟模型（`RD_LAT=26, WR_LAT=12`，非 64B 对齐 `0x...0006` 基址 + 金丝雀守卫）下运行 `test_sfu_axi_burst.tcl` 输出 **`SFU_BURST_ALL_PASS`**（全部 227,929 个真实 Block-0 元素 0-LSB 一致）。
- **GEMM+SFU 多在途读突发 + 64B 写突发封装（`mypaper/rtl/gemm_sfu_burst_wrapper.v`）**：寄存器完全兼容 `0x43C00000` (`0x00..0x4C`)，读侧升级为流水化多在途 64B `ARLEN=7` 读缓存（最多 `MAX_OUTST_RD=8` 笔在途、零推测读），写侧升级为解耦 64B `AWLEN=0..7` 写突发 + 16 笔在途 `BRESP`，默认扩展至 **`64×32×128, P=128`**（`38.4 GOPS @ 150 MHz`）。运行 `test_gemm_sfu_burst.tcl`（`RD_LAT=26, WR_LAT=12`，非 64B 对齐 `C_BASE=0x60004` + 金丝雀守卫）全部 8/8 用例输出 **`B5_FUSED_ALL_PASS`**（0-LSB 一致，`AW` 事务数降 `84.5%–87.5%`，`m2_sm` 100.00% 满载 64B 写突发打包）。
- **全系统 `vit_soc_v4`（`P=128, 64×32×128 @ 150 MHz`）综合、布局布线与比特流生成（`mypaper/build_vit_soc_v4.tcl`）**：导出 `vit_soc_v4.bit`（`4,572,896 B`, `0` Errors / `0` Warnings）、`vit_soc_v4.xsa`（`1,128,938 B`，含 `.bit`）与 `ps7_init.tcl`。实测资源与时序：**`16,344 (9.51%)` Slice LUTs**、`644 (0.91%)` LUTMem、`13,984 (4.07%)` FF、`89 (17.80%)` BRAM Tile、`144 (16.00%)` DSP48E1、**`WNS=+0.131 ns`、`WHS=+0.053 ns`、`WPWS=+2.565 ns`（`0` Failing Endpoints / `67,849`）**，无向量估算总功耗 `2.441 W`（PS7 `1.543 W` + PL 动态 `0.673 W` + Static `0.225 W`）。
- **ALINX AX7Z035B V2.0 实物硅片上板实测（`mypaper/board_bench_vit_soc_v4.py`，Digilent JTAG-HS1 `210512180081`）**：
  - 定位并修复 Zynq-7000 `150 MHz` 下 `ps7_post_config` 电平转换使能与 PL 复位时序问题（`tcl_boot_header_v4` 在 `ps7_init` 前拉低 `LVL_SHFTR_EN` 并保持 `FPGA_RST_CTRL=0xF`，`ps7_post_config` 后显式脉冲 `FPGA_RST_CTRL=0xF→0x0`，冷启动烧录 `--smoke-only` 与全量 `--all` 均 100% 稳定通过）；
  - 全部 **15 项算子最终输出**（含 3 地址 DDR3、非法参数 `STATUS=0x6`、全部 8 类 GEMM、Mode 1/2 融合与 227,929 真实 Block-0 SFU 元素；冒烟 1 次，其余 14 项各 3 次共 43 条记录，逐轮检查状态与元素计数并在重复循环结束后统一回读一次 DDR 输出校验）在真实 `150.000 MHz` 硅片与 1 GB `MT41J256M16` DDR3 上 **0-LSB 100% 一致**；
  - 实板单算子性能跃升：8 类 GEMM 较 B4 提速 **`1.96×–3.52×`**（`load_cyc` 降 **`2.99×–4.88×`**，有效 DDR3 带宽达 **`322–461 MB/s`**，`mlp_fc2` / `patch_embed` 达 **`19.74 / 19.67 GOPS`**）；独立 `sfu_0` `LayerNorm / Softmax / GELU` 实板分别提速 **`1.90× / 2.39× / 7.49×`**（与 XSim 模型偏差仅 `-0.05% ~ +0.06%`）；
  - 12 层 DeiT-Tiny 纯 PL+DDR3 实板汇总：未融合 `812.52 → 316.58 ms`（`1.231 → 3.159 FPS`, `7.920 GOPS`, **`2.57×`**）；融合 `564.51 → 307.20 ms`（`1.771 → 3.255 FPS`, `8.162 GOPS`, **`1.84×`**；含 `m2_sm` 尾部估算 `309.38 ms / 3.232 FPS`, `1.83×`）；其余 74 次独立 GEMM + 12 次融合 `FC1→GELU` 占 `131.98 ms (43.0%)`，36 次融合 `QK^T→Requant→Softmax` 完整调用（含 `QK^T` 矩阵乘/访存/反压与 Softmax）占 `100.71 ms (32.8%)`，25 次独立 `LayerNorm` 占 `74.51 ms (24.3%)`，后两者合计占寄存器加权周期的 **`57.0%`（`175.22 ms`）**；
  - PS-XADC 实板遥测：`idle 31.25 °C / load 31.38 °C`，`VCCINT=0.9990 V`、`VCCBRAM=0.9990 V`、`VCCDDR=1.4890 V`。
- 新增 `board_bench_vit_soc_v4.py` 离线单测覆盖（`vit_z7035/tests/test_board_bench_validation.py`），全套 `unittest` 回归通过；归档中文报告：`mypaper/PHASE_B5_BURST_P128_SOC.md`。
- **PR #10 Review 修复（未重跑布局布线与实板烧录，§3/§4 正常路径沿用 `e0e086d`）**：① `sfu_axi_burst_wrapper.v` 新增 `M_ABORT` 与 `core_soft_rst`，遇 `RRESP[1]`/`BRESP[1]` 错误后立即停止发新 `AR`、排空已接受读写传输、同步清核与未提交 staging/TX 状态并返回 `STATUS=0x6`；`tb_sfu_axi_burst.sv` 补齐持续 `DECERR`、GELU/Softmax 预取 `DECERR` 与无全局复位合法运行 0-LSB 恢复用例并重跑 XSim；② `board_bench_vit_soc_v3.py` 增加 `include_v3_cost_model` 开关，`board_bench_vit_soc_v4.py` 禁用不适用的 `v3 (P=64, 8B-write)` 预测字段，并将 `--replay-log` 输出默认另存至 `*_replay.json`（支持 `--out-json` 覆盖），避免覆盖原始实板 JSON；③ 修正 `PHASE_B5_BURST_P128_SOC.md`、`STATUS.md` 与 `TODO.md` 中“15 项 × 3 次回读”与“`57.0%` 归因”两处表述口径；④ `test_board_bench_validation.py` 新增 `v4` 模型字段与回放路径回归单测。

---

## [2026-12-29] 阶段 B4：ALINX AX7Z035B 实物上板验证与实测分析（`vit_soc_v3 @ 150 MHz`，分支 `feat/b4-board-bringup-vit-soc-v3`）
- **板级约束与比特流生成**：核对 ALINX 官方 `12_ddr3_pl_test/ddr3_test.xdc` 与用户手册，新增 `mypaper/constraints/ax7z035b_vit_soc_v3.xdc`（压缩比特流、`CFGBVS VCCO`、`CONFIG_VOLTAGE 3.3`、`fan_pwm_n` = `Y15` 恒低风扇常开）；更新 `mypaper/build_vit_soc_v3.tcl` 补齐 `UART1 (MIO 14..15)`、`fan_pwm_n` 与 `write_bitstream`（`launch_runs impl_1 -to_step write_bitstream` + `-include_bit`）。实测生成 `vit_soc_v3.bit`（`2,823,924 B`, `0` Errors / `0` Warnings），`PS7_ACT_FCLK0_MHZ = 150.000000`，`10,433 (6.07%)` LUT、`636` LUTMem、`8,237` FF、`49` BRAM、`80` DSP、**`WNS=+0.178 ns`、`WHS=+0.045 ns`（0 Failing Endpoints / `40,446`）**。
- **实物硅片上板实测（`mypaper/board_bench_vit_soc_v3.py`，Digilent JTAG-HS1 `210512180081`）**：
  - DDR3 三地址（`0x02000000/0x04000000/0x10000000`）读写通过；PR #8 非法参数拦截实板返回 `STATUS=0x6`；
  - 全部 **15/15 项算子**（`smoke_17x33x65` + 全部 8 类 DeiT-Tiny GEMM × 3 次重复 + `Mode 1` `QK^T/FC1→GELU` + `Mode 2` `QK^T→Softmax` + 独立 `sfu_0` 227,929 真实 Block-0 元素）在真实 `150.000 MHz` 硅片与 1 GB `MT41J256M16` DDR3 上 **0-LSB 100% 一致**；
  - 融合加速实板突破：真实 DDR3 单拍写瓶颈下 **`FC1→GELU`（`1,063,355` cyc）比单独 `FC1`（`1,285,556` cyc）快 `1.21×`、比未融合 `FC1+sfu_0` 快 `2.51×`**；**`QK^T→Softmax`（`474,857` cyc）比未融合快 `2.05×`**；`sfu_b0_ge` 在 `HP1` 单拍下慢 `9.14×`（`1,382,160` vs `151,300` cyc）；
  - 12 层 DeiT-Tiny 纯 PL+DDR3 汇总：未融合 **`812.52 ms`（`1.231 FPS`, `3.086 GOPS`）** → 融合 **`564.51 ms`（`1.771 FPS`, `4.442 GOPS`, `1.439×`；含 `m2_sm` 尾部估算 `566.68 ms / 1.765 FPS`）**；
  - 代价模型实板校核：读通道标定 `rd_lat = 26` cycles 后跨 8 类算子 `load_cycles` 平均误差 **`1.06%`**（最大 `4.05%`）；
  - PS-XADC 实测：`TEMP=32.48 °C`, `VCCINT=0.9990 V`, `VCCAUX=1.7966 V`, `VCCBRAM=0.9990 V`, `VCCPINT=0.9961 V`, `VCCPAUX=1.7966 V`, `VCCDDR=1.4890 V`。
- 归档中文报告：`mypaper/PHASE_B4_BOARD_MEASUREMENT.md`。
- **PR #9 Review 修复（纯离线加固，未重新烧录或上板）**：① `board_bench_vit_soc_v3.py` 的 Tcl `run_gemm`/`run_sfu` 与 Python 校验函数新增逐次 `rep` 状态 `(st & 0x7)==0x2`、超时 `polls < 20000`、`rep` 完整无重复及元素计数（`els == num_rows×vec_len`、`fe == M×N`）强校验，JSON 保留 `raw_res_rows` 并新增 `--replay-log` 离线审计；② `build_vit_soc_v3.tcl` 显式导出 `ps7_init.tcl` 至 `build/vit_soc_v3/`，`board_bench_vit_soc_v3.py` 在烧录前自动校验 `.bit`、从 `.xsa`/`.gen` 提取或解析 `ps7_init.tcl` 并预检 `--all` 所需的 8 个 SFU `.hex`；③ `PHASE_B4_BOARD_MEASUREMENT.md` §4.2 与 `README.md` 明确 `QK^T→Softmax` `2.05×` 为 `0x24` 核心周期寄存器读数并列示尾部估算 `483,905` cyc / `2.01×`，§2 说明输出缓冲于 `repeats` 结束后统一回读校验 0-LSB；④ 新增离线故障注入回归单测 `vit_z7035/tests/test_board_bench_validation.py`（全套 `unittest` 20/20 通过）。

---

## [2026-12-22] 阶段 B3：单 `DSP48E1` 打包、资源共享统一 SFU 与 `150 MHz` 片上融合 `vit_soc_v3`（分支 `feat/b3-unified-sfu-and-vit-soc-v3`）
- **支柱 B3-1（单 `DSP48E1` `MREG+PREG` 原生打包）**：
  - `mypaper/rtl/gemm_tiled_bram.v` 在 `gen_c_lane` 内直接例化原语 `DSP48E1`（`MREG=1, PREG=1, CREG=0`）；修复 `tb_gemm_tiled_bram.sv` 等待 `glbl.GSR`（100 ns）后释放 `rstn`，8/8 用例 `BRAM_GEMM_ALL_PASS`（与基线周期数 100% 一致）。
  - `impl_bram_fmax.tcl` OOC 实测（`xc7z035ffg676-2`）：`P=64` DSP `130→66 (-49.2%)`、LUT `5,284→3,628 (-31.3%)`、LUTMem `674→72 (-89.3%)`、`200 MHz` **`WNS=+0.406 ns`（`Fmax≈217.7 MHz`）**、`0.646 W (-19.7%)`；`P=128` DSP `258→130 (-49.6%)`、LUT `9,641→6,318 (-34.5%)`、LUTMem `1,362→72 (-94.7%)`、`200 MHz` **`WNS=+0.256 ns`（`Fmax≈210.8 MHz`）**、`1.013 W (-33.8%)`。
- **支柱 B3-2（资源共享统一 0-LSB SFU）**：
  - 新增 `mypaper/rtl/sfu_unified.v`（1 组共享行缓冲 `x_buf/aux_buf`、1 个 48-bit 恢复除法器、1 个 2 级流水化 `25×25` DSP 乘法器、分布式 ROM `EXP2_NEG_LUT` 与复用 `sfu_gelu`）及 `mypaper/rtl/sfu_axi_unified_wrapper.v`。
  - XSim `test_sfu_unified.tcl` 校验 227,929 个真实 DeiT-Tiny Block-0 元素输出 **`SFU_UNIFIED_ALL_PASS`**（0-LSB）。
  - OOC 实测（`synth_sfu_unified_ooc.tcl`）：`100 MHz` `1,653` LUT、`0` BRAM（`-100%`）、`4` DSP（`-33.3%`）、`WNS=+3.324 ns`、`Dyn=0.022 W (-12.0%)`；`150 MHz` **`WNS=+0.548 ns`**（零违例闭合）；`200 MHz` `WNS=-0.038 ns`（仅 3 端点，`Fmax≈198.5 MHz`）。
- **支柱 B3-3（片上 `GEMM→Requant→SFU` 融合与 `150 MHz` 全系统 `vit_soc_v3`）**：
  - 新增 `mypaper/rtl/gemm_sfu_fused_wrapper.v`（7-bit AXI-Lite `0x40..0x4C`、2 级流水化 `INT32→Q7.8` 反量化器、`MAX_TM×256×16b` Softmax 行组装 `row_buf`、统一 64-bit 写合并及 `wp1→wp2` 2 级写地址寄存器流水线）；独立对接 Python `sfu_fixed.py` 全动态范围黄金向量运行 `test_gemm_sfu_fused.tcl` 输出 **`FUSED_ALL_PASS`**（5/5 用例 0-LSB，`m1_gelu_197x64x197` 仅 `+78` cyc / `+0.07%`、`AW` `-48.0%`；`m2_sm_197x64x197` `AW=9,703` `-51.0%` 满载打包）。
  - 新增 `mypaper/build_vit_soc_v3.tcl`（`150 MHz` + `phys_opt_design` + `post_route_phys_opt_design`），导出 `build/vit_soc_v3/vit_soc_v3.xsa`（`252,433` bytes）。全系统实测：**`10,349 (6.02%)` LUT（较 `vit_soc_v2` `-49.4%`）**、**`636 (0.90%)` LUTMem（`-93.9%`）**、`8,227` FF、`49` BRAM Tile、`80` DSP、**`WNS=+0.304 ns`、`WHS=+0.070 ns`、`WPWS=+2.565 ns`（0 Failing Endpoints / `40,445`）**、总功耗 `2.118 W`（PS7 `1.543 W` + PL 动态 `0.356 W` + Static `0.219 W`）。
- 归档中文报告：`mypaper/PHASE_B3_UNIFIED_FUSED_SOC.md`。
- **PR #8 Review 修复**：① `gemm_sfu_fused_wrapper.v` 发出 `core_start` 前补齐 `M/K/N` 非零、`TM/TK/TN` 非零且不超上限统一校验，避免非法融合任务挂起 `u_sfu`；② `sm_next_tile_row` 与 `rq2_row` 比较扩为 17 位防止 `M=65535` 末瓦片回绕；③ 新增 `vit_z7035/gen_fused_golden_hex.py` 由 `test_gemm_sfu_fused.tcl` 自动生成校验并移除 TB 绝对路径；④ TB 新增精确 `e2e_cyc`（`start→done_sticky`）与修正后的 `wr_bytes` 阻塞累加，并增加 `edge_sm_17bit_wrap` 及 `mode=1/2` 非法启动恢复回归。重跑 XSim 输出 `FUSED_ALL_PASS`（`m1_gelu_197x64x197`: `core_cyc=106,715` / `e2e_cyc=106,728`、`wrB=77,618`；`m2_sm_197x64x197`: `core_cyc=452,504` / `e2e_cyc=461,552`、`wrB=77,618`）；报告已区分核心/端到端周期，OOC 与 `vit_soc_v3` 布线结果沿用 `a75d62b`。

---

## [2026-12-22] 阶段 B2：BRAM36 同步读与 3 级流水线重构突破 `200 MHz` / `51.2 GOPS`（分支 `feat/b2-bram-pipeline-fmax`）
- 新增接口兼容核心 `mypaper/rtl/gemm_tiled_bram.v`（`a_buf`/`b_buf` 按 64b 子 bank、`c_buf` 按 32b lane bank 映射至 SDP BRAM；`BRAM -> a_s2/b_s2 -> prod_s3 -> acc_vec` 流水；消除动态地址乘除法；输出字内缓存 1 元素/周期连续吐出）。
- 新增 XSim 测试 `mypaper/sim/tb_gemm_tiled_bram.sv` / `mypaper/test_gemm_tiled_bram.tcl`：**7 组用例全部 0-LSB 通过**（`BRAM_GEMM_ALL_PASS`；`P=64, 197×64×197`: `102,396` cyc、`P=128, 197×64×197`: `71,000` cyc）。
- 新增 OOC 扫频 `mypaper/impl_bram_fmax.tcl`（`xc7z035ffg676-2`）：全部 4 组配置零违例收敛：
  - `bram_p64_150m` (`64×32×64, P=64, 150 MHz`): `5,284 (3.07%)` LUT、`674` LUTMem、`34` BRAM、`130` DSP、`WNS=+0.959 ns`、`0.646 W`；
  - `bram_p64_200m` (`64×32×64, P=64, 200 MHz`): `5,284 (3.07%)` LUT、`674` LUTMem、`34` BRAM、`130` DSP、`WNS=+0.243 ns`（`Fmax≈210.2 MHz`）、`0.804 W`；
  - `bram_p128_150m` (`32×32×128, P=128, 150 MHz`): `9,635 (5.61%)` LUT、`1,362` LUTMem、`66` BRAM、`258` DSP、`WNS=+0.445 ns`、`1.166 W`；
  - `bram_p128_200m` (`32×32×128, P=128, 200 MHz`): `9,641 (5.61%)` LUT、`1,362` LUTMem、`66` BRAM、`258` DSP、`WNS=+0.151 ns`（`Fmax≈206.2 MHz`, `51.2 GOPS`）、`1.531 W`。
- 归档报告：`mypaper/PHASE_B2_BRAM_FMAX.md`（并如实记录每 lane 推断 2 个 DSP48E1 的待优化项，留作 B3 合并 `MREG+PREG` 减半）。
- **PR #7 Review 修复**：将 `gemm_tiled_bram.v` 中 `M`/`K`/`N` 末瓦片判断与推进比较统一扩展为 **17 位无符号相加**（`ld_{k,n,m}_next` / `ld_is_last_{k,n,m}`），防止 `K=65535` 时 `65504+32` 发生 16 位回绕死循环；`tb_gemm_tiled_bram.sv` 将 `mem_a`/`mem_b` 扩至 `65,536` 字节、增加 200,000 周期超时保护并新增 `p64_wrap_1x65535x1` 回归用例。

---

## [2026-12-22] 阶段 B1：消除二次量化真双区间纯移位 PTQ（50k Top-1 仅 -0.06%）与质数维度零填充突发消融（分支 `feat/b1-quant-and-prime-burst`）
- **Track B1-A（算法—硬件协同与 PR #6 Review 补实验）**：
  - 局部 MSE 实验提示二次量化是朴素 `twin_int8` 退化的可能原因（`k=1` 处 `A@V` MSE 放大 **3.1×**）。
  - 在 `vit_z7035/eval_imagenet.py` 实现真双子矩阵纯移位模式 `p2twin_int8_hw_sfu`、对称 `uniform_int8_hw_sfu` 及隔离对照组 `b1_attn_only_hw_sfu`（B 组）；128 张无标签图片（清单 `vit_z7035/p2_calib_128_manifest.json`）校准得 **`4,4,3,3,3,4,4,4,4,4,4,4`**，12 层 Attention MSE 较 `k=0` 降低 **13.4×–157.8×**。
  - **PR #6 A→B→C→D 控制变量补实验**（全量 50,000 与严格排除 128 张校准图后的 **49,872** 张结果统一存档 `vit_z7035/imagenet_eval_50k.json`）：
    - A 组 `twin_int8_hw_sfu`: `71.66%` (`35,829`) / `90.87%`（49,872: `71.66% / 90.87%`）；
    - B 组 `b1_attn_only_hw_sfu`（仅切真 `A@V` k=3）: `71.93%` (`35,963`) / `90.98%`（**`B−A = +0.268%` / `+134` 张**；49,872: **`+0.271%`**）；
    - C 组 `p2twin_k3_hw_sfu`（再切真 `GELU→FC2`）: `72.04%` (`36,018`) / `91.08%`（**`C−B = +0.110%` / `+55` 张**；49,872: **`+0.116%`**）；
    - D 组 `p2twin_int8_hw_sfu`（再加逐层校准 `k`）: **`72.08%` (`36,038`) / `91.07%`**（**`D−C = +0.040%` / `+20` 张**，相对 FP32 Top-1 正确总数净少 31 张 `-0.06%`；49,872: **`72.08% / 91.08%`**, `-0.07% / -0.05%`）。
  - `uniform_int8_hw_sfu`：**`71.89% / 90.87%`**（49,872: `71.90% / 90.87%`）。
- **Track B1-B（质数维度突发消融与精确代价建模）**：
  - 新增 `mypaper/sim/tb_prime_burst_ablation.sv` 与 `mypaper/test_prime_burst_ablation.tcl`（`RD_LAT=4, WR_LAT=2, P=64`），输出 `PRIME_ABL_ALL_PASS`（全有效元素 0-LSB 一致）：`zero_pad_burst` 较 `no_pad_single` 加速 **`2.60×` (`T=197`) / `2.66×` (`T=257`) / `2.79×` (`T=577`)**，较 `pad64_burst` 加速 **`1.33× / 1.25× / 1.11×`**，且 `T=257` 取得 4 方案最低总 DDR 流量（`763,272 B`）。
  - 扩展 `vit_z7035/cost_model.py` 新增 `predict_axi_burst_metrics` 与 `validate_against_prime_burst_xsim`：9 组突发用例 **`AR_tx` 误差 `0.00%`**、**`AW_tx` 误差 `0.00%`**、**周期平均误差 `0.53%`**（最大 `1.37%`）；`unittest` **11/11 通过**（`7.801 s`）。
  - 归档中文报告：`mypaper/PHASE_B1_ABLATION.md`。

---

## [2026-12-22] 全量 ImageNet-1k（50,000 张）4 模式 Top-1/Top-5 实测完成（分支 `feat/imagenet-1k-eval`）
- **评测管线向量化与 0-LSB 校验（`vit_z7035/eval_imagenet.py`）**：
  - 实现纯 PyTorch 向量化定点 SFU（65,536 项预计算 0-LSB `GELU` 查表 + `int64` 精确 `Softmax`/`LayerNorm`），与 `sfu_fixed.py` 逐位对比 **0-LSB 完全一致**；实现逐样本动态量化与交错多进程分片（`--num-shards` / `--shard-idx`），单次 JPEG 解码同步跑完 4 模式，自检通过（`FP32` `B1Err=3.161e-06`、`B2Err=3.039e-06`、INT8 `B1vsB2=0.0e+00`）。
  - `python -m unittest discover -s tests -v` **11/11 通过**（`7.973 s`）。
- **50,000 张完整验证集实测结果**（`timm/deit_tiny_patch16_224.fb_in1k`，`crop_pct=0.875`，4 分片并行总墙钟 `4,045.2 s`，汇总于 `vit_z7035/imagenet_eval_50k.json`）：
  - `fp32`: **Top-1=`72.14%` (`36,069/50,000`) | Top-5=`91.13%` (`45,564/50,000`)**；
  - `uniform_int8`: **Top-1=`71.84%` (`35,921/50,000`, `-0.30%`) | Top-5=`90.88%` (`45,441/50,000`, `-0.25%`)**；
  - `twin_int8`: **Top-1=`71.71%` (`35,854/50,000`, `-0.43%`) | Top-5=`90.85%` (`45,423/50,000`, `-0.28%`)**；
  - `twin_int8_hw_sfu`: **Top-1=`71.66%` (`35,829/50,000`, `-0.48%`) | Top-5=`90.87%` (`45,435/50,000`, `-0.26%`)**。
- **关键科学发现**：定点硬件 SFU（0-LSB）相对浮点非线性（`twin_int8`）仅带来 `-0.05%` Top-1 / `+0.02%` Top-5 变化，基本无损；而未经校准阈值搜索的固定 `t=amax/8` `twin_int8` 虽大幅提升局部 SQNR，但在逐样本动态缩放全量评测上略低于 `uniform_int8`（`-0.13%` Top-1），已在报告 `mypaper/IMAGENET_ACCURACY_EVAL.md` 中如实归档分析。
- **`.gitignore` 补充**：同步保留用户新增的 `/vit_z7035/datasets/`、`*.tar`、`*.parquet` 忽略规则。

---

## [2026-12-13] AXI4 突发与写合并优化、12 层裸机运行时、`P=128`/大瓦片评估与 `vit_soc_v2` 全系统集成（分支 `feat/burst-bram-p128-and-e2e-runtime`）
- **选项 1：AXI4 突发缓存 + 写合并 & 12 层裸机软件栈**：
  - 新增 `mypaper/rtl/gemm_axi_burst_wrapper.v`（64B `ARLEN=7` 读行缓存预取 + 双 INT32 64-bit `WSTRB=8'hFF` 写合并 + 最多 16 个在途 `BRESP`，寄存器接口与 `0x43C00000` 完全兼容）及 `mypaper/sim/tb_gemm_axi_burst.sv`、`mypaper/test_gemm_axi_burst.tcl`。
  - XSim 协同仿真输出 `AXI_BURST_ALL_PASS`：边界用例 `unaligned_64B_cross (17×33×19, T=16×16×16)` 周期 `2,093`（对比基线 `2,669`，**1.28×**，`AR=110, AW=179`）；真实量化向量 `deit_b0_qk (197×64×197, T=32×32×64)` 周期由基线 `gemm_axi_wrapper` 的 `174,236` 降至 **`98,167`（1.77× 加速）**，`AW` 次数由 `38,809` 合并降至 `19,797`（`AR=4,719`），全部 `38,809` 个 INT32 输出 **0-LSB 完全一致**。
  - 新增 12 层 DeiT-Tiny 权重打包器 `vit_z7035/export_vit_runtime.py`、测试 `vit_z7035/tests/test_runtime_export.py`（`python -m unittest discover -s tests -v` **10/10 通过**，`6.191 s`）与自动生成头文件 `mypaper/sw/vit_model_layout.h`（打包 `5,994,624` bytes / `5.99 MB`、202 个 64B 对齐张量，`.gitignore` 已排除 `*.bin`）。
  - 新增完整 12 层裸机 C 运行时 `mypaper/sw/vit_deit_runtime.h` 与 `mypaper/sw/vit_deit_runtime.c`（编排 122 次 GEMM + 73 次 SFU + 残差与 Requantize）；已通过 `microblazeel-xilinx-linux-gnu-gcc.exe -fsyntax-only -Wall -Wextra -DVIT_SYNTAX_CHECK` 语法与类型检查（0 错误、0 警告，未包含 Zynq ARM ELF 链接）。
  - **PR #4 Review 修复**：① `vit_deit_runtime.c` 移除注意力循环内 151 KB 栈数组，分阶段复用 `ctx->mlp_buf`（`-O2 -fstack-usage` 下 `vit_deit_tiny_infer` 栈占用为主机 GCC `272` B、MicroBlaze GCC `128` B）；② `gemm_axi_burst_wrapper.v` 在 `R`/`B` 握手时锁存 `RRESP[1]`/`BRESP[1]` 至 `STATUS.error`（bit 2）、禁止缓存错误读行并在下次启动清错，`tb_gemm_axi_burst.sv` 新增中间读 beat `SLVERR`、最后一笔写 `BRESP` `SLVERR` 与清错恢复用例并重跑 XSim 输出 `AXI_BURST_ALL_PASS`；③ 新增 `mypaper/sw/test_vit_deit_dispatch.c` 与 `test_runtime_export.py` 回归测试（使用模拟寄存器验证 `gemm_calls=122`、`sfu_calls=73` 与栈 `< 4 KiB`，不代表硬件数值或板端性能），`python -m unittest discover -s tests -v` **11/11 通过**；④ 更正文档与 PR 中 GEMM 调度次数 `110 → 122`（`1 + 12×10 + 1`）。
- **选项 2：Roofline 扩展、OOC 布局布线对比与 `vit_soc_v2` 全系统实现（`xc7z035ffg676-2`, 100 MHz）**：
  - 扩展 `vit_z7035/pareto_roofline.py`：`64×32×64 (P=64)` 将 DeiT-Tiny 片外 GEMM 读流量由 `64.81 MB` 降至 `45.70 MB`（减少 **29.5%**），`BW=2` 周期降至 `30,190,251`（`3.31 FPS`）；`32×32×128 (P=128)` 流量 `56.95 MB`，`BW=8` 峰值 `19,356,771` 周期（`5.17 FPS, 12.95 GOPS`）。
  - 新增 `mypaper/impl_scale_opt.tcl` OOC 实测：`p64_t64x32x64`（`64×32×64, P=64`）占用 `15,791 (9.19%)` LUT、`3,795 (1.10%)` FF、`0` BRAM36、`66 (7.33%)` DSP，`WNS=+0.259 ns`、`WHS=+0.052 ns`（0 违例）、无向量功耗 `0.393 W`；`p128_t32x32x128`（`32×32×128, P=128`）占用 `21,763 (12.66%)` LUT、`5,160 (1.50%)` FF、`0` BRAM36、`130 (14.44%)` DSP，`WNS=+0.308 ns`、`WHS=+0.051 ns`（0 违例）、无向量功耗 `0.547 W`。
  - 新增 `mypaper/build_vit_soc_v2.tcl`：将 PS7 + `gemm_axi_burst_wrapper`（`64×32×64, P=64` @ `HP0`）+ `sfu_axi_wrapper`（`MAX_LEN=256` @ `HP1`）集成收敛于 100 MHz，导出 `build/vit_soc_v2/vit_soc_v2.xsa`（`252,410` bytes）。全系统资源与时序：`20,437 (11.89%)` LUT（LUTMem `10,502`）、`8,193 (2.38%)` FF、`0.5 (0.10%)` BRAM36、`74 (8.22%)` DSP、`WNS=+0.244 ns`、`WHS=+0.053 ns`、`WPWS=+4.232 ns`（0 Failing Endpoints / `109,040`），无向量总功耗 `1.908 W`（PS7 `1.537 W`、PL 动态 `0.157 W`、Device Static `0.214 W`）。详见归档报告 `mypaper/VIT_SOC_V2_OPT.md`。

---

## [2026-12-12] 定点硬件 SFU、真实 DeiT-Tiny 权重适配与 `vit_soc_p64` 全系统集成（分支 `feat/sfu-and-real-weights`）
- **真实权重与 ImageNet-1k 评测管线**：
  - 新增 `vit_z7035/convert_deit_weights.py` 与 `vit_z7035/eval_imagenet.py`，更新 `vit_z7035/deit_tiny_quant.py`（精确 `erf` GELU、全 12 层激活范围统计、`twin_int8_hw_sfu` 模式）与 `.gitignore`（排除权重与数据集大文件）。
  - 下载并转换官方 `timm/deit_tiny_patch16_224.fb_in1k` 权重（`deit_tiny_fb_in1k.npz`），PyTorch↔NumPy FP32 前向等价误差 `3.325e-06`（`cos_sim=1.00000000`）；实测 12 层激活上限 `layernorm_in=19.09`、`softmax_in=25.99`、`gelu_in=11.79`，验证 `Q7.8`（`±128`）具备约 5× 余量。
  - 在真实权重样本输入下，`twin_int8_hw_sfu` 达到 `LayerNorm=51.39 dB`、`Softmax=41.14 dB`、`GELU=36.44 dB`，端到端 Logits SQNR `12.60 dB`（高于同输入 `twin_int8` 的 `12.27 dB`）。本机暂无 ImageNet-1k 验证集图片，真实 Top-1/Top-5 待数据集就绪后由 `eval_imagenet.py --data-dir` 实测。
- **定点硬件 SFU 与 XSim 0-LSB 验证**：
  - 新增 `vit_z7035/sfu_fixed.py`、`vit_z7035/tests/test_sfu_fixed.py` 及纯 Verilog-2001 RTL（`mypaper/rtl/sfu_gelu.v`、`sfu_softmax.v`、`sfu_layernorm.v`、`sfu_unit.v`、`sfu_axi_wrapper.v`）。
  - `python -m unittest discover -s tests -v` **9/9 通过**（`6.398 s`）；`test_sfu_axi.tcl`（`mypaper/sim/tb_sfu_axi.sv`）全张量 XSim 协同仿真输出 `SFU_AXI_ALL_PASS`（LayerNorm `197×192`: `357,845` cyc，Softmax `197×197`: `249,211` cyc，GELU `197×768`: `264,780` cyc，边界用例 `18` cyc，227,929+ 元素全部 0-LSB 一致）。
- **Vivado OOC 与 `vit_soc_p64` 全系统集成（`xc7z035ffg676-2`, 100 MHz）**：
  - `synth_sfu_ooc.tcl`：`sfu_unit` 独立 OOC 占用 `1,673 (0.97%)` LUT、`895 (0.26%)` FF、`0.5 (0.10%)` BRAM36、`6 (0.67%)` DSP，`WNS=+2.493 ns`、`WHS=+0.089 ns`、动态功耗估算 `0.025 W`。
  - `build_vit_soc_p64.tcl`：将 `gemm_0 (P=64 @ HP0)` 与 `sfu_0 (@ HP1)` 集成至同一 PS7 系统并导出 `vit_soc_p64.xsa`（`PCW_PACKAGE_NAME=ffg676`），100 MHz 全收敛（LUT `14,830 (8.63%)`、FF `6,163 (1.79%)`、BRAM36 `0.5 (0.10%)`、DSP `74 (8.22%)`、`WNS=+0.306 ns`、`WHS=+0.047 ns`、`WPWS=+4.232 ns`，0 Failing Endpoints，无向量估算总功耗 `1.912 W`，其中 PS7 `1.537 W`、PL 动态 `0.160 W`、Device Static `0.214 W`）；同步新增裸机驱动 `mypaper/sw/vit_soc_test.c` 与详细报告 `mypaper/SFU_AND_VIT_SOC.md`。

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
