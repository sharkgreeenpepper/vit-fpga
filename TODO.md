# 待办事项与后续路线（TODO.md）

按优先级划分为 **P0（需用户确认或外部条件）**、**P1（不依赖板卡可立即推进）** 与 **P2（论文撰写与答辩收尾）**。

---

## P0：阻塞项与需要补充的外部条件
- [x] **核实开发板芯片实际封装**：实物确认板卡为 **ALINX AX7Z035B V2.0**（保留散热风扇未拆），以官方手册第 6 页 `XC7Z035-2FFG676I` 为准，对应 Vivado part `xc7z035ffg676-2`；全部 20 个构建/仿真脚本已统一切换为 `xc7z035ffg676-2` 并完成 `gemm_soc_p64` 重建复核（仍保留 `-tclargs <part>` 一键覆盖能力）。
- [ ] **获取板卡官方引脚/DDR3 预设约束**：核实是否有 ALINX（黑金）原厂 AX7Z035B V2.0 Vivado 工程预设与 XDC 引脚约束，避免生成上板 `.bit` 时因 DDR 时序参数偏差导致内存不稳定。
- [x] **接入 ImageNet-1k 验证集跑通全量 Top-1/Top-5 实测**：已完成 50,000 张完整验证集 4 模式评测（`vit_z7035/imagenet_eval_50k.json` & `mypaper/IMAGENET_ACCURACY_EVAL.md`）：`fp32` **`72.14% / 91.13%`**、`uniform_int8` **`71.84% / 90.88%`**、`twin_int8` `71.71% / 90.85%`、`twin_int8_hw_sfu` **`71.66% / 90.87%`**（0-LSB 硬件 SFU 相对 FP32 仅 `-0.48%` Top-1 / `-0.26%` Top-5）。
- [x] **审阅并合并当前 PR**：PR #1（`cdd3ce2`）至 PR #4（`1564c1a`）均已合并完成（后续可在 GitHub 仓库 `Settings -> Branches` 按需为 `main` 开启分支保护）。

---

## P1：近期工程深化任务
- [x] **非线性算子定点硬件化（SFU）**：
  - 已完成定点 `GELU` / `Softmax` / `LayerNorm` Python 黄金模型（`sfu_fixed.py`）及纯 Verilog-2001 RTL（`sfu_gelu.v`、`sfu_softmax.v`、`sfu_layernorm.v`、`sfu_unit.v`、`sfu_axi_wrapper.v`），XSim 通过 22.8 万余真实 DeiT-Tiny Block-0 元素的 0-LSB 校验，并完成 `vit_soc_p64 (PS7 + GEMM P=64 + SFU)` 100 MHz 全系统布局布线。
- [x] **进一步探索 `P=128` 与 `64×32×64` 大瓦片配置（已完成 Pareto 与 OOC 实测）**：
  - 已完成 `pareto_roofline.py`、`impl_scale_opt.tcl` OOC 实测（`p64_t64x32x64`：`WNS=+0.259 ns`, `15,791 LUT`, `66 DSP`, `45.70 MB` 读流量；`p128_t32x32x128`：`WNS=+0.308 ns`, `21,763 LUT`, `130 DSP`），并已将 **`64×32×64 (P=64)` + `gemm_axi_burst_wrapper`** 合入 `vit_soc_v2` 全系统布局布线。
- [x] **AXI4-Full 突发传输与写合并优化（已完成 `gemm_axi_burst_wrapper` 与 `vit_soc_v2` 集成）**：
  - 已实现 `gemm_axi_burst_wrapper.v`（64B `ARLEN=7` 读缓存 + 双 INT32 写合并 + 16 在途 `BRESP`），XSim `deit_b0_qk` 单算子获得 **1.77× 加速**（`174,236 -> 98,167` 周期），`vit_soc_v2` 全系统 100 MHz 收敛并导出 `vit_soc_v2.xsa`。（可选后续：若实板需要更高理论带宽，可进一步将 `gemm_0` 的 A/B 读拆分为双 HP 口或接入 `P=128`。）
- [x] **阶段 B1（方案 B 冲击高水平论文）**：
  - 已完成消除二次量化误差的真双子矩阵纯移位 PTQ（`p2twin_int8_hw_sfu`：`72.08% / 91.07%`，全量 50k 仅 `-0.06%` Top-1 / `-0.06%` Top-5！）、`uniform_int8_hw_sfu`（`71.89% / 90.87%`）、质数维度 `T={197,257,577}` 4 路突发消融（`PRIME_ABL_ALL_PASS`）与精确突发代价模型（`AR/AW` 误差 `0.00%`，周期误差 `0.53%`），报告见 `mypaper/PHASE_B1_ABLATION.md`。
- [x] **阶段 B2（BRAM36 同步读 + DSP48E1 流水线重构，目标 `150–200 MHz`）**：
  - 已完成 `gemm_tiled_bram.v`（7 组 XSim 0-LSB 通过），`P=64`（`5,284` LUT, `674` LUTMem, `WNS=+0.243 ns`, `Fmax≈210.2 MHz`）与 `P=128`（`9,641` LUT, `1,362` LUTMem, `WNS=+0.151 ns`, `Fmax≈206.2 MHz`, `51.2 GOPS`）均零违例收敛于 **`200 MHz`**，报告见 `mypaper/PHASE_B2_BRAM_FMAX.md`。
- [x] **阶段 B3（`MREG+PREG` 单 DSP 打包 + 资源共享统一 0-LSB SFU + `GEMM→SFU` 片上直连融合 `vit_soc_v3`）**：
  - 已完成原生单 `DSP48E1` 打包（DSP 严格减半：`P=64: 130→66` / `P=128: 258→130`，`200 MHz` `Fmax=217.7/210.8 MHz`）；`sfu_unified.v` 实现 `0` BRAM、`4` DSP（`-33.3%`）且 `150 MHz` 收敛（`227,929` 元素 0-LSB）；`gemm_sfu_fused_wrapper.v` 5/5 用例 0-LSB 通过（`AW` `-48.0%–51.0%`）；全系统 **`vit_soc_v3`（`150 MHz`）** LUT 减半至 `10,349 (6.02%)`、`WNS=+0.304 ns`（`0` 违例），报告见 `mypaper/PHASE_B3_UNIFIED_FUSED_SOC.md`。
- [ ] **实物上板闭环验证（阶段 B4 / 方向 C，需硬件就绪后执行）**：
  - 结合 AX7Z035B V2.0 引脚/DDR3 预设约束为 `vit_soc_v3`（`150 MHz`）或 `vit_soc_v2`（`100 MHz`）生成 `.bit`，在 Vitis 导入 `.xsa` 并升级编译 `sw/vit_deit_runtime.c`（适配 `0x40..0x4C` 融合寄存器，加载 `deit_tiny_weights.bin` 至 DDR），采集 12 层 DeiT-Tiny 真实板上延迟（FPS）、HP 口实测带宽与整板实测功耗（GOPS/W），并加入 CPU/GPU 基线横向对比。

---

## P2：硕士学位论文撰写与答辩准备
- [ ] **补全实验对比图表**：整理三路存储消融、HLS vs Vivado 综合口径对比、`P=8/16/32/64` Pareto 曲线、代价模型误差验证及量化 SQNR/准确率表格。
- [ ] **起草大论文核心章节（有证据先写，缺实测处留标注）**：
  - 第三章：ViT 推理瓶颈分析与 Twin-Uniform 硬件友好量化方法；
  - 第四章：带宽感知分块代价模型与可重构双缓冲 GEMM 硬件架构；
  - 第五章：Zynq PS/PL 异构系统集成与实验评估（仿真/综合部分先定稿，板测部分待 P1 实测回填）。
- [ ] **按学校研究生院学位论文模板排版、校对参考文献与准备答辩 PPT**（目标时间：2027 年 3 月前完成初稿）。
