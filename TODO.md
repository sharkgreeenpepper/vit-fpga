# 待办事项与后续路线（TODO.md）

按优先级划分为 **P0（需用户确认或外部条件）**、**P1（不依赖板卡可立即推进）** 与 **P2（论文撰写与答辩收尾）**。

---

## P0：阻塞项与需要补充的外部条件
- [x] **核实开发板芯片实际封装**：实物确认板卡为 **ALINX AX7Z035B V2.0**（保留散热风扇未拆），以官方手册第 6 页 `XC7Z035-2FFG676I` 为准，对应 Vivado part `xc7z035ffg676-2`；全部 20 个构建/仿真脚本已统一切换为 `xc7z035ffg676-2` 并完成 `gemm_soc_p64` 重建复核（仍保留 `-tclargs <part>` 一键覆盖能力）。
- [ ] **获取板卡官方引脚/DDR3 预设约束**：核实是否有 ALINX（黑金）原厂 AX7Z035B V2.0 Vivado 工程预设与 XDC 引脚约束，避免生成上板 `.bit` 时因 DDR 时序参数偏差导致内存不稳定。
- [ ] **接入 ImageNet-1k 验证集跑通全量 Top-1/Top-5 实测**：官方 `timm/deit_tiny_patch16_224.fb_in1k` 真实权重转换（`convert_deit_weights.py`）与评测脚本（`eval_imagenet.py`）已就绪并完成 `--self-test` 等价校验；待获取 ImageNet-1k 验证集后运行 `python eval_imagenet.py --data-dir <val_dir>` 采集 FP32 vs Uniform INT8 vs Twin-Uniform INT8 vs Twin-Uniform+HW-SFU 真实准确率。
- [x] **审阅并合并当前 PR**：PR #1（`feat/quant-and-soc-p64 -> main`，`cdd3ce2`）已合并完成（后续可在 GitHub 仓库 `Settings -> Branches` 按需为 `main` 开启分支保护）。

---

## P1：近期工程深化任务
- [x] **非线性算子定点硬件化（SFU）**：
  - 已完成定点 `GELU` / `Softmax` / `LayerNorm` Python 黄金模型（`sfu_fixed.py`）及纯 Verilog-2001 RTL（`sfu_gelu.v`、`sfu_softmax.v`、`sfu_layernorm.v`、`sfu_unit.v`、`sfu_axi_wrapper.v`），XSim 通过 22.8 万余真实 DeiT-Tiny Block-0 元素的 0-LSB 校验，并完成 `vit_soc_p64 (PS7 + GEMM P=64 + SFU)` 100 MHz 全系统布局布线。
- [ ] **进一步探索 `P=128` 或 BRAM 大瓦片配置（视时序与带宽而定）**：
  - 当前 `gemm_soc_p64` 仅占用 7.14% LUT、7.44% DSP、0% BRAM36；评估 `MAX_TM=64, MAX_TK=64, MAX_TN=64`（映射至片上 BRAM36）进一步将片外流量从 `64.8 MB` 压低至 `45.7 MB` 的收益与时序收敛情况。
- [ ] **多 AXI HP 口并发访存优化**：
  - 评估在 `gemm_soc_p64` 中拆分 A 读、B 读/C 写到 PS7 `S_AXI_HP0` + `S_AXI_HP1` 双 64-bit 端口，或在突发长度上升级为多 beat 连续行突发（减少单次 AR 握手开销）。
- [ ] **实物上板闭环验证（方向 C，需硬件就绪后执行）**：
  - 生成对应封装的 `.bit` 文件，在 Vitis 导入 `gemm_soc_p64.xsa` 编译运行 `sw/gemm_soc_test.c`，采集 Zynq-7035B 真实板上推理延迟（FPS）、带宽与功耗计实测功率（GOPS/W），并加入 CPU/GPU 基线横向对比。

---

## P2：硕士学位论文撰写与答辩准备
- [ ] **补全实验对比图表**：整理三路存储消融、HLS vs Vivado 综合口径对比、`P=8/16/32/64` Pareto 曲线、代价模型误差验证及量化 SQNR/准确率表格。
- [ ] **起草大论文核心章节（有证据先写，缺实测处留标注）**：
  - 第三章：ViT 推理瓶颈分析与 Twin-Uniform 硬件友好量化方法；
  - 第四章：带宽感知分块代价模型与可重构双缓冲 GEMM 硬件架构；
  - 第五章：Zynq PS/PL 异构系统集成与实验评估（仿真/综合部分先定稿，板测部分待 P1 实测回填）。
- [ ] **按学校研究生院学位论文模板排版、校对参考文献与准备答辩 PPT**（目标时间：2027 年 3 月前完成初稿）。
