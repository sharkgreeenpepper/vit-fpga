# 基于 FPGA 的 Vision Transformer 推理加速方法与架构研究（硕士学位论文全稿初稿 v1.1）

> **文档用途与范围**：本全稿对应仓库 `TODO.md` 中的 **P2（硕士学位论文撰写与答辩准备）**，整合全课题自研实验成果（阶段 M1–M4、方向 A/B、阶段 B1–B7），以可直接迁移至学校学位论文模板的学术写作体例，完整覆盖：
> - **中英文摘要与关键词**、**全书章节目次**；
> - **第一章：绪论**（研究背景、国内外现状与基线审计、主要研究内容与组织结构）；
> - **第二章：Vision Transformer 基础与嵌入式 FPGA 异构平台约束**（DeiT-Tiny 数学模型、Zynq-7035B PS/PL 架构与 AXI4 存储层次、定点量化与 Roofline 基础）；
> - **第三章：ViT 推理瓶颈分析与硬件友好量化方法**（工作负载拆解、激活定标、二次量化成因、真双区间纯移位 PTQ、50,000 张 ImageNet-1k 实证、128 张零重叠训练图校准与 0-LSB 定点 SFU）；
> - **第四章：带宽感知分块代价模型与可重构异构加速硬件架构**（三路存储消融、HLS vs Vivado 统一综合口径、三级校核代价模型、质数维突发消融、`P=8/16/32/64` Pareto、BRAM/单 DSP 重构、并行非线性与片上融合架构）；
> - **第五章：Zynq-7035B PS/PL 异构系统集成与实板综合评估**（七代 SoC 演进、AX7Z035B V2.0 三代硅片实测、Cortex-A9 裸机 12 层端到端双模式评测与耗时拆解、PS-XADC 遥测与证据边界）；
> - **第六章：总结与展望**、**参考文献（GB/T 7714 格式）**、**附录 A（9 组自动矢量出图索引，对应 `vit_z7035/plot_thesis_figures.py`）** 与 **附录 B（排版与答辩清单）**。
>
> **证据边界总声明**：本文所有数值均严格取自本仓库自研实验报告与实测日志，严禁混用或编造数据，并按以下五类口径显式标注边界：**① Python 软件参考/全量 ImageNet 评测**、**② Vivado XSim 2025.2 行为级 0-LSB 仿真**、**③ Vivado 2025.2 OOC/全系统综合与布局布线**、**④ Vivado 无向量功耗估算**、**⑤ ALINX AX7Z035B V2.0（`XC7Z035-2FFG676I` / `xc7z035ffg676-2`）真实硅片与 1 GB DDR3 实测**。历史 M1–M4 与方向 A 归档实验使用 `xc7z035fbg676-2`（内核逻辑资源与 `-2` 速度等级与 `ffg676` 完全一致），其余所有全系统与板测均基于实物核验后的 `xc7z035ffg676-2`。本文完全独立于任何第三方参考工程及早期芯片前期工作。

---

## 全文摘要（草稿）与章节目次

### 摘要（草稿）

Vision Transformer（ViT）凭借全局自注意力机制在图像分类等视觉任务中展现出优异的建模能力，但其部署于资源受限的嵌入式 FPGA 平台时面临四重核心瓶颈：（1）非线性算子（Softmax 与 GELU）输出呈强长尾与非对称分布，传统对称均匀 INT8 量化精度损失显著，而朴素反量化双区间方案存在隐蔽的二次量化误差；（2）以 DeiT-Tiny 为代表的序列长度 $T=197$ 属于质数维度，导致外部 DDR 突发访问频繁跨 64 字节边界、产生大量非对齐开销或零填充冗余；（3）受片上存储与 DDR 带宽双重约束，单纯堆叠计算阵列并行度难以转化为线性性能增益，且片上缓存若映射为分布式 LUTRAM 会迅速压低系统主频；（4）随着矩阵乘（GEMM）并行度与总线突发效率提升，串行定点非线性算子（Softmax、LayerNorm）与中间张量片外往返演变为系统首要性能墙。

针对上述问题，本文面向嵌入式异构平台 **Xilinx Zynq-7035B（ALINX AX7Z035B V2.0，`xc7z035ffg676-2`）**，以 **DeiT-Tiny（224×224, batch=1）** 为目标模型，开展了算法—模型—硬件—系统全栈协同设计与实物验证，主要工作与创新如下：

1. **消除二次量化误差的真双区间纯移位 PTQ 与 0-LSB 定点硬件 SFU**：定位朴素反量化 Twin-Uniform 在端到端 ImageNet-1k 上反逊于均匀量化的根因为二次量化网格失配；提出真双子矩阵纯移位量化方案，硬件仅需右移（`>>3`/`>>4`）与符号判断，零乘法开销。结合全整数 `Q7.8`/`UQ0.15` 定点特殊功能单元（SFU），在官方预训练权重与完整 50,000 张 ImageNet-1k 验证集上取得 **72.08% Top-1 / 91.07% Top-5**（相对 FP32 基线 72.14% / 91.13% 仅下降 **-0.06% / -0.06%**；严格排除校准样本后的 49,872 张验证集为 72.08% / 91.08%），并通过 128 张与验证集文件和像素均零重叠的独立训练样本验证了逐层移位序列（`4,4,3,3,3,4,4,4,4,4,4,4`）的跨集一致性。
2. **存储带宽与突发感知解析代价模型及质数维度零填充突发机制**：通过三路存储消融与统一 Vivado OOC 综合口径分离缓存复用与并行度贡献，建立涵盖双缓冲重叠、64B 行缓存跨边界重填与写合并的解析代价模型。模型跨并行度 $P \in \{8, 16, 32, 64\}$ 的 16 组 XSim 校核平均误差为 **0.02%**（最大 0.13%）；在质数序列 $T \in \{197, 257, 577\}$ 上，AXI `AR`/`AW` 事务数预测误差为 **0.00%**、总周期平均误差 **0.53%**，无填充突发方案较单拍访问提速 **2.60×–2.79×**、较 64B 零填充方案提速 **1.11×–1.33×**；在 AX7Z035B 实物 DDR3 标定读延迟 $L_{\text{rd}}=26$ 拍后，全 8 类 DeiT-Tiny GEMM 装填周期平均预测误差仅为 **1.06%**。
3. **高主频单 DSP 打包 GEMM、并行非线性核与片上融合多端口 SoC 架构**：提出分 Bank 同步简单双口 BRAM 与原生 `DSP48E1`（`MREG+PREG`）单原语打包架构，将 LUTRAM 削减 **89.3%–94.7%**、DSP 严格减半，使 $P=64/128$ 核 OOC 最高频率突破 **217.7 / 210.8 MHz**；进一步提出片上 `GEMM → Requant → GELU/Softmax` 直连融合通路、8 路并行 Softmax + 乒乓行缓冲、4 路总线匹配向量化 LayerNorm 及 `HP0`/`HP2` 双端口并发读通路，集成收敛于 **175.000 MHz**（`WNS=+0.138 ns`，0 违例端点），仅消耗 13.04% LUT、21.00% BRAM 与 19.11% DSP。
4. **AX7Z035B 实物硅片多代演进验证与 ARM Cortex-A9 端到端闭环**：在真实 1 GB `MT41J256M16` DDR3 平台上完成四代 SoC（`vit_soc_v3` → `v4` → `v5`）实板测试。纯 PL+DDR3 算子加权吞吐从 `vit_soc_v3` 未融合的 **1.231 FPS**（812.52 ms）依次跃升至 `v3` 融合 **1.771 FPS**、`v4`（`P=128` 全突发）**3.255 FPS**，直至 `v5`（175 MHz + 并行 SFU + 双 HP 读）的 **7.363 FPS**（135.81 ms，含写回尾部），非线性融合与 LayerNorm 占比从 **57.0%** 压降至 **17.47%**，两次独立烧录 15 项算子 2,664,151 个元素均达 **0-LSB 零误差**。进一步在 ARM Cortex-A9 上完成 12 层裸机端到端推理闭环，将两张真实 ImageNet 图像从 DDR patch 到 Top-1 的端到端平均延迟从 **1715.33 ms** 降至 **1302.30 ms**（提速 1.317×，12 轮 12,000 个 logits 与软件量化参考逐项相等），并基于 Global Timer 定量揭示了 PS 端软件后处理占比 85.57% 的系统级瓶颈。

**关键词**：Vision Transformer；FPGA 加速器；Zynq-7035；硬件友好量化；解析代价模型；片上算子融合；并行非线性单元

### Abstract

Vision Transformers (ViTs) have achieved strong performance on visual recognition tasks through global self-attention, yet deploying ViTs on resource-constrained embedded FPGA platforms faces four coupled bottlenecks: (1) highly skewed and asymmetric activation distributions after Softmax and GELU degrade conventional uniform INT8 quantization, while naive dequantized twin-uniform schemes suffer from hidden double-quantization error; (2) prime token sequence lengths such as $T=197$ in DeiT-Tiny trigger frequent 64-byte DDR burst boundary crossings, causing either unaligned single-beat stalls or wasteful zero-padding overhead; (3) under tight on-chip SRAM and DDR3 bandwidth constraints, naively scaling MAC parallelism yields sub-linear speedup, and mapping tile buffers to distributed LUTRAM severely caps operating frequency; and (4) once matrix multiplication (GEMM) parallelism and burst efficiency improve, serial fixed-point nonlinear operators (Softmax and LayerNorm) and off-chip intermediate tensor round-trips become the dominant performance wall.

To address these challenges, this thesis conducts full-stack algorithm–model–hardware–system co-design and physical silicon verification for **DeiT-Tiny (224×224, batch=1)** on the embedded heterogeneous SoC **Xilinx Zynq-7035B (ALINX AX7Z035B V2.0, `xc7z035ffg676-2`)**. The main contributions are summarized as follows:

1. **Double-Quantization-Free Power-of-Two Twin-Submatrix PTQ and 0-LSB Fixed-Point SFU**: We identify double-quantization grid mismatch as the root cause behind the accuracy degradation of naive dequantized twin-uniform quantization, and propose a true twin-submatrix power-of-two shift-only PTQ method requiring only bit-shifts (`>>3`/`>>4`) and sign splitting in hardware. Coupled with a bit-exact 0-LSB integer Special Function Unit (SFU) in `Q7.8`/`UQ0.15` arithmetic, the proposed scheme achieves **72.08% Top-1 / 91.07% Top-5** on the full 50,000-image ImageNet-1k validation set (only **-0.06% / -0.06%** relative to the 72.14% / 91.13% FP32 baseline; 72.08% / 91.08% on the strictly excluded 49,872-image split). Independent calibration on 128 unlabeled training images with zero file-hash and pixel-hash overlap reproduces the exact per-layer shift vector (`4,4,3,3,3,4,4,4,4,4,4,4`).
2. **Bandwidth- and Burst-Aware Analytical Cost Model and Zero-Padding Prime-Dimension Burst Mechanism**: Through three-way memory-constrained ablation and unified Vivado OOC synthesis, we decouple buffer reuse from compute parallelism and formulate an analytical cost model capturing ping-pong double buffering, 64B cache-line cross-boundary refills, and write coalescing. Across $P \in \{8, 16, 32, 64\}$, the model attains **0.02%** mean relative error (0.13% max) against 16 XSim simulations. Across prime token lengths $T \in \{197, 257, 577\}$, it predicts AXI `AR`/`AW` transactions with **0.00%** error and total cycles within **0.53%** mean error, while our zero-padding burst wrapper achieves **2.60×–2.79×** speedup over single-beat access and **1.11×–1.33×** over 64B-padded bursts. After calibrating the physical DDR3 read latency ($L_{\text{rd}}=26$ cycles) on AX7Z035B, the model predicts `load_cycles` across all 8 DeiT-Tiny GEMM classes with **1.06%** mean error.
3. **High-Frequency Single-DSP Packed GEMM, Parallel Nonlinear Cores, and Fused Multi-HP SoC Architecture**: We refactor tile buffers into banked synchronous simple dual-port BRAM and directly instantiate native `DSP48E1` primitives (`MREG+PREG`), cutting LUTRAM by **89.3%–94.7%** and halving DSP count while pushing $P=64/128$ OOC $F_{\max}$ to **217.7 / 210.8 MHz**. Furthermore, we integrate on-chip `GEMM → Requant → GELU/Softmax` fusion, an 8-lane parallel Softmax engine with ping-pong row buffers, a 64-bit bus-matched 4-lane vectorized LayerNorm core, and dual-HP (`HP0`/`HP2`) concurrent read channels. The complete `vit_soc_v5` system closes timing at **175.000 MHz** (`WNS=+0.138 ns`, zero failing endpoints) while consuming only 13.04% LUTs, 21.00% BRAM, and 19.11% DSPs.
4. **Multi-Generation AX7Z035B Silicon Validation and ARM Cortex-A9 End-to-End Closure**: Across three generations of on-board SoC implementations (`vit_soc_v3` → `v4` → `v5`) on real 1 GB DDR3 silicon, PL+DDR3 operator-weighted throughput advances from **1.231 FPS** (`v3` unfused, 812.52 ms) to **1.771 FPS** (`v3` fused), **3.255 FPS** (`v4`, `P=128` full burst), and **7.363 FPS** (`v5`, 175 MHz parallel SFU + dual-HP, 135.81 ms including write-tail), compressing the combined `QK^T→Softmax` and `LayerNorm` cycle share from **57.0%** down to **17.47%** with **0-LSB** zero mismatch across 2,664,151 verified elements over two independent bitstream runs. Finally, deploying full 12-layer bare-metal inference on ARM Cortex-A9 reduces end-to-end patch-to-Top-1 latency on two real ImageNet images from **1715.33 ms** to **1302.30 ms** (1.317× speedup; all 12,000 logits across 12 runs match the quantized reference identically), while Global Timer profiling quantitatively exposes the 85.57% PS-side software post-processing bottleneck.

**Keywords**: Vision Transformer; FPGA Accelerator; Zynq-7035; Hardware-Friendly Quantization; Analytical Cost Model; On-Chip Operator Fusion; Parallel Nonlinear Unit

---

### 全书章节目次

- **第一章 绪论**（1.1 研究背景与意义；1.2 国内外研究现状与开源基线审计；1.3 本文主要研究内容与创新点；1.4 论文组织结构）
- **第二章 Vision Transformer 基础与嵌入式 FPGA 异构平台约束**（2.1 Vision Transformer 与 DeiT-Tiny 网络结构；2.2 Xilinx Zynq-7035B 异构硬件架构与 AXI4 存储层次；2.3 定点量化与 Roofline 性能建模基础；2.4 本章小结）
- **第三章 ViT 推理瓶颈分析与硬件友好量化方法**（3.1 DeiT-Tiny 工作负载分析；3.2 官方权重激活定标；3.3 二次量化成因与真双区间纯移位 PTQ；3.4 0-LSB 全整数定点 SFU；3.5 全量 50,000 张 ImageNet-1k 评测与独立训练样本零重叠校准）
- **第四章 带宽感知分块代价模型与可重构异构加速硬件架构**（4.1 存储约束三路消融与统一综合口径对比；4.2 带宽与突发感知解析代价模型及 Pareto 分析；4.3 BRAM36 与原生单 DSP48E1 高主频重构；4.4 片上融合、并行非线性与双 HP 读通路架构）
- **第五章 Zynq-7035B PS/PL 异构系统集成与实板综合评估**（5.1 验证平台与板级约束；5.2 七代 SoC 资源与时序演进；5.3 三代实物硅片性能跃升；5.4 ARM Cortex-A9 裸机 12 层端到端实测与剖析；5.5 PS-XADC 遥测、文献定位与证据边界）
- **第六章 总结与展望**（6.1 全文工作总结；6.2 当前局限性分析；6.3 未来研究展望）
- **参考文献**
- **附录 A：全论文实验对比图表总索引与自动出图说明**
- **附录 B：学位论文排版、校对与答辩准备清单**

---

## 第一章 绪论

### 1.1 研究背景与意义

近年来，基于自注意力机制的 Transformer 架构从自然语言处理领域迅速拓展至计算机视觉领域。自 Dosovitskiy 等人提出 Vision Transformer（ViT）以及 Touvron 等人提出面向数据高效训练的 DeiT 系列以来，ViT 凭借全局感受野和优异的尺度扩展性，在图像分类、目标检测、语义分割与多模态感知等任务中逐步超越传统卷积神经网络（CNN），成为新一代视觉骨干网络的核心范式。

随着边缘智能与端侧感知应用的普及，将 ViT 部署于无人系统、工业质检、智能监控与便携式医疗终端等资源受限边缘场景的需求日益迫切。然而，嵌入式 GPU 受限于功耗包络与固定访存层次，专用 ASIC 流片周期长且难以适应快速演进的注意力算子变体；相比之下，兼具可重构并行逻辑、硬核乘法累加单元（DSP48E1）、片上块存储（BRAM）与双核 ARM 处理器的异构 SoC FPGA（如 Xilinx Zynq-7000 系列）能够在数瓦级功耗下提供定制化数据通路与确定性低延迟，是边缘侧 ViT 推理加速的理想载体。

但是，将 ViT 高效映射到中低端嵌入式 FPGA（如本文目标器件 **XC7Z035B**，具备 171.9k LUT、500 块 BRAM36、900 颗 DSP48E1 及单组 32-bit 外部 DDR3）并非对传统 CNN 加速器的简单移植，而是面临显著的算法—硬件鸿沟：
1. **激活分布极端化引发量化退化**：ViT 的 Post-Softmax 注意力概率高度偏向零点且伴随尖锐峰值，Post-GELU 激活具有强烈正负不对称性，常规对称均匀 INT8 量化易造成明显精度损失；若采用多区间量化，则必须避免中间反量化引入的隐蔽二次量化误差并消除硬件非移位缩放开销。
2. **质数序列长度破坏总线突发效率**：以标准 $224\times 224$ 输入、$16\times 16$ 分块为例，拼接 `[CLS]` 令牌后的序列长度 $T = 197$（以及 ViT-14 的 $T=257$、高分辨率 ViT-384 的 $T=577$）均为质数。这导致矩阵行步长无法对齐 64 字节 AXI 突发边界，直接迫使传统硬件在“低效单拍访问”与“高冗余零填充”之间被动妥协。
3. **存储带宽与片上逻辑的紧耦合约束**：在单路 32-bit DDR3 与有限 BRAM 约束下，盲目提高计算阵列并行度往往迅速撞上 Roofline 带宽墙；同时，若片上瓦片缓存被综合工具错误映射到分布式 LUTRAM，将导致布线拥塞、主频被压制在 100 MHz 附近，难以发挥器件潜力。
4. **非线性算子与系统级调度长尾凸显**：当 GEMM 阵列和 AXI 突发通路得到充分优化后，串行实现的 Softmax、LayerNorm 及 PS/PL 之间频繁的中间张量回写、格式转换与 Cache 维护迅速上升为主导瓶颈。

因此，围绕资源受限嵌入式 FPGA 开展“低损硬件友好量化—精确带宽代价建模—高主频融合并行硬件—真实硅片与裸机端到端验证”的全栈研究，既对深化 ViT 软硬件协同设计方法具有学术价值，也对推动视觉大模型向国产化/低功耗端侧硬件落地具有实际工程意义。

### 1.2 国内外研究现状与开源基线审计

#### 1.2.1 ViT 硬件友好量化与定点非线性研究现状

在量化算法层面，Liu 等人提出的 PTQ4ViT 针对 Softmax 与 GELU 后的特殊分布引入了 Twin-Uniform（双区间均匀）量化思想并采用 Hessian 引导搜索；Lin 等人提出的 FQ-ViT 引入 Log2 量化处理注意力图并对 LayerNorm 实施整数化；Li 等人提出的 I-ViT 实现了完全整数化（Integer-Only）的 ViT 推理，以移位和多项式近似替代浮点非线性算子；Kim 等人的 I-BERT 与 Milakov 等人的 Online Softmax 以及 Dao 等人的 FlashAttention 则分别推动了整数非线性逼近与在线分块归一化流的发展。

现有量化研究存在两类常见工程落差：一方面，许多算法工作仅在浮点框架下模拟假量化（Fake Quantization），忽略了反量化回浮点后送入下层矩阵乘时可能诱发的二次量化问题；另一方面，非线性近似常依赖较高阶多项式或查找表与浮点反量化混用，缺乏与 RTL 电路逐位 0-LSB 对齐的全量 50,000 张 ImageNet-1k 验证。本文针对这两项缺口，在第三章给出了二次量化的实证定位、零乘法纯移位真双子矩阵方案以及与 Verilog RTL 0-LSB 一致的全整数 SFU 验证闭环。

#### 1.2.2 FPGA ViT 推理加速器架构研究现状与开源基线审计

在硬件架构层面，国内外学者提出了多种 FPGA ViT 加速方案。例如，Wang 等人的 ViA 面向 Alveo 高带宽数据中心 FPGA 设计了分块计算与片上缓冲架构；Li 等人的 Auto-ViT-Acc 探索了混合精度框架与自动搜索；You 等人的 ViTCoD 利用注意力稀疏性实施剪枝与协同调度；Dong 等人的 HeatViT 在嵌入式 ZCU102 平台上结合令牌剪枝与硬件加速器实现实时推理。

针对最新发表的开源基线工作，本课题在研究初期（2026 年 11 月）开展了定向文献检索与代码级可复现性审计（归档于 `mypaper/LITERATURE_BASELINES.md`）：
- **HG-PIPE（ICCAD 2024）**：提供了模块化 HLS 矩阵乘、片上缓存与 DATAFLOW 数据流代码，且 MIT 开源许可证清晰。本课题直接接入其上游动态权重矩阵乘模板（`hg_matmul.cpp`），在统一存储延迟模型与统一 Vivado OOC 综合流程下开展三路存储消融与口径对照，并据此发现了 Vitis HLS 估算 LUT 相对 Vivado 实际综合偏高 2.63×–2.83× 的重要口径偏差。
- **FlexViT（FPL 2026 accepted）**：面向 PYNQ-Z2 探索了 INT8 GEMM、输入/权重复用切换与深度优先分块。审计确认其仓库未声明开源许可证且依赖 SystemC/SECDA-TFLite，因此仅作方法论对比而不纳入代码编译；同时也促使本文避免将单纯的“逐层复用选择”作为核心创新主张，而是聚焦于**无填充质数维 64B 突发建模、BRAM/单 DSP 高主频重构、并行非线性片上融合及真实 Zynq-7035B 硅片闭环**等具备明确增量且可完整复现的研究主线。
- **其他近期工作（如 UbiMoE, ISCAS 2025 等）**：主要面向稀疏专家混合（MoE）路由，与稠密 ViT 推理存在算子形态差异，仅作相关背景参考。

### 1.3 本文主要研究内容与创新点

面向上述瓶颈与文献空白，本文以 **DeiT-Tiny** 与 **ALINX AX7Z035B V2.0（`xc7z035ffg676-2`）** 为全栈研究载体，完成以下四方面研究内容：

1. **硬件友好量化与 0-LSB 定点非线性协同设计（第三章）**：剖析 DeiT-Tiny 全层计算与访存特征及真实激活范围；揭示朴素双区间量化退化的二次量化机理，提出消除二次量化的真双子矩阵纯移位 PTQ 及 0-LSB 定点 SFU，在完整 50,000 张 ImageNet-1k 与独立 128 张零重叠训练样本上完成精度与跨集一致性验证。
2. **带宽与突发感知解析代价模型与高主频重构（第四章 4.1–4.3）**：通过三路存储消融与统一 Vivado 综合分离缓存复用与并行度收益；建立覆盖乒乓双缓冲、64B 行缓存跨边界重填与写合并的解析代价模型，在跨并行度 $P$、质数维度突发与实物 DDR3 三个层级完成高精度校核；通过分 Bank 同步 BRAM 与原生单 `DSP48E1` 打包突破 200 MHz 主频墙。
3. **片上融合、并行非线性核与双 HP 读通路架构（第四章 4.4）**：针对实板定位出的 57.0% 非线性性能墙，设计 `GEMM → Requant → GELU/Softmax` 片上直连融合通道、8 路并行 Softmax + 乒乓行缓冲、64-bit 总线匹配 4 路向量化 LayerNorm 及 `HP0`/`HP2` 双端口并发读通路，实现 175 MHz 全系统时序收敛。
4. **多代 Zynq-7035B 异构系统集成与实板全链路评估（第五章）**：构建从 `gemm_soc` 到 `vit_soc_v5` 的七代 SoC 演进体系，解决高主频 JTAG 热重配电平转换与 AFI 读队列毛刺问题，在真实 AX7Z035B 硅片上完成三代 PL+DDR3 0-LSB 实测（1.231 → 7.363 FPS）及 ARM Cortex-A9 裸机 12 层端到端推理闭环与精细耗时拆解。

### 1.4 论文组织结构

本文共分为六章：第一章阐述研究背景、国内外现状、开源基线审计与主要研究内容；第二章介绍 Vision Transformer 数学模型、Zynq-7035B 异构平台硬件约束与量化/Roofline 理论基础；第三章展开 ViT 推理瓶颈分析、消除二次量化的纯移位 PTQ 方法与全量 ImageNet-1k 实证；第四章建立带宽/突发感知解析代价模型并详细阐述高主频 GEMM、片上融合与并行非线性硬件微架构；第五章给出七代 SoC 系统集成、AX7Z035B 实物硅片多代对比与 ARM 裸机 12 层端到端实测分析；第六章总结全文工作、客观剖析现有系统局限并展望后续优化方向。

---

## 第二章 Vision Transformer 基础与嵌入式 FPGA 异构平台约束

### 2.1 Vision Transformer 与 DeiT-Tiny 网络结构与数学表达

标准 Vision Transformer 将二维图像识别转化为一维令牌序列的全局建模问题。以本文目标模型 **DeiT-Tiny**（输入 $I \in \mathbb{R}^{3 \times 224 \times 224}$，分块 $16 \times 16$）为例，其前向计算包含图像块嵌入、12 层串联 Transformer 编码器块与分类头三大部分：

1. **Patch Embedding 与位置编码**：将输入图像无重叠切分为 $N_p = (224/16)^2 = 196$ 个展平向量 $x_p \in \mathbb{R}^{196 \times 768}$，经线性投影 $W_{\text{patch}} \in \mathbb{R}^{768 \times 192}$ 与偏置 $b_{\text{patch}}$ 映射至嵌入维度 $D=192$，在序列首部拼接可学习分类令牌 $x_{\text{cls}} \in \mathbb{R}^{1 \times 192}$ 并叠加位置编码 $E_{\text{pos}} \in \mathbb{R}^{197 \times 192}$，得到长度 $T=197$ 的初始令牌矩阵 $Z_0 \in \mathbb{R}^{197 \times 192}$。
2. **Pre-Norm Transformer 编码器块（共 $L=12$ 层）**：第 $l$ 层依次执行多头自注意力（MSA）子层与前馈网络（FFN/MLP）子层，并均采用前置层归一化（LayerNorm）与残差连接：
   $$Z_l' = Z_{l-1} + \text{MSA}\big(\text{LN}_1(Z_{l-1})\big), \qquad Z_l = Z_l' + \text{MLP}\big(\text{LN}_2(Z_l')\big)$$
   其中：
   - **层归一化（LayerNorm）**：沿每个令牌的通道维 $D=192$ 独立计算均值 $\mu$ 与方差 $\sigma^2$，执行归一化及可学习仿射变换 $\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$（全网共 $12 \times 2 + 1 = 25$ 次）。
   - **多头自注意力（MSA，$H=3, d_h=64$）**：经联合线性投影 $W_{\text{qkv}} \in \mathbb{R}^{192 \times 576}$ 生成 $Q, K, V$ 并切分为 3 个注意力头。单头注意力计算为
     $$\text{head}_h = \text{Softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_h}}\right) V_h, \quad Q_h, K_h, V_h \in \mathbb{R}^{197 \times 64}$$
     各头输出拼接后经输出投影 $W_{\text{proj}} \in \mathbb{R}^{192 \times 192}$ 映射回 $D$ 维。
   - **前馈网络（MLP，扩展比 $4$）**：由升维全连接 `FC1`（$192 \to 768$）、非线性激活函数 $\text{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\big[1 + \text{erf}(x/\sqrt{2})\big]$ 与降维全连接 `FC2`（$768 \to 192$）组成。
3. **最终归一化与分类头**：对第 12 层输出执行最终 LayerNorm 后提取首行 `[CLS]` 令牌 $z_{\text{cls}} \in \mathbb{R}^{1 \times 192}$，经线性分类头 $W_{\text{head}} \in \mathbb{R}^{192 \times 1000}$ 输出 1,000 维分类对数几率（Logits）。

### 2.2 Xilinx Zynq-7035B 异构硬件架构与 AXI4 存储层次

本课题采用的硬件平台为 **ALINX AX7Z035B V2.0** 开发板，核心芯片经实物核验为工业级 **Xilinx XC7Z035-2FFG676I**（Vivado 对应标准 1.0 V `-2` 速度等级器件 `xc7z035ffg676-2`）。该芯片采用单硅片 PS（Processing System）+ PL（Programmable Logic）紧耦合异构架构，关键资源与存储层次特征如表 2-1 所示。

**表 2-1 Xilinx XC7Z035-2FFG676I（ALINX AX7Z035B V2.0）核心片上资源与存储规格**（口径：Xilinx 官方手册与开发板硬件规格）

| 子系统 / 资源类别 | 硬件规格与容量 | 面向 ViT 加速的关键约束 |
|---|---|---|
| **PS 处理器核心** | 双核 ARM Cortex-A9（最高 666.67 MHz），含 VFPv3/NEON 与 32 KB L1 I/D Cache | 负责权重加载、张量调度、Cache 一致性维护与未卸载后处理 |
| **PS 外部主存** | 2 × Micron `MT41J256M16HA-125`（32-bit, 1 GB DDR3, 533.33 MHz） | 理论峰值带宽 ~4.27 GB/s，实际多端口共享仲裁与行切换下有效带宽受限 |
| **PS–PL 控制接口** | 2 × 32-bit `M_AXI_GP0/1`（AXI4-Lite） | 低带宽寄存器读写（基址 `0x43C00000`/`0x43C10000`） |
| **PS–PL 高性能数据口** | 4 × 64-bit `S_AXI_HP0..3`（AXI4-Full，内建异步 FIFO 缓冲 AFI） | 非 Cache 一致性端口，须由 ARM 显式执行 L1 Flush/Invalidate；支持突发传输与多笔在途事务 |
| **PL 可编程逻辑** | 171,900 Slice LUTs（其中 70,400 LUTRAM）、343,800 Slice FF | 过量使用 LUTRAM 会造成布线拥塞并限制主频，应优先利用硬核 BRAM |
| **PL 片上块存储** | 500 块 BRAM36（等效 1,000 块 RAMB18，总容量 18 Mb ≈ 2.25 MB） | 无法容纳 DeiT-Tiny 全部 5.99 MB 量化权重，必须采用分块访存与片上复用 |
| **PL 算术硬核** | 900 颗 `DSP48E1`（25×18 乘法 + 48-bit 累加，内建 `MREG`/`PREG`） | 原生单原语流水打包可支持 >200 MHz 高主频 INT8 乘加阵列 |

从表 2-1 可以直观看出嵌入式 Zynq-7035B 部署 ViT 的物理硬约束：DeiT-Tiny 打包权重镜像达 **5.99 MB**，加上动态中间激活张量，远超片上 2.25 MB BRAM 总容量，故张量主体必须驻留于 PS 侧 1 GB DDR3，经 64-bit `HP` 端口分块搬运至 PL 片上缓存计算。同时，PS 侧 `HP` 端口不具备硬件 Cache 一致性，裸机驱动必须在 PL 启动前清理输入缓冲 Cache、在 PL 完成后失效输出缓冲 Cache，并在高主频热重配时严控 PS-PL 电平转换与 AFI 读队列清空。

### 2.3 定点量化与 Roofline 性能建模基础

#### 2.3.1 对称均匀定点量化基础

设浮点张量 $X$ 在某量化粒度（如每通道权重或每张量激活）下的绝对值最大值为 $\alpha = \max|X|$，则对称均匀 $b$ 位整数（本文 $b=8$，范围 $[-127, +127]$）的量化与反量化定义为：
$$s = \frac{\alpha}{127}, \qquad Q(X) = \text{clip}\!\left(\text{round}\!\left(\frac{X}{s}\right),\ -127,\ 127\right), \qquad \hat{X} = s \cdot Q(X)$$
对于两个量化后的矩阵 $Q_A \in \mathbb{Z}_8^{M \times K}$ 与 $Q_B \in \mathbb{Z}_8^{K \times N}$，其核心乘加完全在整数域完成：$C_{\text{int32}} = Q_A Q_B$。在 DeiT-Tiny 中最大归约维 $K_{\max} = 768$，累加绝对值上界为 $768 \times 127^2 \approx 1.24 \times 10^7 \ll 2^{31}-1$，因此 32 位有符号累加器 `INT32` 严格无溢出风险。量化失真程度采用信噪比（SQNR）衡量：
$$\text{SQNR (dB)} = 10 \log_{10} \frac{\sum_i x_i^2}{\sum_i (x_i - \hat{x}_i)^2}$$

#### 2.3.2 Roofline 模型与分块算术强度

根据 Williams 等人提出的 Roofline 性能模型，硬件系统可达到的有效算力 $P_{\text{eff}}$（单位：GOPS）同时受限于峰值算力 $P_{\text{peak}} = 2 P f_{\text{clk}}$ 与外部存储有效带宽 $B_{\text{eff}}$：
$$P_{\text{eff}} \le \min\!\big(P_{\text{peak}},\ I \cdot B_{\text{eff}}\big)$$
其中 $I$ 为算术强度（Arithmetic Intensity，单位：OPs/Byte），脊点（Ridge Point）为 $I^* = P_{\text{peak}} / B_{\text{eff}}$。当采用 $(T_M, T_K, T_N)$ 输出驻留分块时，单瓦片总计算量为 $2 T_M T_K T_N$ 次运算，输入装填字节数为 $T_M T_K + T_K T_N$，其理论输入算术强度为：
$$I_{\text{tile}} = \frac{2 T_M T_K T_N}{T_M T_K + T_K T_N} = \frac{2 T_M T_N}{T_M + T_N}$$
可见，**增大 $T_M$ 与 $T_N$ 是提升算术强度、削减片外重复读取流量的根本杠杆**；但受限于片上双缓冲 BRAM 容量以及质数维度 $T=197$ 下的尾块效率与 64B 跨边界开销，必须借助第四章构建的精确解析代价模型而非粗略 Roofline 上界来指导分块与并行度选型。

### 2.4 本章小结

本章系统梳理了 DeiT-Tiny 的网络结构与算子数学定义，明确了目标平台 Xilinx XC7Z035B 的片上逻辑、BRAM、DSP 及非一致性 AXI HP 存储层次约束，并建立了后续章节所需的整数定点量化、SQNR 指标与分块 Roofline 理论基础。

---

## 第三章 ViT 推理瓶颈分析与硬件友好量化方法

### 3.1 DeiT-Tiny 推理计算与访存特征分析

本文选取轻量级 Vision Transformer 代表模型 **DeiT-Tiny**（输入分辨率 $224 \times 224$，分块大小 $P=16$，批大小 $\text{batch}=1$，嵌入维度 $D=192$，编码器层数 $L=12$，注意力头数 $H=3$，单头维度 $d_h=64$，MLP 扩展比 $4$，分类数 $1000$）作为主要研究与部署对象。图像经 Patch Embedding 切分为 $14 \times 14 = 196$ 个视觉块，拼接 1 个类别标记（`[CLS]` token）后形成长度为 **$T=197$** 的令牌序列。

对 DeiT-Tiny 单帧前向推理的全部线性与注意力矩阵乘（GEMM）算子进行维度拆解，共计 **8 类、122 次** GEMM 调用（1 次 Patch Embedding + 12 层 × 10 次块内 GEMM + 1 次分类头），累计计算量 **$1.2537\ \text{GMACs}$（$2.5074\ \text{GOPS}$）**；同时包含 **73 次**非线性算子调用（25 次 LayerNorm、36 次 Softmax、12 次 GELU），涉及 $3,718,620$ 个元素与 $14,381$ 行归约操作。全模型 GEMM 工作负载分布如表 3-1 所示（数据源：`vit_z7035/deit_tiny_spec.py` 与 `mypaper/GEMM_TILED_M2.md`，已修正早期文档 110→122 计数笔误）。

**表 3-1 DeiT-Tiny（224×224, batch=1）全模型 GEMM 算子维度与工作负载分布**（口径：解析统计与 Python 参考校验）

| 算子类别 | 矩阵形状 $M \times K \times N$ | 单帧调用次数 | 总计算量 (MMACs) | 算力占比 | $16\times16\times16$ 分块输入读量 (MB) | 形态与访存特征 |
|---|---|---:|---:|---:|---:|---|
| `patch_embed` | $196 \times 768 \times 192$ | 1 | 28.90 | 2.31% | 3.55 | 宽 $K$ 归约，高权重复用 |
| `attn_qkv` | $197 \times 192 \times 576$ | 12 | 261.44 | 20.85% | 32.04 | 宽 $N$ 投影，质数行 $M=197$ |
| `attn_qk` | $197 \times 64 \times 197$ | 36 | 89.42 | 7.13% | 11.25 | 动态激活乘激活，双质数维 $M=N=197$ |
| `attn_av` | $197 \times 197 \times 64$ | 36 | 89.42 | 7.13% | 10.96 | 动态激活乘激活，质数归约维 $K=197$ |
| `attn_proj` | $197 \times 192 \times 192$ | 12 | 87.15 | 6.95% | 10.68 | 方阵投影，质数行 $M=197$ |
| `mlp_fc1` | $197 \times 192 \times 768$ | 12 | 348.59 | 27.80% | 42.71 | 算力最大层，后接 GELU |
| `mlp_fc2` | $197 \times 768 \times 192$ | 12 | 348.59 | 27.80% | 42.71 | 算力最大层，宽 $K$ 归约 |
| `cls_head` | $1 \times 192 \times 1000$ | 1 | 0.19 | 0.02% | 0.19 | 矩阵—向量乘（GEMV），极低算术强度 |
| **合计** | — | **122** | **1,253.70（1.254 GMACs）** | **100.00%** | **154.10** | MLP 占 55.6%，Attention 占 42.1% |

由表 3-1 可提炼出面向嵌入式 FPGA 的三项结构性挑战：
1. **质数维度泛在性**：$T=197$ 同时出现在 $M$（所有块内层）、$K$（`attn_av`）和 $N$（`attn_qk`）三个维度，传统按 16/32/64 整倍静态展开的硬件内核要么引入最高达 $29.9\%$ 的零填充冗余（如补齐至 256），要么退化为低效非对齐单拍读写。
2. **形态高度异构**：从计算密集的 `mlp_fc1/fc2`（单次 $29.05\ \text{MMACs}$）到极端带宽受限的 `cls_head`（$M=1$，算术强度 $< 1\ \text{MAC/B}$），再到需要片上动态激活相乘的 `attn_qk/av`，要求硬件分块尺寸支持运行时灵活重配。
3. **非线性算子与中间张量流量耦合**：36 次 `QK^T → Softmax`（$1,397,124$ 元素）与 12 次 `FC1 → GELU`（$1,815,552$ 元素）紧邻矩阵乘输出。若不实施片上融合，中间张量须以 `INT32`（4 B）写回片外 DDR、经软件缩放为 `Q7.8`（2 B）后再读入 SFU，仅此两类连接就会产生高达 **$19.28\ \text{MB}$**（按严格 `2B+2B` 往返口径为 **$12.85\ \text{MB}$**）的冗余片外 DDR 流量。

### 3.2 官方权重实测激活分布与定点位宽定标

采用官方预训练权重 `timm/deit_tiny_patch16_224.fb_in1k`（转换为纯 NumPy 格式 `deit_tiny_fb_in1k.npz`，152 个张量），经精确 `erf` 形式的 GELU 对齐后，独立 PyTorch 前向参考与纯 NumPy 参考在归一化输入上的最大绝对误差为 $3.325 \times 10^{-6}$（余弦相似度 $1.00000000$，SQNR $120.31\ \text{dB}$，Top-1 完全一致）。

对全部 12 层三类非线性算子入口的实测激活动态范围进行统计（4 组归一化视觉输入），结果如表 3-2 所示。

**表 3-2 DeiT-Tiny 官方权重全 12 层非线性入口动态范围与定点格式定标**（口径：Python 软件实测统计）

| 非线性入口 | 实测最小值 | 实测最大值 | 绝对值上限（单帧峰值） | 99.9% 分位绝对值 | 硬件定点表示 | 覆盖范围与余量 |
|---|---:|---:|---:|---:|---|---|
| `layernorm_in` | $-8.2886$ | $+19.0874$ | $19.0874$ | $6.0036$ | 有符号 `Q7.8` (`int16`) | $[-128, +127.996]$（$>6.7\times$） |
| `softmax_in` | $-24.8558$ | $+21.0213$ | $24.8558$（$25.9874$） | $16.6766$ | 有符号 `Q7.8` (`int16`) | $[-128, +127.996]$（$>4.9\times$） |
| `gelu_in` | $-11.7920$ | $+9.9171$ | $11.7920$ | $6.1549$ | 有符号 `Q7.8` (`int16`) | $[-128, +127.996]$（$>10.8\times$） |
| `softmax_out` | $0.0000$ | $1.0000$ | $1.0000$ | — | 无符号 `UQ0.15` (`uint16`) | $[0.0, 1.0]$（$32768 \equiv 1.0$） |

表 3-2 证实：采用 16 位有符号 `Q7.8` 作为三类非线性算子的统一输入及 LayerNorm/GELU 输出格式，可对真实权重 12 层激活保留约 **5× 以上**动态范围余量，避免饱和截断；Softmax 输出采用无符号 `UQ0.15` 可无损刻画 $[0, 1]$ 概率区间并直接兼容 64-bit AXI 总线的 4 元素/拍打包传输。

### 3.3 二次量化误差成因与消除二次量化的真双区间纯移位 PTQ

#### 3.3.1 朴素双区间量化的退化现象与二次量化机理

ViT 中 Post-Softmax 注意力概率高度集中于靠近 0 的稀疏区，同时在少数关键令牌处存在接近 1 的高幅峰值；Post-GELU 激活则呈强不对称分布（负半轴被压缩在 $[-0.17, 0]$ 内，正半轴延伸至 $+10$ 左右）。常规对称均匀 INT8 量化在单一缩放因子 $s = \alpha_{\max}/127$ 下会导致大量低幅概率和负半轴激活被量化为零。

然而，在全量 50,000 张 ImageNet-1k 实测中（详见 3.5 节），前期实现的朴素双区间方案 `twin_int8`（固定阈值 $t = \alpha_{\max}/8$，反量化回浮点后再送入通用矩阵乘）尽管将单样本 Post-Softmax 局部 SQNR 由 $26.02\ \text{dB}$ 提升至 $41.24\ \text{dB}$，其端到端 Top-1 准确率（$71.71\%$）却反而低于对称均匀量化 `uniform_int8`（$71.84\%$，低 $-0.13\%$）。

局部 MSE 诊断揭示了这一反常现象背后的**二次量化（Double-Quantization）机理**：
- 朴素双区间路径先用细粒度步长 $s_{\text{low}} = t/127$ 对低值区间 $[0, t]$ 执行量化并反量化为浮点张量 $\hat{P}$，但随后将 $\hat{P}$ 送入下游 `A@V` 矩阵乘时，通用量化器再次按全局最大值 $\alpha_{\max}$ 以粗步长 $s_{\text{high}} = \alpha_{\max}/127$ 对整张量重新量化；
- 当切分点取 $k=1$（即 $t = \alpha_{\max}/2$）时，细区间中的奇数整数码 $q_{\text{low}} = 2m+1$ 反量化后的数值恰好落在粗网格的半整数舍入边界 $(m + 0.5) \cdot s_{\text{high}}$ 上，引起剧烈舍入翻转，实测导致 Block-0 `A@V` 输出 MSE 恶化 **$3.1\times$**（由 $k=0$ 的 $5.05 \times 10^{-4}$ 飙升至 $1.55 \times 10^{-3}$），使全部 12 层校准均单调退化回 $k=0$。

#### 3.3.2 真双子矩阵纯移位 PTQ 方法

为彻底消除二次量化并消除硬件缩放除法，本文提出**真双区间纯移位 PTQ（Power-of-Two True Twin-Submatrix PTQ, `p2twin_int8`）**：
1. **Post-Softmax 纯移位双子矩阵拆分**：对第 $l$ 层注意力概率矩阵 $P \in [0, \alpha_{\max}]^{T \times T}$，定义硬件纯移位分割阈值
   $$t_l = \frac{\alpha_{\max}}{2^{k_l}}, \quad k_l \in \{0, 1, 2, 3, 4, 5\}$$
   将 $P$ 无交拆分为低值稀疏子矩阵 $P_{\text{low}} = P \odot \mathbb{I}(P \le t_l)$ 与高值主峰子矩阵 $P_{\text{high}} = P \odot \mathbb{I}(P > t_l)$，分别按独立步长 $s_{\text{low}} = t_l / 127 = s_{\text{high}} / 2^{k_l}$ 与 $s_{\text{high}} = \alpha_{\max} / 127$ 直接量化为两个独立 INT8 矩阵 $Q_{\text{low}}, Q_{\text{high}}$。下游 `A@V` 直接在整数域执行两次矩阵乘并在累加端通过一次纯右移合成：
   $$\widehat{P V} = s_{\text{high}} \cdot s_V \cdot \left( Q_{\text{high}} Q_V + \frac{Q_{\text{low}} Q_V}{2^{k_l}} \right)$$
   该形式完全消除了中间浮点反量化与二次重采样，且两区间比例严格为 $2^{-k_l}$，硬件仅需右移 $k_l$ 位，零乘法器开销。
2. **Post-GELU 符号位双子矩阵拆分**：利用 GELU 负半轴有界特征，直接依据符号位将激活拆分为非负子矩阵 $X_+$（步长 $s_+ = \alpha_+ / 127$）与负半轴子矩阵 $X_-$（步长 $s_- = \alpha_- / 127$），分别与 `FC2` 权重 $Q_W$ 执行 INT8 矩阵乘后按各自通道比例因子线性合成。
3. **无标签逐层纯移位校准**：仅利用 128 张无标签图像，逐层在候选集 $k \in \{0,1,2,3,4,5\}$ 上搜索最小化三头平均 `A@V` 输出 MSE 的最优移位 $k_l^*$：
   $$k_l^* = \arg\min_{k \in \{0..5\}} \frac{1}{3} \sum_{h=0}^{2} \left\| \widehat{P_{l,h}^{(k)} V_{l,h}} - P_{l,h}^{\text{FP32}} V_{l,h}^{\text{FP32}} \right\|_F^2$$

逐层校准结果如表 3-3 所示。消除二次量化后，全部 12 层的最优 $k_l^*$ 均显著优于均匀量化（$k=0$），Attention 输出 MSE 降低 **$13.4\times$–$157.8\times$**，所得 12 层纯移位向量为 **`4,4,3,3,3,4,4,4,4,4,4,4`**（硬件仅需支持 `>>3` 与 `>>4` 两种移位）。

**表 3-3 消除二次量化后的逐层纯移位校准 MSE 降幅**（口径：128 张无标签样本 Python 软件校准，`PHASE_B1_ABLATION.md`）

| Block 序号 $l$ | $k=0$ (Uniform) MSE | 最优移位 $k_l^*$ | 最优 $k_l^*$ MSE | MSE 降幅 |
|---:|---:|---:|---:|---:|
| 0 | $5.05 \times 10^{-4}$ | **4** | $2.19 \times 10^{-5}$ | **23.1×** |
| 1 | $5.18 \times 10^{-4}$ | **4** | $1.43 \times 10^{-5}$ | **36.2×** |
| 2 | $1.69 \times 10^{-4}$ | **3** | $1.26 \times 10^{-5}$ | **13.4×** |
| 3 | $1.83 \times 10^{-4}$ | **3** | $7.19 \times 10^{-6}$ | **25.5×** |
| 4 | $1.95 \times 10^{-4}$ | **3** | $5.35 \times 10^{-6}$ | **36.4×** |
| 5 | $9.27 \times 10^{-4}$ | **4** | $9.71 \times 10^{-6}$ | **95.5×** |
| 6 | $9.95 \times 10^{-4}$ | **4** | $1.08 \times 10^{-5}$ | **92.1×** |
| 7 | $1.15 \times 10^{-3}$ | **4** | $1.05 \times 10^{-5}$ | **109.5×** |
| 8 | $1.45 \times 10^{-3}$ | **4** | $9.22 \times 10^{-6}$ | **157.3×** |
| 9 | $9.80 \times 10^{-4}$ | **4** | $6.21 \times 10^{-6}$ | **157.8×** |
| 10 | $6.00 \times 10^{-4}$ | **4** | $5.24 \times 10^{-6}$ | **114.5×** |
| 11 | $1.95 \times 10^{-4}$ | **4** | $5.55 \times 10^{-6}$ | **35.1×** |

### 3.4 0-LSB 全整数定点非线性算子（SFU）数学推导

为消除 FPGA 上昂贵的浮点 IP 核开销并保证软件仿真与 RTL 硬件的逐位一致性（0-LSB），本文设计了面向 `GELU`、`Softmax` 与 `LayerNorm` 的全整数定点近似算法（参考实现：`vit_z7035/sfu_fixed.py`）：

1. **GELU（0-DSP 分段线性残差查表）**：利用恒等式 $\text{GELU}(x) = \max(x, 0) - r(|x|)$，其中偶对称残差函数 $r(u) = \frac{1}{2} u\,\text{erfc}(u/\sqrt{2})$ 在 $u \ge 4.0$（即 `Q7.8` 整数 $|x_q| \ge 1024$）时严格衰减至 $< 10^{-4}$ 并归零。对 $[0, 4.0)$ 均匀划分 64 段，以高 6 位索引基值与斜率表（`Q0.12`），低 4 位线性插值后舍入回 `Q7.8`，全程无需 DSP 乘法器。
2. **Softmax（$\ln 2$ 范围压缩 + 256 项 ROM + 定点恢复除法）**：对行输入 $x_i$（`Q7.8`，任意行长 $1 \le L \le 256$），先求行最大值 $x_{\max}$，令非负差值 $d_i = x_{\max} - x_i \ge 0$。通过定点常数乘 $z_i = \lfloor (d_i \cdot 378193) / 2^{18} \rfloor$ 实现 $\log_2 e$ 变换（$378193 \approx 2^{18}/\ln 2$），将 $z_i$ 拆分为高 10 位整数移位量 $k_i = z_i \gg 8$ 与低 8 位小数索引 $f_i = z_i \ \& \ \text{0xFF}$，查 256 项 `UQ0.16` 指数表 $T[f_i] = \text{round}(65535 \cdot 2^{-f_i/256})$ 后右移 $k_i$ 位得到 $e_i$；累加行和 $S = \sum_i e_i$，经无符号恢复除法求倒数 $\text{inv} = \lfloor 2^{31} / S \rfloor$，最终输出 $y_i = \min\big(32768, (e_i \cdot \text{inv} + 32768) \gg 16\big) \in \text{UQ0.15}$。
3. **LayerNorm（精确整数方差开方与仿射变换）**：对行长 $D$（DeiT-Tiny 中 $D=192$），采用符号—幅值向零截断整数除法计算均值 $\mu_{Q12} = \text{sdiv\_trunc}((\sum x_i) \ll 4, D)$；计算有符号中心差 $d_i^{Q10}$ 并累加平方和 $\sum (d_i^{Q10})^2$；经 48 位恢复除法求方差并叠加防零除常量 $\epsilon = 256 / 2^{28} \approx 9.54 \times 10^{-7}$；经 24 步整数开方 `isqrt` 得标准差 $\sigma_{Q14}$ 及倒数 $\text{inv\_std}_{Q14} = \lfloor 2^{28}/\sigma_{Q14} \rfloor$；最终完成带舍入与饱和保护的归一化与 $\gamma/\beta$ 仿射输出（`Q7.8`）。

在官方真实权重样本输入下（`SFU_AND_VIT_SOC.md`），定点硬件 SFU 相对浮点非线性分别达到 **LayerNorm 51.39 dB**、**Softmax 41.14 dB**、**GELU 36.44 dB** 的局部 SQNR，且经 XSim 与全 65,536 项穷举检验，Python 黄金模型与 Verilog RTL 保持严格 **0-LSB 位级一致**。

### 3.5 全量 ImageNet-1k（50,000 张）精度实证与跨集无重叠校准验证

使用官方权重 `timm/deit_tiny_patch16_224.fb_in1k` 与标准预处理（`crop_pct=0.875`，`Resize(256, BICUBIC)` + `CenterCrop(224)`），在完整 **50,000 张 ImageNet-1k 验证集**（1,000 类）上对 8 种配置执行统一评测，并构造 **A → B → C → D 四组严格控制变量消融**（全部采用 0-LSB 硬件 SFU），同时列出严格剔除 128 张校准图后的 **49,872 张留出集**结果。结果汇总于表 3-4 与表 3-5（数据源：`vit_z7035/imagenet_eval_50k.json`、`PHASE_B1_ABLATION.md`、`PHASE_B7_ARM_E2E_AND_CALIB.md`）。

**表 3-4 DeiT-Tiny 全量 ImageNet-1k（50,000 张）与留出集（49,872 张）8 模式精度对比**（口径：Python 软件端到端精确 INT8×INT8→INT32 + 0-LSB 硬件 SFU 模型）

| 推理模式 | 组别 | 全量 50,000 Top-1 / Top-5（正确数） | 50k $\Delta$T1 / $\Delta$T5 | 严格 49,872 Top-1 / Top-5 | 49,872 $\Delta$T1 / $\Delta$T5 |
|---|---|---|---|---|---|
| `fp32`（浮点基线） | — | **72.14%** (36,069) / **91.13%** (45,564) | +0.00% / +0.00% | **72.15%** / **91.13%** | +0.00% / +0.00% |
| `uniform_int8`（浮点非线性） | — | 71.84% (35,921) / 90.88% (45,441) | -0.30% / -0.25% | 71.86% / 90.89% | -0.29% / -0.24% |
| `uniform_int8_hw_sfu`（0-LSB SFU） | — | 71.89% (35,943) / 90.87% (45,435) | -0.25% / -0.26% | 71.90% / 90.87% | -0.25% / -0.26% |
| `twin_int8`（朴素反量化，浮点非线性） | — | 71.71% (35,854) / 90.85% (45,423) | -0.43% / -0.28% | 71.72% / 90.85% | -0.43% / -0.28% |
| `twin_int8_hw_sfu`（朴素 `A@V` + 朴素 `GELU`） | **A** | 71.66% (35,829) / 90.87% (45,435) | -0.48% / -0.26% | 71.66% / 90.87% | -0.49% / -0.26% |
| `b1_attn_only_hw_sfu`（真 `A@V` $k=3$ + 朴素 `GELU`） | **B** | 71.93% (35,963) / 90.98% (45,488) | -0.21% / -0.15% | 71.93% / 90.98% | -0.22% / -0.15% |
| `p2twin_k3_hw_sfu`（真 `A@V` $k=3$ + 真 `GELU`） | **C** | 72.04% (36,018) / **91.08%** (45,541) | -0.10% / **-0.05%** | 72.05% / **91.09%** | -0.10% / **-0.05%** |
| **`p2twin_int8_hw_sfu`（真 `A@V` 校准 $k$ + 真 `GELU`）** | **D** | **72.08%** (36,038) / 91.07% (45,536) | **-0.06%** / -0.06% | **72.08%** / 91.08% | **-0.07%** / -0.05% |

**表 3-5 A → B → C → D 控制变量逐项因果增量拆解**（统一 0-LSB 硬件 SFU）

| 增量步骤 | 单项变量改动 | 50k $\Delta$Top-1（净增样本） | 净增占比 | 50k $\Delta$Top-5 | 49,872 $\Delta$Top-1 |
|---|---|---:|---:|---:|---:|
| **B − A** | 仅将 `Attention A@V` ($k=3$) 切为真双区间 | **+0.268% (+134)** | **64.1%** | +0.106% | +0.271% (+135) |
| **C − B** | 再将 `GELU → FC2` 切为真双区间 | **+0.110% (+55)** | **26.3%** | +0.106% | +0.116% (+58) |
| **D − C** | 再将固定 $k=3$ 换为逐层校准移位 $k_l^*$ | **+0.040% (+20)** | **9.6%** | -0.010% | +0.034% (+17) |
| **D − A** | 总计增量 | **+0.418% (+209)** | **100.0%** | +0.202% | +0.421% (+210) |

**独立训练样本零重叠校准复核（阶段 B7）**：为彻底消除校准样本来自验证集子集的审稿疑虑，本文另从独立 ImageNet 训练子集（fast.ai Imagenette 原尺寸 `train` 目录，限定标准 `n########_*.JPEG` 命名且仅使用图像不传入标签）中按文件名 SHA-256 确定性预选并筛查去重，剔除 1 张与 `ILSVRC2012_val_00032988.JPEG` 解码像素一致的样本（`n02979186_11699.JPEG`），最终锁定 128 张与全部 50,000 张验证集**文件 SHA-256 与解码 RGB 像素 SHA-256 交集均为 0** 的独立训练样本（清单 `vit_z7035/p2_calib_train128_manifest.json`）。两次独立运行逐层校准均得出完全一致的移位向量 **`4,4,3,3,3,4,4,4,4,4,4,4`**，与前期 128 张验证子集结果逐层吻合（同时如实记录：该样本集仅覆盖 Imagenette 10 类，且第 2 层 $k=3$ 与 $k=4$ 的 MSE 分别为 $1.307 \times 10^{-5}$ 与 $1.310 \times 10^{-5}$，差距甚微）。

> **本章核心结论**：① 0-LSB 全整数硬件 SFU 相对浮点非线性几乎完全无损（`uniform_int8_hw_sfu` 71.89% 较 `uniform_int8` 71.84% 反微升 +0.05%）；② 消除 `A@V` 与 `GELU→FC2` 的二次量化分别贡献了总精度恢复的 64.1% 与 26.3%，叠加逐层纯移位校准后，最终 `p2twin_int8_hw_sfu` 相对 FP32 仅下降 **-0.06% Top-1**（50,000 张中净少 31 张）。

---

## 第四章 带宽感知分块代价模型与可重构异构加速硬件架构

### 4.1 存储约束三路消融与统一综合口径对比（阶段 M1–M2）

#### 4.1.1 缓存复用与计算并行度的定量分离（M1）

为澄清片上缓存复用、总线打包与 MAC 并行度在受限带宽下的各自贡献，在统一的行为存储模型（`operand_memory_model`）与相同总读字节下，构建了无缓存串行核（`matmul_serial_wait`，1 MAC）、同缓存同打包单 MAC 核（`matmul_serial_cached`，1 MAC）与第三方开源 HLS 基线（`hg_top`，HG-PIPE 4 MAC，MIT 许可）的三路消融实验，结果见表 4-1（数据源：`ABLATION_MEMORY.md`）。

**表 4-1 存储约束下的三路消融周期对比**（口径：Vivado XSim 2025.2 行为仿真，`xc7z035fbg676-2`）

| 形状 $M\times K\times N$ | 带宽 BW (B/clk) | 额外延迟 | 无缓存串行 | 同缓存单 MAC | HG-PIPE 四路 | 缓存+打包收益 | 并行度增量（4 vs 1） | 读字节 (`serial/cached/hg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $4\times 8\times 4$ | 1 | 1 | 912 | 188 | 138 | 4.85× | 1.36× | 256 / 64 / 64 |
| $4\times 8\times 4$ | 2 | 1 | 912 | 164 | 107 | 5.56× | 1.53× | 256 / 64 / 64 |
| $4\times 8\times 4$ | 4 | 1 | 912 | 156 | 99 | 5.85× | 1.58× | 256 / 64 / 64 |
| $4\times 8\times 4$ | 2 | 3 | 1,424 | 196 | 153 | **7.27×** | **1.28×** | 256 / 64 / 64 |
| $8\times 16\times 8$ | 2 | 1 | 7,232 | 1,140 | 493 | 6.34× | 2.31× | 2,048 / 256 / 256 |

表 4-1 表明：在受限存储条件下，**片上缓存复用与数据打包贡献了 4.85×–7.27× 的主导加速**；而将计算并行度提高 4× 在小尺寸高延迟场景下仅带来 1.28×–1.58× 增量（8×16×8 上为 2.31×），远低于理想 4×。这从根源上确立了本文“**以存储复用与双缓冲隐藏为核心，按 Roofline 拐点匹配并行度**”的架构原则。

#### 4.1.2 HLS 估计 vs Vivado 统一 OOC 综合口径核实（M2）

文献对比中常出现混用 Vitis HLS 预估资源与 Vivado RTL 综合资源的口径偏差。本文在同一脚本（`synth_ablation_baselines.tcl` 与 `synth_gemm_tiled.tcl`，`synth_design -mode out_of_context`）下对各基线及自研任意维分块核心 `gemm_tiled_core` 执行统一综合，结果如表 4-2 所示（数据源：`GEMM_TILED_M2.md`）。

**表 4-2 统一 Vivado OOC 综合资源对比（消除 HLS 估计口径偏差）**（口径：Vivado 2025.2 OOC 综合，`xc7z035fbg676-2`）

| 模块 | 配置与功能边界 | Slice LUTs | LUTMem | Slice FF | BRAM36 | DSP48E1 | 口径备注 |
|---|---|---:|---:|---:|---:|---:|---|
| `matmul_serial_wait` | 1 MAC，无缓存，任意维 | 319 | 0 | 356 | 0 | 0 | 乘法映射逻辑 |
| `matmul_serial_cached` | 1 MAC，全缓存 (`4×8×4` / `8×16×8`) | 856 / 2,138 | 0 | 868 / 2,409 | 0 | 0 | FF 缓存消融对照 |
| `hg_top` (HG-PIPE) | 4 MAC，编译期固定 `4×8×4` | 481 | 146 | 284 | 0.5 | 4 | **HLS 原估计 1,360 LUT / 779 FF（偏高 2.83×）** |
| `hg_top` (HG-PIPE) | 4 MAC，编译期固定 `8×16×8` | 544 | 146 | 314 | 0.5 | 4 | **HLS 原估计 1,431 LUT / 809 FF（偏高 2.63×）** |
| **`gemm_tiled_core`** | **8 MAC，运行时任意维+尾块+跨 $K$ (`16³`)** | **2,038** | **688** | **1,012** | **0** | **9** | 100 MHz `WNS=+3.591 ns`（1.19% LUT / 1.00% DSP） |

实验证实 Vitis HLS 对 `hg_top` 的 LUT 估算比 Vivado 实际综合偏高 **2.63×–2.83×**，后续本文全部资源对比均严格采用 Vivado 布局布线或统一 OOC 口径。同时，单字节停等读的 `gemm_tiled_core` 在 DeiT-Tiny 真实算子（`197×64×197`、`197×197×64`、`1×192×1000`）上 **69.5%–95.5%** 的周期耗费在操作数装填，直接驱动了 4.2 节宽总线双缓冲与解析代价模型的提出。

### 4.2 带宽与突发感知解析代价模型与 Roofline/Pareto 分析

#### 4.2.1 乒乓双缓冲与 AXI4 突发解析代价模型

针对输出驻留（Output-Stationary）分块数据流，设矩阵尺寸为 $(M, K, N)$，运行时配置瓦片为 $(T_M, T_K, T_N)$，MAC 并行度为 $P$，则沿三维切分后的瓦片数为 $N_m = \lceil M/T_M \rceil$、$N_n = \lceil N/T_N \rceil$、$N_k = \lceil K/T_K \rceil$。对每个 $(m_t, n_t, k_t)$ 瓦片，其有效尺寸为 $(m_e, k_e, n_e)$：

1. **片外读流量与 64B 突发事务建模**：当外部接口升级为 64-bit AXI4 突发（`ARLEN=7`，每条缓存行 64 B）时，由于质数维度导致行首地址非 64B 对齐，模型显式追踪每行起止字节所在的 64B 缓存行标签，精确计算有效缓存未命中次数 $N_{\text{AR}}$ 与写合并事务数 $N_{\text{AW}}$。
2. **瓦片级装填、计算与排空周期**：
   - 装填周期 $T_{\text{load}}(m_e, k_e, n_e)$：包含 $A$ 块（$m_e \times k_e$）与 $B$ 块（$k_e \times n_e$）的突发读延迟与拍数；
   - 计算周期 $T_{\text{comp}}(m_e, k_e, n_e) = m_e \cdot k_e \cdot \lceil n_e / P \rceil + L_{\text{pipe}}$；
   - 排空周期 $T_{\text{drain}}(m_e, n_e)$：在每个 $(m_t, n_t)$ 的最后一个 $k_t$ 瓦片完成后，将 $m_e \times n_e$ 个 `INT32` 累加结果经写合并（或片上融合 SFU）写回 DDR。
3. **乒乓双缓冲重叠闭合方程**：独立 Load FSM 与 Compute+Drain FSM 通过双 Bank 握手形成两级流水，第 $j$ 个瓦片的装填与第 $j-1$ 个瓦片的计算/排空并行执行，总周期为：
   $$T_{\text{total}} = T_{\text{load}}^{(0)} + \sum_{j=1}^{J-1} \max\!\big(T_{\text{load}}^{(j)},\ T_{\text{exec}}^{(j-1)}\big) + T_{\text{exec}}^{(J-1)}$$
   其中 $T_{\text{exec}}^{(j)} = T_{\text{comp}}^{(j)} + \mathbb{I}(k_t = N_k - 1)\cdot T_{\text{drain}}^{(j)}$。

#### 4.2.2 三级误差验证（行为仿真 → 质数突发 → 实物 DDR3）

所建代价模型（`vit_z7035/cost_model.py`）在三个逐级逼近真实物理系统的层级上完成了严格校核：

1. **层级一：跨并行度 $P \in \{8, 16, 32, 64\}$ 行为仿真校核（`PARETO_SCALING_A.md`）**。在 DeiT-Tiny `attn_qk (197×64×197)` 与 `attn_av (197×197×64)` 上执行 $4 \times 2 \times 2 = 16$ 组 XSim 仿真（`BW ∈ {2, 4} B/clk, LAT=4`），全部 16 组均 0-LSB 通过，**平均相对误差仅 0.02%，最大误差 0.13%**（部分关键点见表 4-3）。实验在周期精确 RTL 仿真中直接观测到 Roofline 拐点：$P=64$、$\text{attn\_av}$ 在 $\text{BW}=4$ 时 `load(32,335) < comp(41,567)` 处于计算受限区；而在 $\text{BW}=2$ 时 `load(64,167) > comp(41,567)`，总周期由 56,571 跳升至 70,933（+25.4%），进入存储带宽受限区。

**表 4-3 跨并行度 $P \in \{8,16,32,64\}$ 解析代价模型 vs XSim 实测误差抽样与汇总**（口径：XSim 2025.2，`32×32×64`）

| 并行度 $P$ | 算子 | BW / LAT | XSim 实测周期 | 模型预测周期 | 相对误差 | `load` 周期 | `comp` 周期 | 重叠隐藏 `overlap` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | `attn_qk` | 4 / 4 | 374,571 | 374,570 | 0.00% | 35,485 | 334,900 | 34,700 |
| 16 | `attn_qk` | 2 / 4 | 217,441 | 217,394 | 0.02% | 70,424 | 174,148 | 66,024 |
| 32 | `attn_av` | 2 / 4 | 100,424 | 100,411 | 0.01% | 64,187 | 83,134 | 59,557 |
| 64 | `attn_qk` | 2 / 4 | 102,140 | 102,092 | 0.05% | 70,426 | 53,584 | 60,763 |
| 64 | `attn_av` | 4 / 4 | 56,571 | 56,568 | 0.01% | 32,335 | 41,567 | 29,996 |
| **64** | **`attn_av`** | **2 / 4** | **70,933** | **70,838** | **0.13%** | **64,167** | **41,567** | **47,461** |
| **16 组全量汇总** | `qk` + `av` | `{2,4}/4` | — | — | **均值 0.02%（最大 0.13%）** | — | — | — |

2. **层级二：质数维度 $T \in \{197, 257, 577\}$ 零填充跨 64B 突发消融与校核（`PHASE_B1_ABLATION.md`）**。在统一 64-bit AXI4 延迟从模型（`RD_LAT=4, WR_LAT=2, P=64`）下对比四类质数维度处理策略：`no_pad_single`（单拍）、`pad16_burst`、`pad64_burst` 与本文提出的 `zero_pad_burst`（64B 行缓存跨边界无填充突发 + 双 INT32 写合并），结果见表 4-4。

**表 4-4 质数 Token 维度 $T \in \{197, 257, 577\}$ 四路突发消融与突发代价模型校核**（口径：XSim 2025.2 0-LSB 仿真，`P=64`）

| 质数 $T$ | 方案 | 对齐维度 | XSim 总周期 | 模型预测周期 (误差) | `AR_tx` / `AW_tx` (模型误差) | 总 DDR 流量 (B) | 相对 `no_pad_single` | 相对 `pad64_burst` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **197** | `no_pad_single` | 197 | 267,372 | — | 17,504 / 38,809 | 527,560 | 1.00× | — |
| 197 | `pad16_burst` | 208 | 103,481 | 104,895 (1.37%) | 4,464 / 21,632 (0.00%) | 458,752 | 2.58× | 1.32× |
| 197 | `pad64_burst` | 256 | 136,549 | 136,639 (0.07%) | 4,096 / 32,768 (0.00%) | 524,288 | 1.96× | 1.00× |
| **197** | **`zero_pad_burst`** | **197** | **102,928** | **103,925 (0.97%)** | **4,719 / 19,797 (0.00%)** | **460,392** | **2.60×** | **1.33×** |
| **257** | `no_pad_single` | 257 | 452,547 | — | 29,288 / 66,049 | 891,720 | 1.00× | — |
| 257 | `pad64_burst` | 320 | 212,671 | 212,743 (0.03%) | 6,400 / 51,200 (0.00%) | 819,200 | 2.13× | 1.00× |
| **257** | **`zero_pad_burst`** | **257** | **170,109** | **171,060 (0.56%)** | **7,718 / 33,665 (0.00%)** | **763,272 (最低)** | **2.66×** | **1.25×** |
| **577** | `no_pad_single` | 577 | 2,134,987 | — | 134,928 / 332,929 | 4,355,720 | 1.00× | — |
| 577 | `pad64_burst` | 640 | 847,021 | 846,943 (0.01%) | 25,600 / 204,800 (0.00%) | 3,276,800 | 2.52× | 1.00× |
| **577** | **`zero_pad_burst`** | **577** | **764,939** | **764,195 (0.10%)** | **34,473 / 169,345 (0.00%)** | **3,561,032** | **2.79×** | **1.11×** |
| **9 组突发汇总** | — | — | — | **均值误差 0.53%** | **`AR`/`AW` 均为 0.00%** | — | **2.60×–2.79×** | **1.11×–1.33×** |

3. **层级三：AX7Z035B 实物 DDR3 读通道物理校核（`PHASE_B4_BOARD_MEASUREMENT.md`）**。在 150.000 MHz 真实 `HP0 + MT41J256M16` DDR3 平台上，仅标定物理读通道延迟常数 $L_{\text{rd}} = 26\ \text{cycles}$ ($173\ \text{ns}$)，模型预测全 8 类 DeiT-Tiny GEMM `load_cycles` 的**平均相对误差仅为 1.06%**（最大 4.05%）；同时利用写通道单常数拟合误差升至 12.57% 的偏差方向（写密集层慢 14.5%–26.4%），定量定位出早期单拍 `AWLEN=0` 写回反压瓶颈，直接指导了后续 64B 写突发升级。

#### 4.2.3 `P=8/16/32/64` Pareto 面积—性能—流量拐点分析

结合解析模型推演与统一 Vivado OOC 布局布线（`impl_p_sweep.tcl`，100 MHz，`32×32×64`），跨并行度 $P \in \{8, 16, 32, 64\}$ 的面积、时序与效率 Pareto 对比见表 4-5（数据源：`PARETO_SCALING_A.md`）。

**表 4-5 `P ∈ {8, 16, 32, 64}` 统一 Vivado OOC 布局布线 Pareto 对比**（口径：Vivado 2025.2 OOC 布局布线 + 无向量功耗估算 + 模型全网吞吐，`xc7z035fbg676-2`, 100 MHz）

| 并行度 $P$ | Slice LUTs (占比) | LUTRAM | Slice FF | DSP48E1 (占比) | WNS / WHS (ns) | 推导 $F_{\max}$ (MHz) | 估算功耗* (W) | `GOPS@100M` (`BW=4`) | `GOPS/DSP` | `GOPS/kLUT` | `BW=2` 瓶颈区间 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8 | 6,948 (4.04%) | 4,696 | 1,292 | 10 (1.11%) | +0.673 / +0.057 | 107.22 | 0.248 | 1.45 | 0.145 | 0.209 | Compute-Bound (0.19×) |
| 16 | 7,310 (4.25%) | 4,944 | 1,525 | 18 (2.00%) | +0.858 / +0.057 | 109.39 | 0.264 | 2.79 | **0.155** | 0.382 | Compute-Bound (0.39×) |
| 32 | 8,987 (5.23%) | 5,536 | 2,028 | 34 (3.78%) | **+0.860** / +0.052 | **109.41** | 0.301 | 5.15 | 0.151 | 0.573 | Compute-Bound (0.77×) |
| **64** | **11,303 (6.58%)** | **5,536** | **3,058** | **66 (7.33%)** | **+0.716 / +0.052** | **107.71** | **0.391** | **8.82** | 0.134 | **0.781** | **Memory-Bound (1.53×)** |

> \*注：估算功耗为 Vivado `report_power` 无向量估算（不含 PS7）。进一步将瓦片从 `32×32×64` 增至 `64×32×64`（`P=64`）可将 DeiT-Tiny 全网片外 GEMM 读流量从 64.81 MB 压降至 **45.70 MB**（较 `16³` 的 161.76 MB 减少 **3.54×**），在 `BW=2` 受限带宽下仅靠增大复用即可再提速 3.21×。

### 4.3 高主频 BRAM36 重构与原生单 `DSP48E1` 打包（阶段 B2–B3）

早期 `gemm_tiled_wide` 将片上瓦片映射至近万个 LUTRAM（`9,976–10,656`）且含组合长路径，导致主频被锁死在约 103 MHz。本文重构为分 Bank 同步简单双口 BRAM 架构 `gemm_tiled_bram.v`：
1. **分 Bank 纯净 SDP BRAM 映射**：`a_buf` 映射为 64-bit 同步 SDP BRAM；`b_buf` 按子拍切分为独立 64-bit Bank 消除写字节使能多路器；`c_buf` 按计算通道拆分为 $P$ 路独立 32-bit Lane Bank，并在排空口设置行缓存保持 1 元素/拍连续输出。
2. **3 级流水与原生 `DSP48E1` 打包**：建立 `BRAM 同步读 → 操作数寄存器 → DSP MREG → DSP PREG 累加` 三级流水并消除动态地址乘除法；针对阶段 B2 推断出每通道 2 颗 DSP 的冗余现象，阶段 B3 在 `gen_c_lane` 中改为直接例化原语 `DSP48E1`（`MREG=1, PREG=1, AREG=0, BREG=0, CREG=0`），实现严格 **1 DSP48E1 / lane**。

OOC 布局布线对比结果见表 4-6（数据源：`PHASE_B2_BRAM_FMAX.md`、`PHASE_B3_UNIFIED_FUSED_SOC.md`）。

**表 4-6 `gemm_tiled_wide` → `gemm_tiled_bram` (B2) → 原生单 DSP (B3) OOC 布局布线对比**（口径：Vivado 2025.2 OOC 布局布线，`xc7z035ffg676-2`）

| 核心版本与配置 | 目标频率 | Slice LUTs | LUTMem | Slice FF | BRAM Tile | **DSP48E1** | WNS (ns) | 推导 $F_{\max}$ | 理论峰值 | 估算功耗* (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 `gemm_tiled_wide` (`P=64, 64×32×64`) | 100 MHz | 15,791 | 9,976 | 3,795 | 0 | 66 | +0.259 | 102.7 MHz | 12.8 GOPS | 0.393 |
| B2 `gemm_tiled_bram` (`P=64`, 双 DSP) | 200 MHz | 5,284 | 674 | 5,863 | 34 | 130 | +0.243 | 210.2 MHz | 25.6 GOPS | 0.804 |
| **B3 `gemm_tiled_bram` (`P=64`, 单 DSP)** | **200 MHz** | **3,628 (-77.0%)** | **72 (-99.3%)** | **3,247** | **41** | **66 (-49.2%)** | **+0.406** | **217.7 MHz** | **25.6 GOPS** | **0.646** |
| 旧 `gemm_tiled_wide` (`P=128, 32×32×128`) | 100 MHz | 21,763 | 10,656 | 5,160 | 0 | 130 | +0.308 | 103.2 MHz | 25.6 GOPS | 0.547 |
| B2 `gemm_tiled_bram` (`P=128`, 双 DSP) | 200 MHz | 9,641 | 1,362 | 11,204 | 66 | 258 | +0.151 | 206.2 MHz | 51.2 GOPS | 1.531 |
| **B3 `gemm_tiled_bram` (`P=128`, 单 DSP)** | **200 MHz** | **6,318 (-71.0%)** | **72 (-99.3%)** | **5,360** | **81** | **130 (-49.6%)** | **+0.256** | **210.8 MHz** | **51.2 GOPS** | **1.013** |

> 注：表中 B3 行 LUT/LUTMem 括号降幅以同并行度旧 `gemm_tiled_wide` 为基准，DSP 括号降幅以 B2 双 DSP 推断版本为基准（相对旧 `wide` DSP 数持平）。

通过两步重构，在 $P=128$ 下 LUT 降低 **71.0%**、LUTMem 降低 **99.3%**、主频翻倍至 **210.8 MHz**（理论峰值 **51.2 GOPS**），仅消耗 XC7Z035 的 3.68% LUT、14.44% DSP 与 16.20% BRAM。

### 4.4 算子融合、并行非线性与双 HP 读通路架构（阶段 B3–B6）

随着 B5 将 GEMM 升级至 `P=128`（`64×32×128`）并引入多在途 64B 读突发（最多 8 笔在途）与解耦式 64B 写突发（`AWLEN=0..7` + 16 在途 `BRESP`），实板性能分析发现：36 次融合 `QK^T → Softmax`（100.71 ms，32.8%）与 25 次独立 `LayerNorm`（74.51 ms，24.3%）合计占据全网 PL+DDR3 加权周期的 **57.0%**，成为新的主导“非线性墙”。其根因在于早期资源共享统一 SFU（`sfu_unified.v`，0 BRAM / 4 DSP）以单元素串行执行（Softmax 约 1,610 cyc/row，LayerNorm 约 2,245 cyc/row）且 `row_buf` 为单缓冲，导致融合 Softmax 期间严重反压 GEMM；同时单一 `HP0` 端口上 $A/B$ 读争用限制了 DDR3 并发度。

为此，阶段 B6 设计了面向 `vit_soc_v5` 的三项协同微架构（整体数据通路见图 4-1）：

```mermaid
flowchart LR
    subgraph PS7["Zynq-7035 PS7 (Dual Cortex-A9 + 1GB MT41J256M16 DDR3)"]
        GP0["M_AXI_GP0 (AXI-Lite 0x43C0/0x43C1)"]
        HP0["S_AXI_HP0 (64-bit, A Read + C Write)"]
        HP2["S_AXI_HP2 (64-bit, B Read)"]
        HP1["S_AXI_HP1 (64-bit, Standalone SFU)"]
    end

    subgraph GEMM_WRAP["gemm_sfu_burst_wrapper_v2 (175 MHz)"]
        RDA["8-Outst 64B Read A"]
        RDB["8-Outst 64B Read B"]
        CORE["gemm_tiled_dual (P=128, 64x32x128, 1-DSP/lane)"]
        RQ["2-Stage INT32->Q7.8 Requant"]
        GELU["Mode 1: Streaming GELU"]
        PBUF["Ping-Pong Row Buffer (2x64x256x16b, On-the-fly Max)"]
        SM8["Mode 2: sfu_softmax_par8 (8-Lane Exp2 + Radix-4 Div + 4-Lane Out)"]
        WRG["64B Burst Write Coalescer (AWLEN=0..7, 16-Outst BRESP)"]
    end

    subgraph SFU_WRAP["sfu_axi_burst_wrapper_v2 (175 MHz)"]
        SFU_RD["64B Burst Read + Prefetch"]
        LN4["sfu_layernorm_vec4 (4-Lane Vectorized + Row Ping-Pong)"]
        SFU_WR["64B Burst Write Coalescer"]
    end

    HP0 <--> RDA
    HP2 --> RDB
    RDA --> CORE
    RDB --> CORE
    CORE -->|"Mode 0 (INT32)"| WRG
    CORE --> RQ
    RQ -->|"Mode 1"| GELU --> WRG
    RQ -->|"Mode 2"| PBUF --> SM8 --> WRG
    WRG --> HP0
    HP1 <--> SFU_RD --> LN4 --> SFU_WR --> HP1
```

**图 4-1 `vit_soc_v5` 双 HP 读通路、片上融合与并行非线性硬件微架构框图**

1. **双 HP 并发读 GEMM 核（`gemm_tiled_dual.v`）**：将 $A$ 与 $B$ 装填解耦为两条独立请求通路，分别挂载 `HP0`（读 $A$ + 写 $C$）与 `HP2`（只读 $B$），各支持 8 笔在途 64B 突发（零推测越界读），仅当当前瓦片 $A/B$ 全部回齐后才切换乒乓计算 Bank。
2. **8 路并行 Softmax 与乒乓行缓冲（`sfu_softmax_par8.v`）**：
   - 在 `Requant` 写入行缓冲的同时逐行实时更新最大值（Pass 1 零额外周期），并以两个 Bank 交替承接 GEMM 瓦片输出与 Softmax 读出；
   - 每个 Bank 按列低 3 位划分为 8 个并行通路，每拍同时完成 8 路 `LN2_INV_Q18` 乘法、`EXP2_NEG_LUT` 查表、移位与尾部屏蔽，经流水加法树累计行和；
   - 利用分母下界 $S \ge 65535$ 从余数 32768 起执行 **8 拍基-4 恢复除法**得到精确 0-LSB 倒数，再以 4 路并行乘法直接组装 64-bit AXI 写突发拍。同时提供 `ONLINE_FLASH` 编译消融开关（默认 0 保持严格 0-LSB；设为 1 时用于在线归一化重缩放数值消融，压力样本 8,514 元素中相对严格模式存在 1,531 处舍入差异）。
3. **64-bit 总线匹配 4 路向量化 LayerNorm（`sfu_layernorm_vec4.v`）**：设置双行乒乓 Bank 重叠输入装载与行计算，以 4 路并行通道（匹配 64-bit = 4×`int16`/拍总线上限）全流水执行行和累加、中心差平方累加与归一化仿射变换，严格保留与 `sfu_fixed.py` 的 0-LSB 一致性，使单次 `197×192` LayerNorm 的 XSim 总周期由 446,802 拍骤降至 **49,878 拍（8.96× 加速）**。
4. **分阶段硬件性能计数器与总线容错**：新增 `0x50`（`service`）、`0x54`（`blocked`）、`0x58`（`overlap`）与 `0x5C`（`wall`，覆盖最终写响应排空）四组 32 位只读寄存器，实现融合尾部与并发重叠的精确计量；遇 `RRESP`/`BRESP` 错误立即停止新事务、排空在途传输并清核返回 `STATUS=0x6`，经 XSim 注错测试无需全局复位即可安全恢复。

---

## 第五章 Zynq PS/PL 异构系统集成与实板综合评估

### 5.1 硬件验证平台与板级工程约束

全部实物板测均在 **ALINX AX7Z035B V2.0** 开发板上完成，关键物理参数如下：
- **核心器件**：Xilinx Zynq-7035（丝印核验为 `XC7Z035-2FFG676I`，Vivado 器件型号 `xc7z035ffg676-2`，含双核 ARM Cortex-A9 APU @ 666.67 MHz、171,900 LUT、343,800 FF、500 BRAM36、900 DSP48E1）；
- **片外存储**：PS 端挂接 2 颗 Micron `MT41J256M16HA-125`（32-bit 位宽，总容量 1 GB，533.333 MHz）；
- **板级约束与散热**：约束文件 `ax7z035b_vit_soc_v3.xdc` 依据官方手册设定 `CFGBVS VCCO`、`CONFIG_VOLTAGE 3.3`、开启比特流压缩，并将风扇控制脚 `fan_pwm_n`（`Y15`, `LVCMOS33`）恒拉低以维持散热风扇常开；
- **关键板级复位时序发现（阶段 B5–B6）**：在高主频（150/175 MHz）JTAG 动态重配过程中，若未先隔离 PS-PL 电平转换（`LVL_SHFTR_EN`）并保持 PL 复位，易在时钟重锁瞬间导致 `HP0/HP1/HP2` 侧 `auto_pc` 锁存毛刺，引发 `AFI_RDDATAFIFO_LEVEL` 非零偏移与回读错位。通过建立标准安全引导流程——烧录前执行 `rst -system`、保持 PL 复位与电平转换隔离，`ps7_post_config` 后显式脉冲 `FPGA_RST_CTRL = 0xF → 0x0`，并在初始化后强制校验 `HP0/HP1/HP2` AFI 读队列均为 0——彻底根除了高主频热重配异常。

### 5.2 五代全系统 SoC 资源、时序与主频演进

从初版单核 `gemm_soc`（M4）到最终 175 MHz 并行融合双 HP 系统 `vit_soc_v5`（B6），全部七个里程碑版本的 Vivado 2025.2 全系统布局布线指标汇总于表 5-1（数据源：`SOC_INTEGRATION_M4.md`、`QUANT_AND_SOC_P64.md`、`SFU_AND_VIT_SOC.md`、`VIT_SOC_V2_OPT.md`、`PHASE_B4/B5/B6`）。

**表 5-1 全课题七代 Zynq-7035B 全系统 SoC 布局布线资源、时序与无向量功耗演进对比**（口径：Vivado 2025.2 全系统布局布线，0 违例端点）

| 全系统版本（阶段） | 核心配置与互联 | PL 主频 | Slice LUTs (占比) | LUTMem | Slice FF | BRAM Tile | DSP48E1 (占比) | WNS / WHS (ns) | Failing EP | 估算总功耗 / PL 动态* (W) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemm_soc` (M4)<sup>a</sup> | `P=16, 32³`, 单 HP0 | 100 MHz | 6,092 (3.54%) | 3,046 | 2,498 | 0 (0.00%) | 19 (2.11%) | +0.758 / +0.054 | 0 | 1.793 / 0.047 |
| `gemm_soc_p64` (方 B) | `P=64, 32×32×64`, 单 HP0 | 100 MHz | 12,276 (7.14%) | 5,606 | 4,032 | 0 (0.00%) | 67 (7.44%) | +0.370 / +0.042 | 0 | 1.884 / 0.137 |
| `vit_soc_p64` (SFU) | `P=64` + 独立 SFU (`HP0/1`) | 100 MHz | 14,830 (8.63%) | 6,062 | 6,163 | 0.5 (0.10%) | 74 (8.22%) | +0.306 / +0.047 | 0 | 1.912 / 0.160 |
| `vit_soc_v2` (PR #4) | `P=64, 64×32×64` + 读突发 (`HP0/1`) | 100 MHz | 20,437 (11.89%) | 10,502 | 8,193 | 0.5 (0.10%) | 74 (8.22%) | +0.244 / +0.053 | 0 | 1.908 / 0.157 |
| **`vit_soc_v3` (B4 板级)** | **`P=64` 单 DSP + BRAM + 融合 (`HP0/1`)** | **150 MHz** | **10,433 (6.07%)** | **636** | **8,237** | **49 (9.80%)** | **80 (8.89%)** | **+0.178 / +0.045** | **0 / 40,446** | **2.118 / 0.356** |
| **`vit_soc_v4` (B5 板级)** | **`P=128, 64×32×128` + 全突发 (`HP0/1`)** | **150 MHz** | **16,344 (9.51%)** | **644** | **13,984** | **89 (17.80%)** | **144 (16.00%)** | **+0.131 / +0.053** | **0 / 67,849** | **2.441 / 0.673** |
| **`vit_soc_v5` (B6 板级)** | **`P=128` + 并行 SFU + 双读 (`HP0/1/2`)** | **175 MHz** | **22,413 (13.04%)** | **768** | **17,150** | **105 (21.00%)** | **172 (19.11%)** | **+0.138 / +0.050** | **0 / 76,659** | **2.959 / 1.175<sup>b</sup>** |

> <sup>a</sup> `gemm_soc` 为 `xc7z035fbg676-2` 归档数据，其余全表均为 `xc7z035ffg676-2` 实测布局布线；<sup>b</sup> `vit_soc_v5` 动态总功耗 2.728 W 含 PS7 1.553 W，故 PL 动态估算约 1.175 W（静态 0.231 W）；\*全部功耗为 Vivado 无向量静态估算，不用于实板能效折算。

从表 5-1 可见：`vit_soc_v5` 将主频由初版 100 MHz 提升至 **175.000 MHz**（`WPWS = +2.089 ns`，全部 76,659 建立/保持端点与 18,903 脉宽端点 0 违例），并行度翻倍至 $P=128$，并完整集成了 8 路 Softmax、4 路 LayerNorm 与三条 64-bit HP 突发通道，而片上总资源占用仍控制在 **13.04% LUT、4.99% FF、21.00% BRAM 与 19.11% DSP** 以内，为未来继续扩展保留了近 80% 的逻辑与算力余量。

### 5.3 AX7Z035B 三代实物硅片性能演进分析（阶段 B4 → B5 → B6）

通过自动化板测框架在 AX7Z035B V2.0 真实硅片与 1 GB DDR3 上对 `vit_soc_v3`、`v4`、`v5` 依次完成全 15 项算子实测（涵盖冒烟、全部 8 类 DeiT-Tiny GEMM、Mode 1 `FC1→GELU`、Mode 2 `QK^T→Softmax` 及 227,929 真实 Block-0 SFU 元素），**三代系统所有实测输出均与软件参考保持严格 0-LSB 零误差**（其中 `vit_soc_v5` 两次独立烧录 43 轮逐轮快照核验共 **2,664,151 个元素差异为 0**）。关键算子与全网 PL+DDR3 算子加权汇总对比见表 5-2 与表 5-3。

**表 5-2 AX7Z035B 实物硅片三代架构代表性单算子实测周期对比**（口径：AX7Z035B 真实硅片与 DDR3 实测，0-LSB 一致）

| 实板测试算子（形状） | `vit_soc_v3` (`150 MHz, P=64`) | `vit_soc_v4` (`150 MHz, P=128`) | **`vit_soc_v5` (`175 MHz, P=128, 2-HP`)** | 相对 `v3` 周期压缩 | 相对 `v3` 耗时提速（含提频） |
|---|---:|---:|---:|---:|---:|
| `deit_patch_embed` ($196\times 768\times 192$) | 1,026,016 | 440,732 | **436,794** | 2.35× | **2.74×** |
| `deit_attn_qkv` ($197\times 192\times 576$) | 962,343 | 369,881 | **367,063** | 2.62× | **3.06×** |
| `deit_attn_qk` ($197\times 64\times 197$) | 205,547 | 76,221 | **75,353** | 2.73× | **3.18×** |
| `deit_mlp_fc1` ($197\times 192\times 768$) | 1,285,556 | 462,678 | **459,315** | 2.80× | **3.27×** |
| `deit_mlp_fc2` ($197\times 768\times 192$) | 1,029,254 | 441,567 | **437,003** | 2.36× | **2.75×** |
| `fused_m1_fc1` (`FC1→GELU`) | 1,063,355 | 462,432 | **459,171** | 2.32× | **2.70×** |
| **`fused_m2_qk` (`QK^T→Softmax`)** | 474,857<sup>c</sup> | 419,622<sup>c</sup> | **72,466<sup>c</sup> / 78,534<sup>w</sup>** | **6.55×<sup>c</sup>** | **7.64×<sup>c</sup> / 7.05×<sup>w</sup>** |
| **`sfu_b0_ln` (`LayerNorm`, $197\times 192$)** | 848,093 | 447,082 | **53,008** | **16.00×** | **18.67×** |
| **`sfu_b0_sm` (`Softmax`, $197\times 197$)** | 767,898 | 320,891 | **50,697** | **15.15×** | **17.67×** |
| `sfu_b0_ge` (`GELU`, $197\times 768$) | 1,382,160 | 184,460 | **201,754** | 6.85× | **7.99×** |

> <sup>c</sup> 为 `0x24` 核心周期寄存器读数；<sup>w</sup> 为 B6 新增 `0x5C` 完整 `wall` 周期（含末瓦片写回响应尾部）。

**表 5-3 DeiT-Tiny 12 层纯 PL+DDR3 实板算子加权汇总演进**（口径：AX7Z035B 实板硬件计数器按 12 层调用次数加权，**不含 ARM 软件调度开销**）

| 实板架构与口径 | 主频 | 12 层加权总周期 | PL+DDR3 耗时 (ms) | **加权吞吐 (FPS)** | 相对 `v3` 未融合 | `QK^T→SM` + `LN` 占比 |
|---|---:|---:|---:|---:|---:|---:|
| B4 `vit_soc_v3` 未融合 | 150 MHz | 121,877,483 | 812.52 | 1.231 | 1.00× | — |
| B4 `vit_soc_v3` 融合 (`core` / 含估算尾) | 150 MHz | 84,675,979 / 85,001,707 | 564.51 / 566.68 | 1.771 / 1.765 | 1.44× | — |
| B5 `vit_soc_v4` 未融合 | 150 MHz | 47,486,530 | 316.58 | 3.159 | 2.57× | — |
| B5 `vit_soc_v4` 融合 (`core` / 含估算尾) | 150 MHz | 46,080,394 / 46,406,842 | 307.20 / 309.38 | 3.255 / 3.232 | 2.64× | **57.0%** |
| B6 `vit_soc_v5` 未融合 (`wall`) | 175 MHz | 27,900,133 | 159.43 | 6.272 | 5.10× | — |
| **B6 `vit_soc_v5` 融合 (`core`)** | **175 MHz** | **23,544,972** | **134.54** | **7.433** | **6.04×** | **16.71%** |
| **B6 `vit_soc_v5` 融合 (`wall`, 完整含尾)** | **175 MHz** | **23,766,785** | **135.81** | **7.363** | **5.98×** | **17.47%** |

**瓶颈迁移与分阶段计数器实证分析**：
1. **阶段 B4 → B5（突破 DDR3 访存墙）**：多在途 64B 读突发 + 64B 写突发 + `P=128` 将 8 类 GEMM 实板提速 1.96×–3.52×，有效 DDR3 带宽从 `132–193 MB/s` 跃升至 `322–461 MB/s`，全网 PL+DDR3 耗时由 564.51 ms 降至 307.20 ms，但也随之暴露出 57.0% 的串行非线性墙。
2. **阶段 B5 → B6（打穿非线性墙）**：在 `vit_soc_v5` 上，`Mode 2` 分阶段计数器实板读数（3 轮均值）为：`core = 72,466`、`service = 18,321`、`blocked = 5,910`、`overlap = 13,812`、`wall = 78,534`，证实 **75.4% 的 Softmax 处理周期被成功隐藏在 GEMM 繁忙周期内**；同时 4 路向量化 LayerNorm 将单次延迟从 447,082 拍压缩至 53,008 拍（8.43× 周期压缩）。二者合力将非线性相关占比从 **57.0% 骤降至 17.47%**，全网算子加权吞吐达到 **7.363 FPS**（相对 `v3` 未融合提速 **5.98×**）。此时系统新瓶颈已清晰收敛至 `FC1 / FC2 / QKV` 三个大尺寸矩阵乘（合计占 `wall` 周期约 **64%**）。

### 5.4 ARM Cortex-A9 裸机 12 层端到端推理实测与软硬件瓶颈剖析（阶段 B7）

为突破纯 PL 算子加权估算的局限，本文在 `vit_soc_v5`（175 MHz）上使用 `arm-none-eabi-gcc`（GCC 12.2.1，`-mcpu=cortex-a9 -mfpu=neon-vfpv3 -mfloat-abi=hard -O2 -ftree-vectorize`）编译并部署了完整 12 层裸机运行时 `vit_deit_runtime.c`，在 AX7Z035B 上实测两张真实 ImageNet 验证图像（`00000293` 与 `00002138`，均来自 `val/n01440764`），每张图交替运行未融合与融合模式各 3 轮（共 12 轮推理），采用 Cortex-A9 64-bit Global Timer（`0xF8F00200`，时钟 `333.333 MHz`）精确分项计时，结果见表 5-4 与表 5-5（数据源：`PHASE_B7_ARM_E2E_AND_CALIB.md`、`b7_00000293.json`、`b7_00002138.json`）。

**表 5-4 AX7Z035B ARM Cortex-A9 12 层端到端实板分类与数值一致性验证**（口径：AX7Z035B 实板裸机运行，动态对称 INT8 + 共享 FC1 尺度）

| 验证图编号 | 运行模式 | 板端 / 软件量化参考 Top-1 | FP32 Top-1 | 1,000 维 Logits 差异 | 相对 FP32 余弦相似度 | 相对 FP32 SQNR (dB) | 3 轮平均端到端延迟 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `00000293` | 未融合 | 0 / 0 | 391 | **0（逐项相等）** | 0.971412 | 11.979 | 1,715.319 |
| `00000293` | **融合** | **391 / 391** | **391** | **0（逐项相等）** | **0.974129** | **12.728** | **1,302.271** |
| `00002138` | 未融合 | 0 / 0 | 0 | **0（逐项相等）** | 0.984717 | 15.161 | 1,715.335 |
| `00002138` | **融合** | **0 / 0** | **0** | **0（逐项相等）** | **0.986168** | **15.611** | **1,302.330** |

**表 5-5 ARM Cortex-A9 12 层端到端 Global Timer 分项耗时拆解（6 帧等权平均）**（口径：AX7Z035B 实板实测，从 DDR patch 投影前至 Top-1 分类完成）

| 模式 | 端到端总延迟 $t_{\text{e2e}}$ (ms) | PL GEMM<sup>d</sup> (ms) | PL 独立 SFU (ms) | ARM 后处理/量化/重排 (ms) | L1 Cache 维护 (ms) | 端到端实板 FPS |
|---|---:|---:|---:|---:|---:|---:|
| 未融合（122 GEMM + 73 SFU） | 1,715.327 | 127.821 (7.45%) | 31.920 (1.86%) | 1,477.652 (86.14%) | 77.934 (4.54%) | 0.583 |
| **融合（122 GEMM<sup>e</sup> + 25 LN）** | **1,302.301** | **132.000 (10.14%)** | **7.607 (0.58%)** | **1,114.360 (85.57%)** | **48.334 (3.71%)** | **0.768** |
| **融合相对未融合收益** | **-413.026 ms (1.317×)** | +4.179 ms | **-24.313 ms (-76.2%)** | **-363.292 ms (-24.6%)** | **-29.600 ms (-38.0%)** | **+31.7%** |

> <sup>d</sup> 含 ARM 寄存器配置与轮询等待时间，融合模式下 Mode 1/2 算子计入 PL GEMM 列；<sup>e</sup> 融合路径为兼容 Mode 1 单尺度重定标，将 FC1 偏置编码为常量扩展列（$K: 192 \to 224$），所有多出的 MAC、复制与 Cache 开销均完整计入总耗时。

**端到端系统级重要发现**：
1. **软硬件全链路精确闭环**：全部 12 轮共 **12,000 个最终输出 logits** 与独立 NumPy 量化参考（`arm_reference.py`）逐项相等，证明 12 层 122 次 GEMM、25/73 次 SFU、DDR 地址映射与 L1 Cache 一致性维护无任何位级偏差。
2. **片上融合的软件级溢出红利**：片上融合不仅将独立 SFU 硬件耗时降低 76.2%（31.920 → 7.607 ms），还消除了大量中间 INT32↔FP32↔Q7.8 格式转换与 L1 Cache 刷写，同步带动 ARM 后处理缩短 **363.292 ms**、Cache 维护缩短 **29.600 ms**，使端到端真实延迟从 1715.33 ms 降至 **1302.30 ms**（提速 **1.317×**）。
3. **如实揭示 PS 端软件瓶颈（Amdahl 墙）**：在 PL 硬件总耗时已被压降至仅 **139.607 ms（10.72%）** 的情况下，ARM Cortex-A9 单核执行的浮点动态量化、反量化、多头张量转置重排与残差累加仍占据 **1,114.360 ms（85.57%）**。这一实板拆解清楚界定了“PL+DDR3 算子加权吞吐（7.363 FPS）”与“完整 ARM+PL 端到端帧率（0.768 FPS）”的真实鸿沟，并明确了下一阶段通过硬件化 Requant/Residual/Transpose 卸载 PS 负担以逼近 PL 硬件上限的工程路径。

### 5.5 PS-XADC 实板遥测、文献定位与证据边界说明

#### 5.5.1 AX7Z035B 片上 PS-XADC 实测遥测

在 `Y15` 散热风扇常开条件下，通过 `DEVCFG` XADCIF 采集了三代实板架构的芯片结温与各供电轨实测电压，结果汇总于表 5-6（数据源：`PHASE_B4/B5/B6`）。

**表 5-6 三代实板系统 PS-XADC 片上温度与供电轨实测遥测**（口径：AX7Z035B 实物芯片实测）

| 实板系统与状态 | 芯片结温 (°C) | `VCCINT` (V) | `VCCAUX` (V) | `VCCBRAM` (V) | `VCCPINT` (V) | `VCCPAUX` (V) | `VCCDDR` (V) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 标称值 | — | 1.000 | 1.800 | 1.000 | 1.000 | 1.800 | 1.500 |
| `vit_soc_v3` @ 150 MHz | 32.48 | 0.9990 | 1.7966 | 0.9990 | 0.9961 | 1.7966 | 1.4890 |
| `vit_soc_v4` @ 150 MHz (`idle` / `load`) | 31.25 / 31.38 | 0.9976 / 0.9990 | 1.7959 / 1.7966 | 0.9983 / 0.9990 | 0.9968 / 0.9954 | 1.7966 / 1.7966 | 1.4883 / 1.4890 |
| **`vit_soc_v5` @ 175 MHz (`idle` / `load`)** | **31.50 / 32.11** | **0.9976 / 0.9983** | **1.7966 / 1.7959** | **0.9983 / 0.9983** | **0.9946 / 0.9954** | **1.7966 / 1.7966** | **1.4890 / 1.4890** |

全部供电轨偏差均在标称值 $\pm 0.8\%$ 以内，175 MHz 满载后结温仅微升 $0.61\ ^\circ\text{C}$（$32.11\ ^\circ\text{C}$），表明系统电源完整性与热设计裕量充裕。

#### 5.5.2 文献对照定位与严格证据边界声明

- **与近期开源/文献工作的定位边界**：依据项目前期基线审计（`LITERATURE_BASELINES.md`），本文已在同一 Vivado 统一综合口径下接入 MIT 许可的 HG-PIPE（ICCAD 2024）矩阵乘模板完成三路存储消融与口径校核；对于 FlexViT（FPL 2026）等未确认开源许可的近期工作，仅作架构设计空间分析对照（本文增量体现在消除二次量化的纯移位 PTQ、质数维度零填充跨 64B 突发解析建模、单 `DSP48E1` 175 MHz 并行融合微架构及 AX7Z035B 实物硅片 0-LSB 闭环）。`[待补充：定稿前按学校参考文献规范补齐与 ViA / Auto-ViT-Acc / ViTCoD / HG-PIPE / FlexViT 的公开文献参数横评表，须注明平台器件、量化位宽与是否含 PS 端开销等异构口径差异]`
- **尚待补测项显式标注**：
  1. **`[待补测：外接 DC 12V 直流功率计整板功耗与 GOPS/W]`**：AX7Z035B 无片上 PMBus/INA226 电流传感芯片，当前所有功耗数字均为 Vivado 无向量静态估算（未导入 SAIF 开关活动文件），绝不可直接与实板吞吐相除宣称实板 GOPS/W；待外接直流功率计/程控电源采集 `idle` 与连续推理态整板输入功率后回填本节。
  2. **软件/硬件精度口径区分**：全量 50,000 张 ImageNet-1k 准确率（72.08% / 91.07%）由软件精确 `INT8×INT8→INT32` + 0-LSB 硬件 SFU 黄金模型测得；阶段 B7 的 AX7Z035B ARM 端到端实板实验采用动态对称 INT8 与层共享 FC1 权重尺度（尚未在板端部署双子矩阵 `p2twin`），并在两张真实图像上完成 12 轮逐项无损核验，不代表板端 50,000 张全量推理。

---

## 第六章 总结与展望

### 6.1 全文工作总结

本文针对 Vision Transformer 在资源受限嵌入式 FPGA 平台上部署所面临的量化退化、质数维度访存低效、片上存储/主频墙以及非线性算子串行瓶颈，围绕 **DeiT-Tiny（224×224, batch=1）** 与 **Xilinx Zynq-7035B（ALINX AX7Z035B V2.0，`xc7z035ffg676-2`）** 开展了算法—模型—硬件—系统四层协同研究与实物硅片验证，取得的主要成果总结如下：

1. **算法与定点非线性层面**：通过局部 MSE 诊断与四组控制变量全量消融，定位出朴素双区间量化在端到端 ImageNet-1k 评测中发生退化的根因是二次量化网格失配；提出真双子矩阵纯移位 PTQ 与全整数 `Q7.8`/`UQ0.15` 定点 SFU，在完整 50,000 张 ImageNet-1k 验证集上取得 **72.08% Top-1 / 91.07% Top-5**（相对 FP32 仅 `-0.06% / -0.06%`），并在 128 张与验证集文件和像素均严格零重叠的独立训练样本上验证了逐层纯移位向量（`4,4,3,3,3,4,4,4,4,4,4,4`）的跨集一致性。
2. **性能建模与访存优化层面**：通过三路存储消融与统一 Vivado OOC 综合揭示了缓存复用（4.85×–7.27×）相对并行度增量的主导作用及 HLS 资源估计偏高 2.63×–2.83× 的口径陷阱；建立并三级校核了带宽与突发感知解析代价模型（跨 $P$ 均值误差 **0.02%**，质数维度突发 `AR/AW` 误差 **0.00%**、周期误差 **0.53%**，AX7Z035B 实物 DDR3 读通道误差 **1.06%**）；提出的质数维度零填充跨 64B 突发机制在 $T \in \{197, 257, 577\}$ 上较单拍访问提速 **2.60×–2.79×**、较 64B 对齐填充提速 **1.11×–1.33×**。
3. **硬件微架构与高主频融合层面**：完成分 Bank 同步 SDP BRAM 与原生单 `DSP48E1`（`MREG+PREG`）重构，在削减 71.0%–77.0% LUT、99.3% LUTRAM 并严格减半 DSP 的同时将核心 OOC 主频推升至 **217.7 / 210.8 MHz**；进一步设计片上 `GEMM → Requant → GELU/Softmax` 融合通路、8 路并行 Softmax + 乒乓行缓冲、4 路总线匹配向量化 LayerNorm 与 `HP0`/`HP2` 双端口并发读通路，实现 `vit_soc_v5` 全系统 **175.000 MHz** 零违例收敛（仅占 13.04% LUT、21.00% BRAM、19.11% DSP）。
4. **实物板测与系统端到端层面**：解决高主频 Zynq PS-PL 电平转换与 AFI 读队列复位毛刺问题，在 AX7Z035B V2.0 实物硅片上实现从 `vit_soc_v3` 未融合 **1.231 FPS** 到 `vit_soc_v5` 融合 **7.363 FPS**（含写回尾部，非线性相关占比由 57.0% 压降至 17.47%）的 **5.98×** 实板跃升，两次独立烧录 2,664,151 个元素保持严格 **0-LSB** 一致；并在 ARM Cortex-A9 上跑通 12 层裸机端到端推理闭环（平均延迟由 1715.33 ms 降至 **1302.30 ms**，12 轮 12,000 个 logits 与软件量化参考逐项相等）。

### 6.2 当前系统局限性分析

秉持客观严谨的科研态度，本课题当前系统仍存在以下四点明确局限：
1. **PS 端软件后处理成为端到端主导瓶颈**：阶段 B7 的 Global Timer 实测清晰表明，在 `vit_soc_v5` 已将 12 层 PL 硬件总时间压至 139.607 ms（10.72%）后，ARM Cortex-A9 单核执行的浮点动态量化、反量化、多头张量重排与残差累加仍占 1,114.360 ms（85.57%），导致完整端到端帧率（0.768 FPS）与 PL 算子加权上限（7.363 FPS）之间存在约 9.6× 落差。
2. **板端尚未部署双子矩阵 `p2twin` 路径**：为保持单次矩阵乘调度简洁，当前 B7 实板运行时采用动态对称 INT8 激活与层共享 FC1 权重尺度；真双子矩阵纯移位 PTQ 的 72.08% Top-1 优势目前已在软件精确整数 + 0-LSB 硬件 SFU 仿真层完整验证，尚待在板端调度器与量化器中落地。
3. **缺少外置直流功率计整板功耗实测**：由于 AX7Z035B 开发板未板载片上电源电流检测芯片（如 INA226），目前功耗仅包含 Vivado 无向量静态估算（`vit_soc_v5: 2.959 W`）与 PS-XADC 实板供电轨电压/结温遥测（`32.11 °C`），尚未获得外置 DC 12V 直流功率计测得的真实整板能效（GOPS/W）。
4. **PL 侧新瓶颈转移至大尺寸 GEMM**：打穿 57.0% 非线性墙后，实板 `FC1`、`FC2` 与 `QKV` 三类大尺寸矩阵乘合计占 `vit_soc_v5` 融合 `wall` 周期的约 64%，当前 `P=128` 仅利用了芯片 19.11% DSP，算力扩展潜力尚未完全释放。

### 6.3 未来研究展望

结合上述局限与 AX7Z035B 剩余近 80% 的片上资源余量，后续研究可沿以下四个方向深入推进：
1. **PS 端热点算子硬件卸载与零拷贝流水**：在 PL 端增加轻量级 `DMA + Requant/Residual/Transpose` 融合协处理引擎，或采用全整数定点化与双核 ARM Cortex-A9 + NEON 并行流水调度，消除 DDR 中间 FP32 张量往返与 85.57% 软件开销，将真实端到端帧率由 0.77 FPS 推向 5–7+ FPS。
2. **面向 `10–12+ FPS` 的 `P=256` 阵列扩展与 FlashAttention 全融合**：利用剩余 728 颗 DSP48E1 将 `gemm_tiled_dual` 扩展至 `P=256`，并结合 `sfu_softmax_par8` 的在线重缩放模式进一步探索 `QK^T → Online Softmax → A@V` 三算子片上直连融合，彻底消除注意力概率矩阵片外写回与重读。
3. **板端 `p2twin` 硬件化与 W4A8 混合精度探索**：在 PL 端硬件实现 `>>3`/`>>4` 阈值掩码双通道拆分，将 72.08% Top-1 真双区间 PTQ 完整落地于硅片；进一步结合权重 4-bit 压缩（W4A8）将 DDR3 权重带宽压力减半，面向 DeiT-Small 与 Swin Transformer 等更大规模视觉模型扩展。
4. **完善整板功耗与长期温升稳定性测试**：接入高精度 DC 12V 直流程控电源/功率计采集连续推理稳态整板功耗与实板 GOPS/W，并开展长时连续推理压力测试以支撑实际工业边缘部署。

---

## 参考文献（GB/T 7714 格式初稿）

> 注：以下参考文献条目的卷、期、页码在最终套入学校模板定稿前需逐条复核原始出版记录。

[1] DOSOVITSKIY A, BEYER L, KOLESNIKOV A, et al. An image is worth 16x16 words: Transformers for image recognition at scale[C]//Proceedings of the International Conference on Learning Representations (ICLR). 2021.

[2] TOUVRON H, CORD M, DOUZE M, et al. Training data-efficient image transformers & distillation through attention[C]//Proceedings of the 38th International Conference on Machine Learning (ICML). PMLR, 2021: 10347-10357.

[3] VASWANI A, SHAZEER N, PARMAR N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems (NeurIPS). 2017, 30: 5998-6008.

[4] LIU Z, WANG Y, HAN K, et al. Post-training quantization for vision transformer[C]//Advances in Neural Information Processing Systems (NeurIPS). 2021, 34: 28092-28103.

[5] LIN Y, ZHANG T, SUN P, et al. FQ-ViT: Post-training quantization for fully quantized vision transformer[C]//Proceedings of the 31st International Joint Conference on Artificial Intelligence (IJCAI). 2022: 1173-1179.

[6] LI Z, GU Q. I-ViT: Integer-only quantization for efficient vision transformer inference[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023: 17065-17075.

[7] KIM S, GHOLAMI A, YAO Z, et al. I-BERT: Integer-only BERT quantization[C]//Proceedings of the 38th International Conference on Machine Learning (ICML). PMLR, 2021: 5506-5518.

[8] MILAKOV M, GIMELSHEIN N. Online normalizer calculation for softmax[EB/OL]. arXiv:1805.02867, 2018.

[9] DAO T, FU D Y, ERMON S, et al. FlashAttention: Fast and memory-efficient exact attention with IO-awareness[C]//Advances in Neural Information Processing Systems (NeurIPS). 2022, 35: 16344-16359.

[10] WILLIAMS S, WATERMAN A, PATTERSON D. Roofline: An insightful visual performance model for multicore architectures[J]. Communications of the ACM, 2009, 52(4): 65-76.

[11] WANG T, GONG L, WANG C, et al. ViA: A novel vision-transformer accelerator based on FPGA[J]. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 2022, 41(11): 4088-4099.

[12] LI Z, SUN M, LU A, et al. Auto-ViT-Acc: An FPGA-aware automatic acceleration framework for vision transformer with mixed-scheme quantization[C]//Proceedings of the 32nd International Conference on Field-Programmable Logic and Applications (FPL). IEEE, 2022: 109-116.

[13] YOU H, SUN Z, SHI H, et al. ViTCoD: Vision transformer acceleration via auto-encoder collaborative algorithm and hardware co-design[C]//Proceedings of the IEEE International Symposium on High-Performance Computer Architecture (HPCA). IEEE, 2023: 1225-1240.

[14] DONG P, SUN M, LU A, et al. HeatViT: Hardware-efficient adaptive token pruning for vision transformers[C]//Proceedings of the IEEE International Symposium on High-Performance Computer Architecture (HPCA). IEEE, 2023: 442-455.

[15] GUO H, et al. HG-PIPE: Vision transformer acceleration with hybrid-grained pipeline[C]//Proceedings of the 43rd IEEE/ACM International Conference on Computer-Aided Design (ICCAD). 2024. (arXiv:2407.17879).

[16] FlexViT: Flexible vision transformer accelerator on embedded FPGA[C]//Proceedings of the International Conference on Field-Programmable Logic and Applications (FPL). 2026. (arXiv:2606.31938).

[17] Xilinx Inc. Zynq-7000 SoC Technical Reference Manual (UG585)[Z]. San Jose: AMD/Xilinx, 2023.

[18] Xilinx Inc. 7 Series DSP48E1 Slice User Guide (UG479)[Z]. San Jose: AMD/Xilinx, 2018.

---

## 附录 A：全论文实验对比图表总索引与自动出图说明

本课题已提供独立可复现的自动化矢量出图脚本 [`vit_z7035/plot_thesis_figures.py`](../vit_z7035/plot_thesis_figures.py)，可一键生成以下 **9 组**高清论文矢量图（默认输出 PDF 矢量格式 + 300 DPI PNG 预览至 `mypaper/build/thesis_figures/`，中文采用宋体/黑体、英文采用 Times New Roman，统一色盲友好学术配色与口径标注）：

| 编号 | 输出文件名 | 拟定图名 | 归属章节 | 核心数据来源与横纵轴定义 | 证据边界标注 |
|---|---|---|---|---|---|
| **图 3-1** | `fig3_1_deit_workload` | DeiT-Tiny 8 类 122 次 GEMM 计算量与读流量分布 | 第三章 3.1 | 表 3-1：横轴 8 类算子，双纵轴 MMACs 与输入读量 (MB) | 解析统计 |
| **图 3-2** | `fig3_2_p2_calib_mse` | 12 层逐层纯移位校准 Attention 输出 MSE 降幅 | 第三章 3.3 | 表 3-3：横轴 Block 0–11，对数纵轴 MSE（降 13.4×–157.8×） | Python 128 图校准 |
| **图 3-3** | `fig3_3_imagenet_50k_ablation` | 50,000 / 49,872 ImageNet-1k 8 模式精度与 A→B→C→D 增益 | 第三章 3.5 | 表 3-4、3-5：`fp32` 72.14% → A 71.66% → B 71.93% → C 72.04% → D 72.08% | Python 精确 INT8 + 0-LSB SFU |
| **图 4-1** | `fig4_1_memory_ablation` | 存储约束三路消融：缓存复用收益 vs 并行度增量 | 第四章 4.1 | 表 4-1：5 组配置下的 `4.85×–7.27×` vs `1.28×–2.31×` | XSim 2025.2 行为仿真 |
| **图 4-2** | `fig4_2_hls_vs_vivado_ooc` | Vitis HLS 估算 vs Vivado 统一 OOC 综合资源口径对比 | 第四章 4.1 | 表 4-2：`hg_top` HLS 估计（1360/1431 LUT）vs Vivado（481/544 LUT）与 `gemm_tiled_core` | Vivado 2025.2 OOC 综合 |
| **图 4-3** | `fig4_3_pareto_roofline` | `P ∈ {8,16,32,64}` Roofline 拐点与面积—效率 Pareto 曲线 | 第四章 4.2 | 表 4-3、4-5：左图 `P`×`BW` 吞吐与拐点；右图 LUT vs `GOPS/kLUT` Pareto | 模型 + XSim 0.02% 校核 + OOC 布线 |
| **图 4-4** | `fig4_4_prime_burst_ablation` | 质数维度 $T \in \{197,257,577\}$ 四路突发消融与模型精度 | 第四章 4.2 | 表 4-4：`zero_pad_burst` 加速 `2.60×–2.79×`，模型 `AR/AW` 0.00%、周期 0.53% | XSim 2025.2 0-LSB 仿真 |
| **图 4-5** | `fig4_5_bram_dsp_fmax` | BRAM36 + 原生单 `DSP48E1` 重构资源降幅与主频跃升 | 第四章 4.3 | 表 4-6：`wide (103 MHz)` → `B2 (206 MHz)` → `B3 单 DSP (211–218 MHz)` | Vivado 2025.2 OOC 布线 |
| **图 5-1** | `fig5_1_soc_board_evolution` | AX7Z035B 三代实板吞吐跃升、非线性占比压缩与 ARM 端到端拆解 | 第五章 5.3–5.4 | 表 5-3、5-5：`1.231 → 7.363 FPS`，非线性占比 `57.0% → 17.47%`，ARM `1715 → 1302 ms` | AX7Z035B V2.0 实物实测 |

---

## 附录 B：学位论文排版、校对与答辩准备清单（对应 P2 第 3 项）

- [x] **论文完整初稿撰写**：已完成中英文摘要、第一至六章正文、GB/T 7714 参考文献初稿及全套实验对比表格（本文 v1.1）。
- [x] **自动化矢量出图脚本**：已提供 `vit_z7035/plot_thesis_figures.py`，一键导出附录 A 全部 9 组高清矢量图（PDF + 300 DPI PNG）。
- [ ] **学校模板排版与参考文献最终校对**：将本文正文与矢量图导入学校研究生院 Word/LaTeX 学位论文模板；逐条复核参考文献卷期页码与文献横评表。
- [ ] **可选最终补测（视时间与仪器条件）**：外接 DC 12V 直流功率计补测 `vit_soc_v5` 整板空闲/推理输入功率并回填第五章 5.5 节。
- [ ] **答辩 PPT 预演（建议 18–22 页，15 分钟讲述）**：按“痛点提出 → 二次量化发现与 50k 精度闭环 → 三级校核代价模型与质数突发 → BRAM/单 DSP/并行融合微架构 → AX7Z035B 实板演进（1.23→7.36 FPS）与 ARM 12 层端到端实测”主线组织，重点准备“为何 PL 7.36 FPS 与 ARM 端到端 0.77 FPS 存在差异”“为何 10 类独立训练样本仍能支撑跨集校准稳健性”“为何严守口径未用 Vivado 估算功耗算 GOPS/W”三道核心答辩防御题。
