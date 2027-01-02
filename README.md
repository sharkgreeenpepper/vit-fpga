# 基于 FPGA 的 Vision Transformer 推理加速方法与架构研究（XC7Z035B）

本仓库为硕士毕业论文工程与实验代码库，围绕资源受限平台 **Xilinx Zynq-7035B（ALINX AX7Z035B V2.0，目标芯片 XC7Z035-2FFG676I，Vivado part: `xc7z035ffg676-2`）** 开展 **Vision Transformer（以 DeiT-Tiny, 224×224, batch=1 为主要目标模型）** 的 INT8 定点推理加速、存储带宽/延迟感知分块调度、PS/PL 异构协同系统集成与软硬件一致性验证。

[硕士学位论文全稿初稿 v1.1](mypaper/THESIS_CORE_DRAFT.md)已整理完成（含中英文摘要、第一至六章正文、18 条 GB/T 7714 参考文献与附录 A/B，整合 M1–B7 全链路证据与严格口径标注）；运行 `python vit_z7035/plot_thesis_figures.py` 可一键生成附录 A 全部 9 组高清矢量实验图（PDF + 300 DPI PNG，输出至 `mypaper/build/thesis_figures/`）。

[阶段 B7 实验报告](mypaper/PHASE_B7_ARM_E2E_AND_CALIB.md)记录了 AX7Z035B 的 12 层实板推理。两张真实图片各交替运行两种模式 3 轮，DDR patch 到 Top-1 的平均延迟从 **1715.33 ms** 降到 **1302.30 ms**。全部 12 轮的 logits 与各自的 Python 量化参考逐项相等。独立的 [128 张训练图校准](vit_z7035/p2_calib_train128_manifest.json)排除了与全量 val 相同的文件和解码像素，12 层移位与原序列一致。

[阶段 B6 实验报告](mypaper/PHASE_B6_PARALLEL_SFU_SOC_V5.md)记录了 `vit_soc_v5` 的双 HP 读通路、8 路 Softmax 和 4 路 LayerNorm。175 MHz 全系统布线后时序违例端点为 0，AX7Z035B 两次独立烧录均通过 15 项算子 0-LSB 回归。计入写回尾部后，实板算子周期加权估计为 **7.36 FPS**，该估计不含 ARM 软件开销。

---

## 一、核心架构与技术路线

1. **PS/PL 异构协同系统（`vit_soc_v2` / `vit_soc_p64`）**
   - **控制通路**：PS7 `M_AXI_GP0` → AXI Interconnect → `gemm_0/S_AXI_CTRL`（`0x43C00000`）与 `sfu_0/S_AXI_CTRL`（`0x43C10000`），支持运行时配置矩阵维数、分块尺寸、非线性算子模式（GELU/Softmax/LayerNorm）、DDR 基址及读取硬件性能计数器。
   - **数据通路**：`gemm_0/M_AXI_MEM` → `S_AXI_HP0` 与 `sfu_0/M_AXI_MEM` → `S_AXI_HP1`（双 64-bit AXI4-Full 直连 DDR3，映射 `0x00000000–0x3FFFFFFF`）。最新 `vit_soc_v2` 升级为 `gemm_axi_burst_wrapper`（64B `ARLEN=7` 行缓存预取 + 双 INT32 写合并与在途写流水 + `64×32×64` 大瓦片），XSim 单算子达 **1.77×** 加速且 100 MHz 全系统时序收敛。
2. **可参数化宽总线双缓冲矩阵乘核与定点非线性单元（`gemm_tiled_wide` + `sfu_unit`）**
   - `gemm_tiled_wide`：输出驻留分块数据流，原生支持 `T=197` 非整块尾块与乒乓双缓冲（隐藏 **93.2%–99.8%** 装填周期），支持 `P ∈ {8, 16, 32, 64}` DSP48E1 并行。
   - `sfu_unit`：纯定点整数实现 `GELU`（64 段查表 `Q7.8`）、`Softmax`（`ln2` 压缩+256 项 ROM `UQ0.15`）与 `LayerNorm`（整数方差开方 `Q7.8`），经 XSim 验证 **0-LSB 完全一致**，单帧仅需 **73 次**整张量硬件调度。
3. **存储带宽感知解析代价模型与 DeiT-Tiny 真实权重/PTQ 评测（`vit_z7035/`）**
   - 解析周期模型跨 `P=8/16/32/64` 校核平均相对误差 **0.02%（最大 0.13%）**。
   - 已支持官方 `timm/deit_tiny_patch16_224.fb_in1k` 真实权重转换（PyTorch↔NumPy `max_abs_err=3.325e-06`）、FP32 / Uniform / Twin-Uniform / 定点硬件 SFU 对比及 ImageNet-1k 评测管线。

---

## 二、目录结构导读

```text
big/project/
├── AGENTS.md                  # 仓库协作规范（中文文档与 PR-only 工作流约束）
├── README.md                  # 本文件：项目简介、架构、结果汇总与复现入口
├── STATUS.md                  # 每次改动的详细状态流水记录
├── TODO.md                    # 后续待办清单与验收标准
├── .gitignore                 # 排除第三方仓库、Vivado build/dcp/log/xsa 及临时文件
├── mypaper/                   # 主 FPGA 工程（Vivado / Vitis 2025.2）
│   ├── rtl/                   # 自研 Verilog 核心（matmul_serial*, gemm_tiled_*, gemm_axi*_wrapper, sfu_*）
│   ├── sim/                   # SystemVerilog 测试台与行为存储/DDR 模型
│   ├── sw/                    # Cortex-A9 裸机驱动与 12 层推理调度器（vit_deit_runtime.*, vit_model_layout.h, vit_soc_test.c）
│   ├── hls/                   # HG-PIPE 矩阵乘算子对照适配入口
│   ├── constraints/           # OOC 约束文件
│   ├── *.tcl                  # 独立可复现的仿真、统一综合、布局布线及 SoC 构建脚本
│   └── *.md / *.rpt           # 阶段实验报告与核心综合/时序报告
└── vit_z7035/                 # Python 参考实现、DeiT-Tiny 量化与代价模型
    ├── baseline.py            # INT8->INT32 分块整数矩阵乘参考
    ├── deit_tiny_spec.py      # DeiT-Tiny 全模型 8 类 110 次 GEMM 维度规格
    ├── deit_tiny_quant.py     # 完整 12 层 DeiT-Tiny FP32 / Uniform / Twin-Uniform / HW-SFU 参考
    ├── sfu_fixed.py           # 与 Verilog 0-LSB 对齐的定点 GELU/Softmax/LayerNorm 参考
    ├── convert_deit_weights.py # 官方 DeiT-Tiny 权重下载转换与 PyTorch↔NumPy 等价校验
    ├── eval_imagenet.py       # ImageNet-1k 批量验证与 PTQ/HW-SFU 准确率评测脚本
    ├── cost_model.py          # 带宽与延迟感知解析代价模型及误差校核
    ├── pareto_roofline.py     # Roofline 拐点扫描与固定 SRAM 预算逐层调度分析
    ├── export_vit_runtime.py  # 12 层 DeiT-Tiny 运行时权重打包（5.99 MB）与 C 布局生成
    └── tests/                 # 单元测试（10 个用例，含 test_runtime_export.py）
```

> 注：`mypaper/third_party/`（`HG-PIPE`、`FlexViT`）及外部开源参考工程仅保留在本地作调研对比，不纳入 Git 追踪与自研成果统计。

---

## 三、已核实阶段成果汇总

| 阶段 | 核心产出与验证结果 | 详细文档 |
|---|---|---|
| **基线与三路消融（M1）** | 串行基线 8/8 通过；同缓存同打包单 MAC 消融 5/5 通过（分离缓存复用 4.85×–7.27× 与并行度增量 1.28×–2.31×） | [MATMUL_BASELINE.md](mypaper/MATMUL_BASELINE.md)、[ABLATION_MEMORY.md](mypaper/ABLATION_MEMORY.md) |
| **统一综合与分块核心（M2）** | 消除 HLS 估计与 Vivado 综合口径偏差；实现任意维 `gemm_tiled_core`（8/8 XSim 通过，含 `197×64×197`） | [GEMM_TILED_M2.md](mypaper/GEMM_TILED_M2.md) |
| **宽总线双缓冲与代价模型（M3）** | 实现 64-bit 乒乓双缓冲 `gemm_tiled_wide`（11/11 通过）；M3 模型预测最大误差 1.29%、平均 0.21% | [COST_MODEL_M3.md](mypaper/COST_MODEL_M3.md) |
| **PS7+GEMM 系统集成（M4）** | AXI4 端到端仿真 3/3 通过；`gemm_soc (P=16)` 布局布线 100 MHz 时序收敛（WNS=+0.758 ns），导出 `.xsa` 与裸机驱动 | [SOC_INTEGRATION_M4.md](mypaper/SOC_INTEGRATION_M4.md) |
| **Roofline 与 Pareto 扩展（方向 A）** | `P=64` 在 `BW=2` 跨过带宽拐点；16 组 XSim 校核误差 0.02%（最大 0.13%）；`P=8/16/32/64` 布局布线全收敛（`P=64` 仅占 6.58% LUT / 7.33% DSP） | [PARETO_SCALING_A.md](mypaper/PARETO_SCALING_A.md) |
| **量化参考与 `P=64` SoC（方向 B）** | 12 层 DeiT-Tiny Twin-Uniform PTQ 将 Post-Softmax SQNR 提升至 40.62 dB；Python→`P=64` AXI 38,809 元素 0-LSB 一致；`gemm_soc_p64` 全系统布线收敛（7.14% LUT, 7.44% DSP, WNS=+0.370 ns） | [QUANT_AND_SOC_P64.md](mypaper/QUANT_AND_SOC_P64.md) |
| **定点 SFU 与真实权重集成** | 完成官方 DeiT-Tiny 真实权重转换（PyTorch↔NumPy 误差 `3.325e-06`）与 ImageNet-1k 评测管线；实现定点 GELU/Softmax/LayerNorm RTL 并通过 22.8 万余元素 XSim 0-LSB 验证；`vit_soc_p64 (GEMM+SFU)` 在 `xc7z035ffg676-2` 100 MHz 收敛（8.63% LUT, 8.22% DSP, WNS=+0.306 ns） | [SFU_AND_VIT_SOC.md](mypaper/SFU_AND_VIT_SOC.md) |
| **AXI4 突发、`P=128` 评估与 `vit_soc_v2`** | `gemm_axi_burst_wrapper` XSim `deit_b0_qk` 周期降至 `98,167`（**1.77× 加速**，0-LSB 一致）；完成 `64×32×64 (P=64)` 与 `32×32×128 (P=128)` OOC 布线；构建 12 层裸机软件栈；`vit_soc_v2` 100 MHz 收敛（11.89% LUT, 8.22% DSP, WNS=+0.244 ns, 1.908 W）并导出 `.xsa` | [VIT_SOC_V2_OPT.md](mypaper/VIT_SOC_V2_OPT.md) |
| **全量 ImageNet-1k（50,000 / 49,872 张）评测** | 官方 DeiT-Tiny 权重 8 模式实测：`fp32` **`72.14% / 91.13%`**、`uniform_int8_hw_sfu` `71.89% / 90.87%`、`p2twin_int8_hw_sfu`（真双子矩阵 + 纯移位 + 0-LSB 硬件 SFU）**`72.08% / 91.07%`**（严格 49,872 留出 **`72.08% / 91.08%`**，`-0.07% / -0.05%`） | [IMAGENET_ACCURACY_EVAL.md](mypaper/IMAGENET_ACCURACY_EVAL.md)、[PHASE_B1_ABLATION.md](mypaper/PHASE_B1_ABLATION.md) |
| **阶段 B1：双区间拆解与质数维度突发消融** | 局部 MSE 降 **13.4×–157.8×**；A→B→C→D 严格单调（`B−A=+0.27%`、`C−B=+0.11%`、`D−C=+0.04%`，总计 `+0.42%`）；质数 $T \in \{197,257,577\}$ 零填充突发较单拍加速 **2.60×–2.79×**；代价模型 `AR/AW` 误差 **`0.00%`**、周期误差 **`0.53%`** | [PHASE_B1_ABLATION.md](mypaper/PHASE_B1_ABLATION.md) |
| **阶段 B2：BRAM36 流水线重构与 `200 MHz` 扫频** | `gemm_tiled_bram` 通过 7 组 XSim 0-LSB 验证；LUTRAM 暴降 **87.2%–93.2%**（LUT 降 **2.3×–3.0×**）；`P=64`（`5,284` LUT, `34` BRAM）与 `P=128`（`9,641` LUT, `66` BRAM）均零违例收敛于 **`200 MHz`**（`Fmax=210.2 / 206.2 MHz`，理论峰值 **`51.2 GOPS`**） | [PHASE_B2_BRAM_FMAX.md](mypaper/PHASE_B2_BRAM_FMAX.md) |
| **阶段 B3：单 `DSP48E1` 打包、统一 SFU 与 `150 MHz` 融合 SoC** | 单 DSP `gemm_tiled_bram` 将 DSP 严格减半（`P=64: 130→66`、`P=128: 258→130`）且 `200 MHz` `Fmax` 升至 **`217.7 / 210.8 MHz`**；`sfu_unified` 实现 `0` BRAM、`4` DSP（`-33.3%`）且 `150 MHz` 收敛（`227,929` 元素 0-LSB）；`gemm_sfu_fused_wrapper` 5/5 主用例 + 边界回归 0-LSB 通过（GELU 融合核心 `+0.07%` / 端到端 `+0.08%` 周期、`AW` 减 `48.0%–51.0%`）；全系统 **`vit_soc_v3`（`150 MHz`）** LUT 减半至 **`10,349 (6.02%)`**、LUTMem `636 (-93.9%)`、`WNS=+0.304 ns`（`0` 违例），导出 `.xsa` | [PHASE_B3_UNIFIED_FUSED_SOC.md](mypaper/PHASE_B3_UNIFIED_FUSED_SOC.md) |
| **阶段 B4：AX7Z035B 实物上板实测（`vit_soc_v3 @ 150 MHz`）** | 生成板级 `vit_soc_v3.bit`（`2,823,924 B`, `Y15` 风扇常开, `WNS=+0.178 ns`, `0` 违例）；真实硅片 + 1 GB `MT41J256M16` DDR3 **15/15 算子 0-LSB 全通**（含 227,929 真实 Block-0 SFU 元素与 PR #8 非法参数拦截）；**`FC1→GELU` 融合比单独 `FC1` 快 `1.21×`、比未融合快 `2.51×`**；**`QK^T→Softmax` `0x24` 核心周期快 `2.05×`（计入尾部估算 `2.01×`）**；12 层 DeiT-Tiny 纯 PL+DDR3 实测 `812.52 → 564.51 ms`（**`1.231 → 1.771 FPS`, `4.442 GOPS`, `1.439×`**）；读通道 `rd_lat=26` 模型平均误差 **`1.06%`**；XADC `32.48 °C` | [PHASE_B4_BOARD_MEASUREMENT.md](mypaper/PHASE_B4_BOARD_MEASUREMENT.md) |
| **阶段 B5（任务 A）：全突发、`P=128` 融合 SoC 与实板闭环（`vit_soc_v4 @ 150 MHz`）** | 新增 `sfu_axi_burst_wrapper`（64B 全突发）与 `gemm_sfu_burst_wrapper`（8 在途读突发 + 64B 写突发 + `64×32×128, P=128`，`AW` 降 `84.5%–87.5%`）；全系统 **`vit_soc_v4`（`150 MHz`）** 仅占 `9.51%` LUT、`16.00%` DSP、`17.80%` BRAM、**`WNS=+0.131 ns`（`0` 违例 / `67,849`）**；AX7Z035B 实物硅片 **15/15 算子 0-LSB 全通**，GEMM 提速 `1.96×–3.52×`（带宽 `322–461 MB/s`，峰值 `19.74 GOPS`）、独立 SFU 提速 `1.90× / 2.39× / 7.49×`，12 层 DeiT-Tiny 纯 PL+DDR3 达 **`307.20 ms / 3.255 FPS / 8.162 GOPS`**（较 B4 未融合 **`2.57×`**、融合 **`1.84×`**；含尾估算 `309.38 ms / 3.232 FPS`），XADC `31.38 °C` | [PHASE_B5_BURST_P128_SOC.md](mypaper/PHASE_B5_BURST_P128_SOC.md) |

---

## 四、快速复现命令

在仓库根目录执行 `python mypaper/sw/build_arm_runtime.py` 可编译 B7 的 Cortex-A9 ELF。实板需要连接 AX7Z035B，并准备 B6 的 175 MHz 构建、NPZ 权重和测试图。详见[板测、校准与回归命令](mypaper/PHASE_B7_ARM_E2E_AND_CALIB.md#复现)。

- **Python 单元测试与真实权重/SFU 向量导出**：
  ```powershell
  cd vit_z7035
  python -m unittest discover -s tests -v
  python convert_deit_weights.py
  python eval_imagenet.py --self-test
  python deit_tiny_quant.py --export-hex ..\mypaper\sim
  python sfu_fixed.py --export-sfu-hex ..\mypaper\sim
  python export_vit_runtime.py
  ```
- **RTL / AXI 协同仿真与全系统综合布线**（Vivado 2025.2）：
  ```powershell
  cd mypaper
  C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source test_gemm_axi_burst.tcl
  C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source test_sfu_axi.tcl
  C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source impl_scale_opt.tcl
  C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source build_vit_soc_v2.tcl
  ```

---

## 五、证据边界声明

- 目标板卡已依据 ALINX AX7Z035B 官方手册第 6 页确认为 **`xc7z035ffg676-2`**（保留原装散热风扇未拆），阶段 B4（`vit_soc_v3 @ 150 MHz, P=64`）与阶段 B5（`vit_soc_v4 @ 150 MHz, P=128` 全突发）均已完成比特流生成、真实 1 GB `MT41J256M16` DDR3 上板实测与 **15/15 算子 0-LSB 硅片校验**（`xsdb` JTAG 直驱 `HP0/HP1` 纯 PL+DDR3 硬件执行时间与 PS-XADC 温度/供电轨遥测）；早期 M1–M4 与方向 A 历史阶段报告保留为 `xc7z035fbg676-2` 归档数据，而 `vit_soc_p64` / `vit_soc_v2` 维持仿真与布局布线归档口径。
- 软件部分已完成官方 `timm/deit_tiny_patch16_224.fb_in1k` 真实权重转换、PyTorch↔NumPy FP32 等价校验、**完整 ImageNet-1k 50,000 张验证集多模式 Top-1/Top-5 实测**（结果存档于 `vit_z7035/imagenet_eval_50k.json`，`p2twin_int8_hw_sfu` 达 `72.08% / 91.07%`）。B7 实板采用动态对称 INT8 和层共享 FC1 权重尺度，未部署 P2 双区间推理，尚未测量 **外置 DC 12V 功率计整板功耗**（当前功耗引用 Vivado 无向量估算 `vit_soc_v3: 2.118 W` / `vit_soc_v4: 2.441 W`）。
