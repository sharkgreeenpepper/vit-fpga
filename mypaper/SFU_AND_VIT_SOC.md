# 非线性层定点硬件模块（SFU）、真实权重适配与 `vit_soc_p64` 全系统集成

2026-12-12，Vivado/XSim 2025.2（`xc7z035ffg676-2`）+ Python 3.13 / PyTorch 2.11.0+cpu / NumPy 2.3.5。严格区分：**真实预训练权重 Python 量化评估（合成/样本输入，非 ImageNet-1k 实测 Top-1）**、**XSim 行为级 0-LSB 协同仿真**、**Vivado OOC/全系统布局布线结果与无向量功耗估算**；均非实物板测数据或 ImageNet-1k 50k 实测准确率。

---

## 一、官方 DeiT-Tiny 真实权重转换、FP32 等价核验与激活范围定标

1. **官方权重转换与 PyTorch↔NumPy 等价验证**（[convert_deit_weights.py](../vit_z7035/convert_deit_weights.py)）：
   - 下载官方 `timm/deit_tiny_patch16_224.fb_in1k` 权重（`pytorch_model.bin`, 22,925,741 B）并转换为纯 NumPy 格式 `vit_z7035/weights/deit_tiny_fb_in1k.npz`（152 个张量，22,907,366 B，已纳入 `.gitignore`）。
   - 将 [deit_tiny_quant.py](../vit_z7035/deit_tiny_quant.py) 中 `gelu_fp32` 更新为与 PyTorch `nn.GELU()` 一致的精确 `erf` 实现后，独立 PyTorch 前向参考与纯 NumPy `forward_deit_tiny(mode="fp32")` 在归一化输入图像上的对比结果：`max_abs_err = 3.325e-06`、`cos_sim = 1.00000000`、`SQNR = 120.31 dB`、`Top-1 一致 = 1`。
2. **12 层真实激活动态范围统计（用于 SFU 定点位宽定标）**：
   - 在 4 组归一化视觉输入（`deit_tiny_fb_in1k.npz` 全 12 层统计）下，三类非线性算子入口的实测动态范围为：
     - `layernorm_in`：`min = -8.2886`、`max = +19.0874`、`absmax = 19.0874`（p99.9 = `6.0036`）
     - `softmax_in`：`min = -24.8558`、`max = +21.0213`、`absmax = 24.8558`（p99.9 = `16.6766`；单帧对比中最高 `25.9874`）
     - `gelu_in`：`min = -11.7920`、`max = +9.9171`、`absmax = 11.7920`（p99.9 = `6.1549`）
   - 全部入口绝对值上限均远低于 **`Q7.8` 有符号 16 位定点（范围 `[-128.0, +127.996]`）**，留有约 5× 以上余量；Softmax 输出采用 **`UQ0.15` 无符号 16 位（`[0.0, 1.0]`，`32768` 表示 `1.0`）**。
3. **ImageNet-1k 评测管线就绪情况**（[eval_imagenet.py](../vit_z7035/eval_imagenet.py)）：
   - 支持标准 torchvision `ImageFolder`（1000 类目录）与平面目录 + `--labels-file` 两种格式，支持 `--calib-samples` / `--max-samples` / `--batch-size` 与 `fp32` / `uniform_int8` / `twin_int8` / `twin_int8_hw_sfu` 四模式对比。
   - `--self-test` 已在真实权重下跑通（`FP32 NumPy vs PyTorch Batch max_abs_err = 3.161e-06`）。**由于本机暂无 ImageNet-1k 验证集图片，尚未产出真实 Top-1/Top-5 准确率**；验证集就绪后执行 `python eval_imagenet.py --data-dir <path/to/imagenet/val>` 即可直接运行完整评测。

---

## 二、真实权重下定点硬件 SFU 与软件量化保真度对比

在官方真实预训练权重 `deit_tiny_fb_in1k.npz` 上对同一样本归一化输入（`eval_imagenet.py --self-test`）对比各模式误差：

| 推理模式 | Logits SQNR (dB) | Logits 余弦相似度 | LayerNorm 均值 SQNR | Post-Softmax 均值 SQNR | Post-GELU 均值 SQNR |
|---|---:|---:|---:|---:|---:|
| `uniform_int8`（软件浮点非线性） | 14.68 | 0.982821 | — | 26.02 dB | 29.01 dB |
| `twin_int8`（软件浮点非线性） | 12.27 | 0.969906 | — | 41.24 dB | 37.35 dB |
| **`twin_int8_hw_sfu`（定点整数硬件 SFU）** | **12.60** | **0.972126** | **51.39 dB** | **41.14 dB** | **36.44 dB** |

- 定点硬件 SFU（[sfu_fixed.py](../vit_z7035/sfu_fixed.py)）相对于软件浮点非线性实现，在真实权重 12 层全链路中 **LayerNorm 达到 51.39 dB、Softmax 达到 41.14 dB、GELU 达到 36.44 dB**，端到端 Logits SQNR 与 `twin_int8` 基本持平并略优（`12.60 dB` vs `12.27 dB`）。
- Python 单元测试 `python -m unittest discover -s tests -v`（覆盖 `test_integer.py`、`test_quant.py`、`test_sfu_fixed.py`）**9/9 全部通过（6.398 s）**。

---

## 三、定点 SFU 硬件架构设计与 XSim 0-LSB 协同仿真

在 `mypaper/rtl/` 中以纯 Verilog-2001 实现全整数定点 SFU 模块与 AXI4 封装（无浮点 IP）：

- **GELU（[sfu_gelu.v](../mypaper/rtl/sfu_gelu.v)）**：利用奇偶对称 `GELU(x) = x - r(|x|) (x>=0)` / `-r(|x|) (x<0)` 与 64 段分段线性残差查表（`|x|<4.0`），2 级流水线按拍连续吐出 `Q7.8`。
- **Softmax（[sfu_softmax.v](../mypaper/rtl/sfu_softmax.v)）**：三遍扫描支持任意行长 `1<=L<=256`（含质数 `L=197`），通过 `378193/2^18` 定点乘实现 `ln2` 范围压缩、256 项 `EXP2_NEG_LUT` 查表与 32 周期恢复余数无符号除法求倒数，输出 `UQ0.15`。
- **LayerNorm（[sfu_layernorm.v](../mypaper/rtl/sfu_layernorm.v)）**：支持每次多行调度仅预装填一次 `gamma/beta`，严格符号-幅值向零截断均值除法、48-bit 恢复余数方差除法与 24 周期 48-bit 整数开方 `isqrt`（内置 `eps ≈ 9.54e-7` 防零除），4 级流水输出避免组合乘法链。
- **AXI4 封装（[sfu_axi_wrapper.v](../mypaper/rtl/sfu_axi_wrapper.v)）**：`S_AXI_CTRL`（AXI4-Lite，基址 `0x43C10000`）+ `M_AXI_MEM`（64-bit AXI4-Full），读端带 64-bit beat 缓存减少 4× 读突发并原生兼容任意 2B 对齐地址与 `L=197` 奇数行步长，写端 4 半字合并成拍通过 `WSTRB` 写回，严格等待 `BRESP` 完成后再置位 `STATUS.done`。

由真实 DeiT-Tiny Block-0 导出全尺寸 `.hex` 向量（[tb_sfu_axi.sv](../mypaper/sim/tb_sfu_axi.sv)，[test_sfu_axi.tcl](../mypaper/test_sfu_axi.tcl)）实测 `SFU_AXI_ALL_PASS`（**0-LSB 逐元素完全一致**）：

| 验证用例（`xc7z035ffg676-2`） | 形状 (`rows × len`) | 总元素数 | XSim 实测周期 | 100 MHz 等效耗时 | 单帧 DeiT-Tiny 调用次数 |
|---|---|---:|---:|---:|---:|
| **LayerNorm（真实 Block-0）** | `197 × 192` | 37,824 | 357,845 | 3.578 ms | 25 次（8,946,125 cyc） |
| **Softmax（真实 Block-0，质数行步长）** | `197 × 197` | 38,809 | 249,211 | 2.492 ms | 36 次（8,971,596 cyc） |
| **GELU（真实 Block-0）** | `197 × 768` | 151,296 | 264,780 | 2.648 ms | 12 次（3,177,360 cyc） |
| **边界用例（零方差/单元素/极值饱和）** | `192` + `1` + `3` | 196 | 18 (GELU边) | — | — |

- **PS 侧切换开销收益（由单张量仿真周期推演）**：单帧 DeiT-Tiny 全部 `25×LayerNorm + 36×Softmax + 12×GELU`（共 `3,718,620` 个非线性元素、`14,381` 行）仅需 **73 次整张量 AXI 调度**即可在 PL 端完成，无需 ARM 端逐元素/逐行往返搬运与浮点运算（21,095,081 周期 / 约 211.0 ms @ 100 MHz）。

---

## 四、`xc7z035ffg676-2` OOC 与统一 `vit_soc_p64` 全系统布局布线结果

通过 [synth_sfu_ooc.tcl](../mypaper/synth_sfu_ooc.tcl) 与 [build_vit_soc_p64.tcl](../mypaper/build_vit_soc_p64.tcl) 完成独立 SFU OOC 及完整 **`PS7 + GEMM (P=64 @ HP0) + SFU (@ HP1)`**（`vit_soc_p64`）综合、布局布线并导出 `build/vit_soc_p64/vit_soc_p64.xsa`（PS7 `PCW_PACKAGE_NAME=ffg676`）：

| 实现对象 (`xc7z035ffg676-2`, 100 MHz) | Slice LUTs (占比) | LUTRAM | Slice FF (占比) | BRAM36 | DSP48E1 (占比) | Setup WNS | Hold WHS | 估算总功耗* | PL 动态功耗* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 独立 `sfu_unit`（OOC 布局布线） | 1,673 (0.97%) | 444 | 895 (0.26%) | 0.5 (`1×RAMB18`) | 6 (0.67%) | +2.493 ns | +0.089 ns | 0.224 W | 0.025 W |
| 对照 `gemm_soc_p64`（仅 GEMM `P=64`） | 12,276 (7.14%) | 5,606 | 4,032 (1.17%) | 0 (0.00%) | 67 (7.44%) | +0.370 ns | +0.042 ns | 1.884 W | 0.137 W |
| **本次 `vit_soc_p64`（GEMM `P=64` + SFU）** | **14,830 (8.63%)** | **6,062** | **6,163 (1.79%)** | **0.5 (0.10%)** | **74 (8.22%)** | **+0.306 ns** | **+0.047 ns** | **1.912 W** | **0.160 W** |

\*注：`vit_soc_p64` Setup / Hold / Pulse Width（WPWS = `+4.232 ns`）Failing Endpoints 均为 **0**（`All user specified timing constraints are met`）；估算功耗为 Vivado `report_power` 无向量静态估算（`vit_soc_p64` 中 PS7 `1.537 W`、PL 动态 `0.160 W`、Device Static `0.214 W`），不可替代真实板测功耗。配套裸机驱动与自检示例见 [sw/vit_soc_test.c](../mypaper/sw/vit_soc_test.c)。

---

## 五、证据边界声明

1. 以上软件精度指标为**官方真实预训练权重在样本输入上的量化对比**；ImageNet-1k 50,000 张验证集的真实 Top-1/Top-5 准确率尚待外部数据集接入后执行 [eval_imagenet.py](../vit_z7035/eval_imagenet.py) 实测。
2. 以上硬件周期为 **Vivado XSim 2025.2 行为级仿真实测**（全帧非线性周期为单张量仿真周期按层数累加推演）；资源、时序与功耗为 **Vivado 2025.2 布局布线与无向量静态估算**，尚未包含 AX7Z035B 官方板级 DDR3/XDC 引脚约束，也未生成最终上板 `.bit` 或完成实物板测。
