# AXI4 突发传输与写合并优化、12 层 DeiT-Tiny 裸机运行时及 `vit_soc_v2` 全系统实现报告

本报告记录 **选项 1（AXI4-Full 多 beat 突发/写合并与 12 层 DeiT-Tiny 裸机软件栈）** 与 **选项 2（大瓦片 `64×32×64`、`P=128` 扩展评估与 `vit_soc_v2` 全系统集成）** 的实现、仿真、综合/布局布线结果与证据边界。目标器件统一为 ALINX AX7Z035B V2.0 对应标准 `-2` 器件 **`xc7z035ffg676-2`**（100 MHz 主时钟）。

---

## 一、选项 1：AXI4-Full 突发缓存、写合并与 12 层裸机软件栈

### 1.1 `gemm_axi_burst_wrapper` 架构优化
为解决原 `gemm_axi_wrapper` 逐拍 `ARLEN=0` 读取与单 32-bit 非合并写回带来的 AXI 握手放大开销，新增 [`rtl/gemm_axi_burst_wrapper.v`](rtl/gemm_axi_burst_wrapper.v)（保持与 `0x43C00000` 寄存器空间及 `gemm_tiled_wide` 完全兼容）：
1. **读通道 64B Cache-Line 突发预取（`ARLEN=7`, 8×64-bit）**：在内部维护双 32B/单 64B 对齐行缓存（64-byte line），对顺序步进（含 `K=197`、`K=768` 等非 64B 对齐矩阵行首跨边界拼接）实现命中单拍流式喂入，显著降低 `AR` 事务与总线等待周期。
2. **写通道双 INT32 写合并与在途写流水（Write Coalescing + Out-of-Order/Outstanding BRESP）**：将相邻偶/奇 INT32 输出元素打包为单次 64-bit `WSTRB=8'hFF` 写事务，并支持最多 16 个在途未完成 `BRESP`（`STATUS.done` 仍严格等待全部 `BRESP` 返回且读通道空闲后置位）。
3. **AXI 读写错误锁存（Review 修复）**：在 `R` / `B` 握手时锁存 `RRESP[1]` 或 `BRESP[1]` 至 `axi_err_sticky`，与 `core_error` 合并映射至 `STATUS.error`（bit 2），下次写 `CTRL.start` 时清除；带错误的 64B 读突发完成全部 8 beat 排空后不置位 `line_valid`，防止脏行进入行缓存。

### 1.2 XSim 消融对比（同测试平台、同真实量化向量 `deit_b0_qk` `197×64×197`）
测试脚本：[`test_gemm_axi_burst.tcl`](test_gemm_axi_burst.tcl) / [`sim/tb_gemm_axi_burst.sv`](sim/tb_gemm_axi_burst.sv) 与基线 [`test_gemm_axi_p64.tcl`](test_gemm_axi_p64.tcl) 对照：

| 配置 / 用例 | 矩阵与分块 (`M×K×N`, `T`) | 总周期数 (Cycles) | `load` 周期 | `comp` 周期 | 重叠 (`overlap`) | AXI `AR` / `AW` 次数 | 加速比 & 精度校验 |
|---|---|---|---|---|---|---|---|
| 边界：`unaligned_64B_cross` (`gemm_axi_wrapper`) | `17×33×19` (`16×16×16`) | `2,669` | - | - | - | - | 基线（1.00×） |
| 边界：`unaligned_64B_cross` (`gemm_axi_burst_wrapper`) | `17×33×19` (`16×16×16`) | **`2,093`** | `1,382` | `1,326` | `982` | `AR=110`, `AW=179` | **1.28×**，0-LSB 一致 |
| 真实向量：`gemm_axi_wrapper`（基线） | `197×64×197` (`32×32×64`) | `174,236` | `62,256` | `53,584` | `58,052` | `AW=38,809`（单元素） | 基线（1.00×），38,809 点 0-LSB |
| 真实向量：`gemm_axi_burst_wrapper`（优化） | `197×64×197` (`32×32×64`) | **`98,167`** | `60,087` | `53,584` | `55,129` | **`AR=4,719`, `AW=19,797`** | **1.77× 算子级加速**；`AW` 减半 **1.96×**；38,809 点 **0-LSB 一致** |
| 错误注入：`err_inj_rd_beat3` | `8×8×8` (`8×8×8`) | - | - | - | - | `AR=3`, `AW=32` | 第 1 笔读突发 beat 3 注入 `SLVERR`，排空后 `STATUS=0x6`（`done=1, error=1, busy=0`） |
| 错误注入：`err_inj_wr_last_bresp` | `8×8×8` (`8×8×8`) | - | - | - | - | `AW=32`, `BRESP=32` | 第 32 笔写 `BRESP` 注入 `SLVERR`，排空后 `STATUS=0x6`（`done=1, error=1, busy=0`） |
| 清错恢复：`err_clear_next_start` | `8×8×8` (`8×8×8`) | - | - | - | - | - | 下次启动清除 sticky error，`STATUS=0x2`，64 点 **0-LSB 一致** |

> 验证命令输出：`AXI_BURST_ALL_PASS`（已核实移除调试打印及合入 AXI 错误锁存后重跑通过）。

### 1.3 完整 12 层 DeiT-Tiny 裸机权重打包与 C 运行时调度栈
1. **权重/偏置与量化参数打包器**：[`vit_z7035/export_vit_runtime.py`](../vit_z7035/export_vit_runtime.py) 与单元测试 [`vit_z7035/tests/test_runtime_export.py`](../vit_z7035/tests/test_runtime_export.py)：
   - 将完整 12 层 DeiT-Tiny 量化参数与 64B 对齐张量打包为 `mypaper/build/deit_tiny_weights.bin`（**`5,994,624` bytes / `5.99 MB`**，共 **`202`** 个对齐张量，已通过 `.gitignore` 排除大二进制追踪），并自动生成 C 布局头文件 [`sw/vit_model_layout.h`](sw/vit_model_layout.h)。
   - `python -m unittest discover -s tests -v` **11/11 全部通过**（`12.305 s`，含新增的 C 调度计数与栈占用回归测试 `test_c_runtime_dispatch_and_stack_usage`）。
2. **ARM 裸机 12 层前向运行时**：[`sw/vit_deit_runtime.h`](sw/vit_deit_runtime.h) 与 [`sw/vit_deit_runtime.c`](sw/vit_deit_runtime.c)：
   - 端到端编排 Patch Embed（1）+ 12 层 Transformer Block（每层 QKV、3 头 `Q@K^T` 与 `A@V`、Proj、FC1、FC2 共 10 次 GEMM）+ Cls Head（1），总计调度 **`122` 次 GEMM（`0x43C00000`）+ `73` 次 SFU（`0x43C10000`）**，含片内 Requantize 缩放回 `INT8` / `Q7.8` 与逐算子周期性能计数器统计。
   - **栈占用优化（Review 修复）**：移除注意力循环中的三个栈上局部数组（原 `3 × 197 × 64 × 4 = 151,296 B`），改为分阶段复用 `ctx->mlp_buf`（`>= 197 × 768` float）。实测 `-O2 -Wall -Wextra -Werror -DVIT_SYNTAX_CHECK -fstack-usage` 下 `vit_deit_tiny_infer` 栈占用为主机 GCC（MinGW 10.0.0）**`272` B**、MicroBlaze GCC **`128` B**（0 错误、0 警告）。
   - **调度回归测试**：新增 [`sw/test_vit_deit_dispatch.c`](sw/test_vit_deit_dispatch.c)，在主机 GCC 下配合 `-DVIT_SYNTAX_CHECK` 模拟寄存器与全零缓冲区执行一次完整前向调度，校验返回值为 `0` 且 `gemm_calls=122`、`sfu_calls=73`。该测试仅验证调度计数与栈占用，**不验证硬件数值或板端性能**。
   - **当前检查边界**：本机仅含主机 MinGW GCC 与 MicroBlaze GCC（未发现 ARM `arm-none-eabi-gcc`），待在 Vitis 导入 `vit_soc_v2.xsa` 创设 Zynq ARM Cortex-A9 BSP 工程后完成链接与实板运行。

---

## 二、选项 2：Roofline 拐点扩展、OOC Pareto 对比与 `vit_soc_v2` 全系统实现

### 2.1 解析 Roofline 扩展扫描（[`vit_z7035/pareto_roofline.py`](../vit_z7035/pareto_roofline.py)）
在原 `32×32×64 (P=8/16/32/64)` 基础上纳入 **`64×32×64 (P=64)`** 与 **`32×32×128 (P=128)`**（`100 MHz` 解析代价模型）：

| 并行度 `P` | 分块 (`TM×TK×TN`) | `BW=2 B/clk` 周期 / FPS | `BW=4 B/clk` 周期 / FPS | `BW=8 B/clk` 周期 / FPS | 片外GEMM读流量 `Bus(MB)` |
|---|---|---|---|---|---|
| `P=64` | `32×32×64` | `36,175,992` / `2.76 FPS` (`Memory-Bound`) | `28,420,700` / `3.52 FPS` | `27,577,048` / `3.63 FPS` | `64.81 MB` |
| `P=64` | **`64×32×64`** | **`30,190,251`** / **`3.31 FPS`** (`+19.9%` vs 上行) | `28,434,783` / `3.52 FPS` | `27,581,403` / `3.63 FPS` | **`45.70 MB`**（降低 **29.5%**） |
| `P=128` | `32×32×128` | `30,916,560` / `3.23 FPS` (`Memory-Bound 2.21x`) | `21,144,918` / `4.73 FPS` (`1.11x`) | `19,356,771` / `5.17 FPS` (`12.95 GOPS`) | `56.95 MB` |

> 可见：在 Zynq HP 口实际有效低带宽/高延迟受限场景（`BW=2 B/clk`）下，增大 M 维瓦片至 `64×32×64 (P=64)` 直接将片外读流量从 `64.81 MB` 压低至 `45.70 MB`（较 `16×16×16` 的 `161.76 MB` 减少 **3.54×**），理论周期甚至略优于受限于带宽的 `P=128 (32×32×128)`；而 `P=128` 需 `BW >= 4–8 B/clk` 才能释放计算并行收益。

### 2.2 Vivado OOC 布局布线扩展实测（[`impl_scale_opt.tcl`](impl_scale_opt.tcl), `xc7z035ffg676-2`, 100 MHz）

| OOC 核心配置 | Slice LUTs | LUT as Memory | Slice FF | BRAM36 | DSP48E1 | WNS (ns) | WHS (ns) | Failing EP | 无向量功耗 (W) |
|---|---|---|---|---|---|---|---|---|---|
| `p64_t64x32x64` (`64×32×64, P=64`) | `15,791 (9.19%)` | `9,976 (14.17%)` | `3,795 (1.10%)` | `0` | `66 (7.33%)` | **`+0.259`** | `+0.052` | `0` (`88,933`) | `0.393` (`Dyn 0.193 + Stat 0.200`) |
| `p128_t32x32x128` (`32×32×128, P=128`) | `21,763 (12.66%)` | `10,656 (15.14%)` | `5,160 (1.50%)` | `0` | `130 (14.44%)` | **`+0.308`** | `+0.051` | `0` (`150,845`) | `0.547` (`Dyn 0.346 + Stat 0.201`) |

### 2.3 全系统 SoC：`vit_soc_v2` vs `vit_soc_p64` 布局布线对比（[`build_vit_soc_v2.tcl`](build_vit_soc_v2.tcl)）
基于功耗效率、片外读流量减少 29.5% 与 100 MHz 时序收敛权衡，全系统 [`build_vit_soc_v2.tcl`](build_vit_soc_v2.tcl) 采用 **PS7 + `gemm_axi_burst_wrapper`（`MAX_TM=64, MAX_TK=32, MAX_TN=64, P=64`）@ `HP0` (`0x43C00000`) + `sfu_axi_wrapper`（`MAX_LEN=256`）@ `HP1` (`0x43C10000`)**，已导出硬件平台 `build/vit_soc_v2/vit_soc_v2.xsa`（`252,410` bytes）：

| 全系统配置 (`xc7z035ffg676-2`, 100 MHz) | GEMM 核与瓦片 | Slice LUTs | LUT as Memory | Slice FF | BRAM36 | DSP48E1 | WNS (ns) | WHS (ns) | Failing EP | 总功耗 / PL 动态 (W) |
|---|---|---|---|---|---|---|---|---|---|---|
| `vit_soc_p64`（上版本） | `gemm_axi_wrapper` (`32×32×64, P=64`) | `14,830 (8.63%)` | - | `6,163 (1.79%)` | `0.5 (0.10%)` | `74 (8.22%)` | `+0.306` | `+0.047` | `0` | `1.912` / `0.160` |
| **`vit_soc_v2`（本版本）** | **`gemm_axi_burst_wrapper` (`64×32×64, P=64`)** | **`20,437 (11.89%)`** | `10,502 (14.92%)` | **`8,193 (2.38%)`** | `0.5 (0.10%)` | **`74 (8.22%)`** | **`+0.244`** | **`+0.053`** | **`0` (`109,040`)** | **`1.908`** / **`0.157`** |

> 关键结论：`vit_soc_v2` 在维持相同 `74` DSP、`0.5` BRAM36 占用与更低 PL 动态功耗（`0.157 W`）的前提下，用仅 `+3.26%` 全片 LUT（`11.89%` 总占用）同时落地了 **AXI4-Burst/写合并（XSim 单算子 `1.77×` 加速）** 与 **`64×32×64` 大瓦片（理论片外 GEMM 读流量降低 `29.5%`）**，100 MHz 全系统时序零违例。

---

## 三、证据边界声明

1. `gemm_axi_burst_wrapper` 的 `1.77×` 加速比与 AXI `AR`/`AW` 事务统计来自 **Vivado XSim 2025.2 行为仿真**（真实量化权重激活 `197×64×197` 用例），实际 DDR3 控制器突发延迟尚待实物开发板实测。
2. `p64_t64x32x64`、`p128_t32x32x128` 与 `vit_soc_v2` 的资源、时序及功耗指标来自 **Vivado 2025.2 布局布线报告（`xc7z035ffg676-2`）** 与 **无向量活动传播功耗估算**，尚未生成最终带引脚/DDR 约束的 `.bit` 并上板实测。
3. `sw/vit_deit_runtime.c` 已通过 GCC `-fsyntax-only -Wall -Wextra -DVIT_SYNTAX_CHECK` 静态编译校验，尚未在 Vitis Cortex-A9 BSP 下生成 `.elf` 并执行实板端到端推理与 ImageNet-1k 准确率实测。
