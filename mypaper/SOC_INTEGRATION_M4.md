# M4：PS7 + GEMM 完整系统集成、布局布线时序收敛与驱动准备

2026-11-30，Vivado/XSim 2025.2，`xc7z035fbg676-2`（注：构建脚本 `build_gemm_soc.tcl` 支持通过 `-tclargs <part>` 一键切换器件封装，待实物确认是否为 `xc7z035ffg676-2` 后即可直接重建上板 bitstream）。

---

## 一、系统架构（`gemm_soc`）

采用 **PS7 GP0 (AXI4-Lite 控制) + PS7 HP0 (64-bit AXI4-Full 主端口直连 DDR3)** 的异构协同架构，相比原回环系统（`dma_system`）消除了单通道 32-bit DMA 反复搬运与 CPU 分块重排开销：

- **控制通路**：`PS7 M_AXI_GP0` → `AXI Interconnect` → `gemm_0/S_AXI_CTRL`（基址 `0x43C00000`，64 KB），包含矩阵维数 `M/K/N`、运行时分块 `cfg_tm/tk/tn`、DDR 基址 `A/B/C`、`CTRL/STATUS` 及 64 位硬件周期/装填/计算/重叠/字节计数器。
- **数据通路**：`gemm_0/M_AXI_MEM`（64-bit AXI4-Full Master）→ `AXI Interconnect` → `PS7 S_AXI_HP0`（映射 `0x00000000–0x3FFFFFFF`，1 GB DDR3）。
  - 读通道支持**任意字节非对齐地址**（跨 8 字节边界自动发起 2-beat INCR 突发并拼接移位），原生支持质数维度 `M/K/N=197` 而无需软件补零。
  - 写通道通过 `WSTRB`（`0x0F`/`0xF0`）向 DDR3 写入 INT32 结果，且 `STATUS.done` 严格等待所有写响应（`BRESP`）返回后才置位，确保 ARM 端数据一致性。
- **时钟与复位**：全部 PL 逻辑运行于 `PS7 FCLK_CLK0 = 100 MHz`，复位经 `proc_sys_reset` 同步。

---

## 二、AXI4 协议级仿真验证（`tb_gemm_axi`）

测试台 `sim/tb_gemm_axi.sv`（脚本 `test_gemm_axi.tcl`，日志 `gemm_axi_test.log`）完整模拟 AXI4-Lite 主端寄存器配置/轮询与 64-bit AXI4-Full 字节寻址 DDR3 从端，3 组端到端用例全部通过（`GEMM_AXI_ALL_PASS`，退出码 0）：

| 用例标签 | `M×K×N` | 分块 `T` | DDR 基址特点 | 总周期 | `load` | `comp` | `overlap` | 实读字节 (`A / B`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `unaligned_17x33x19` | `17×33×19` | `16×16×16` | 故意非对齐 (`0x1003`/`0x4005`) | 2,669 | 1,380 | 1,326 | 1,014 | 1,122 / 1,254 |
| `axi_deit_cls_head` | `1×192×1000` | `1×32×32` | 64B 对齐 | 74,938 | 74,688 | 12,852 | 15,762 | 6,144 / 192,000 |
| `axi_deit_attn_qk` | `197×64×197` | `32×32×32` | 质数行步长 197（奇数行全非对齐） | 291,507 | 76,524 | 174,148 | 75,631 | 88,256 / 88,256 |

- 所有写入 DDR3 数组的 INT32 输出均与 64 位独立整数参考逐元素完全一致；`axi_deit_attn_qk` 上乒乓双缓冲仍隐藏了 **98.8%**（`75,631 / 76,524`）的 AXI 读装填周期。

---

## 三、全系统布局布线结果（Post-Route Implementation）

由一键脚本 `build_gemm_soc.tcl`（日志 `gemm_soc_build.log`）完整执行 Block Design 构建、`validate_bd_design`、`synth_1`、`impl_1`（优化、布局、物理优化、布线）并导出硬件平台 `build/gemm_soc/gemm_soc.xsa`（进程退出码 0）：

### 1. 布局布线后全系统资源（含 PS7 互联与 `gemm_axi_wrapper`）
- **Slice LUTs**：6,092 / 171,900（**3.54%**，其中 LUT as Memory = 3,046）
- **Slice Registers (FF)**：2,498 / 343,800（**0.73%**）
- **Block RAM Tile (BRAM36)**：0 / 500（**0.00%**）
- **DSPs (DSP48E1)**：19 / 900（**2.11%**）

### 2. 布局布线后时序收敛（`FCLK_CLK0 = 100 MHz`）
- **结论**：`All user specified timing constraints are met.`
- **Setup**：0 Failing Endpoints，**WNS = +0.758 ns**，TNS = 0.000 ns
- **Hold**：0 Failing Endpoints，**WHS = +0.054 ns**，THS = 0.000 ns
- **Pulse Width**：0 Failing Endpoints，**WPWS = +4.232 ns**

### 3. 布局布线后无向量功耗估计（Vivado `report_power`，非板测功耗）
- **Total On-Chip Power**：1.793 W（其中 PS7 估计 1.533 W，PL Dynamic 约 0.047 W，Device Static 0.213 W）
- 注：此数值为 Vivado 无向量静态估算，不可作为真实板测功耗引用，上板后须以功率计实测替代。

---

## 四、Vitis ARM 裸机驱动与后续板测边界

- 已编写配套裸机测试程序 `sw/gemm_soc_test.c`（含 `Xil_DCacheFlushRange` / `Xil_DCacheInvalidateRange` 缓存一致性维护、寄存器配置、硬件计数器回读及 4 组 DeiT-Tiny 维度逐元素自检）。
- **未完成/需用户确认项**：尚未生成最终上板 `.bit`、未在 Vitis 中编译 `.elf`、未下载 AX7Z035B 实板验证 DDR3 稳定性与板上实测功耗/延迟。待确认芯片封装（`xc7z035ffg676-2` vs `xc7z035fbg676-2`）后，直接执行 `vivado -mode batch -source build_gemm_soc.tcl -tclargs <part>` 即可重建对应封装工程并生成 bitstream。
