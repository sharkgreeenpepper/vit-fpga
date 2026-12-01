# 存储约束下的三路消融对照（缓存复用与并行度分离）

2026-11-26，Vivado/XSim 2025.2，`xc7z035fbg676-2`。全部数据为行为仿真结果，非真实 DDR 或板测数据。原始日志：`ablation_test.log`。

## 实验目的

此前 `MEMORY_MODEL.md` 中的对照同时存在三个变量差异（片上缓存复用、打包请求粒度、MAC 并行度），无法分离各自贡献。本实验新增同缓存、同打包接口的单 MAC 串行对照 `rtl/matmul_serial_cached.v`，在完全相同的 `operand_memory_model`、输入数据、计时起止事件及总读字节数下，与无缓存单 MAC 串行核（`matmul_serial_wait`）和 HG-PIPE 四路核（`hg_top`, `P=2`）进行三路消融。

## 三路配置定义

| 核心 | 乘法路数 | A/B 单包字节 | 总读字节 | 片上复用 | 访存/计算重叠 |
|---|---:|---:|---:|---|---|
| `matmul_serial_wait` | 1 MAC/cycle | 1B / 1B | `2*M*N*K` | 无 | 无 |
| `matmul_serial_cached` | 1 MAC/cycle | 2B / 4B (`P=2`) | `M*K + K*N` | 有（全片上缓存） | 有（解耦装数与计算） |
| `hg_top` (`P=2`) | 4 MAC/cycle | 2B / 4B (`P=2`) | `M*K + K*N` | 有（HG-PIPE 内部缓存） | 有（HLS DATAFLOW） |

## 验证结果（5 组全通过，Vivado 退出码 0）

| M×K×N | BW (B/clk) | 额外延迟 | 无缓存串行 | 同缓存单 MAC | HG-PIPE 四路 | 缓存+打包收益 (`serial/cached1mac`) | 并行度增量 (`cached1mac/hg4mac`) | 读取字节 (`serial / cached / hg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4×8×4 | 1 | 1 | 912 | 188 | 138 | 4.85× | 1.36× | 256 / 64 / 64 |
| 4×8×4 | 2 | 1 | 912 | 164 | 107 | 5.56× | 1.53× | 256 / 64 / 64 |
| 4×8×4 | 4 | 1 | 912 | 156 | 99 | 5.85× | 1.58× | 256 / 64 / 64 |
| 4×8×4 | 2 | 3 | 1424 | 196 | 153 | 7.27× | 1.28× | 256 / 64 / 64 |
| 8×16×8 | 2 | 1 | 7232 | 1140 | 493 | 6.34× | 2.31× | 2048 / 256 / 256 |

## 初步观察与边界

1. **主要收益来自缓存复用与打包**：在 5 组配置中，仅引入缓存复用与 `P=2` 打包（保持 1 MAC/cycle 不变）即可将总周期降低 4.85×～7.27×，并将输入读取字节数缩减至原来的 1/4（4×8×4）和 1/8（8×16×8）。
2. **带宽/延迟约束显著抑制并行度增量**：在相同缓存与打包供数下，将计算并行度从 1 MAC 增至 4 MAC（HG-PIPE），小矩阵 4×8×4 仅获得 1.28×～1.58× 增量加速（高延迟 `LAT=3` 时进一步跌至 1.28×）；而在计算访存比更高的 8×16×8 上增量提升至 2.31×，仍显著低于理想 4×。
3. **结论边界**：本实验为行为级共享服务模型仿真，未包含真实 BRAM/DDR 控制器、输出写回带宽、综合/布局布线资源差异与时序频率差异；`matmul_serial_cached` 尚未独立综合，其寄存器/BRAM 资源占用尚待后续统一流程统计。

## 复现入口

- RTL：`rtl/matmul_serial_cached.v`
- Testbench：`sim/tb_ablation_memory.sv`
- 脚本：`test_ablation.tcl`（独立建于 `build/ablation_*`，不修改 `mypaper.xpr` 系统顶层）
- 复现命令：在 `big/project/mypaper` 目录执行：
  `C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat -mode batch -source test_ablation.tcl -log ablation_test.log -journal ablation_test.jou`
