# 近期论文与开源基线接入审计

检索日期：2026-11-04。本轮为定向检索，不声称穷尽所有最新工作。

| 工作 | 已核查证据 | 与本项目关系 | 接入决策 |
|---|---|---|---|
| FlexViT，2026 | https://arxiv.org/abs/2606.31938 ，作者标注 FPL 2026 accepted；https://github.com/gicLAB/FlexViT | PYNQ-Z2、INT8 GEMM、输入/权重复用切换、深度优先分块；与拟议方向直接重叠 | 已下载；SystemC/SECDA-TFLite依赖，未找到仓库许可证；未编译或改编 |
| UbiMoE，2025 | https://arxiv.org/abs/2502.05602 ，https://github.com/DJ000011/UbiMoE 自述 ISCAS2025 HLS实现 | 面向 MoE，任务与当前稠密矩阵乘不同 | 文献候选，未本地复现 |
| An FPGA Accelerator for Vision Transformer with Quantization and LUT-Based Operations，2026 | https://globals.ieice.org/en_transactions/information/10.1587/transinf.2025PAP0003/_f | 量化、非线性 LUT 实现 | 本轮未核实官方代码，不能当作可复现基线 |
| HG-PIPE，ICCAD2024 | https://arxiv.org/abs/2407.17879 ，https://github.com/hguq/HG-PIPE | 作者提供模块化 HLS 矩阵乘、缓存和数据流代码；MIT许可明确 | 选取真实 Matmul 模板接入，缩小参数适配 XC7Z035；并非最新论文或完整模型复现 |

## 原创性影响

FlexViT 已涉及动态复用选择和减少部分和片外传输。因此“逐层选择输入/权重复用”或“深度优先分块”本身不能直接成为本论文的新颖性主张。下一步必须比较其约束、搜索空间和代价模型，并通过相同平台与相同算子边界测试明确增量。

## 固定源码版本

- HG-PIPE：19d74e851722b6a1587888cc3ee59567be04625d；原始代码位于 third_party/HG-PIPE；MIT License，Copyright (c) 2024 hguq。保留原许可证及仓库，未修改上游。
- FlexViT：9884b9021c7bf73aa7de0152c37e308647ba6498；位于 third_party/FlexViT。未确认许可证，保留为审阅材料，不纳入编译。

## 新增算子基线

hls/hg_matmul.cpp 直接包含上游 src/matmul.h，实例化动态权重 Matmul。T=4、CI=8、CO=4、TP=1、CIP=COP=2，INT8输入/权重，INT32输出，BRAM权重缓存，启用DSP乘法。这是4×8乘8×4的完整小矩阵，不是任意形状分块调度器。

输入按每行两个通道打包；权重按输出通道块、输入通道块打包，每拍四个INT8；输出每拍两个INT32。无需修改现有 matmul_serial 接口。矩阵维度当前编译期固定，非整块适配尚未实现。

测试 hls/hg_matmul_tb.cpp 使用独立64位整数参考，覆盖零值、负极值乘负极值、正负极值及确定性混合符号四组输入。原串行Verilog仍保留，不以不同存储接口或不同矩阵形状的数字直接计算加速比。

复现命令：在 mypaper 目录运行 C:/AMDDesignTools/2025.2/Vitis/bin/vitis-run.bat --mode hls --tcl hls/run_hg.tcl 。脚本依次执行C仿真、HLS综合、Verilog协同仿真；最终状态以本地报告为准。仅为算子测试，不涉及Vitis ARM应用或板测。

## 状态边界

VERIFIED：原仓库与提交号、HG-PIPE许可、实际矩阵乘模板接入，C仿真四组正确；2026-11-04完成HLS综合及Verilog C/RTL协同仿真，工具报告PASS，退出码0。HLS估计49周期、4 DSP、1 BRAM_18K、1360 LUT、779 FF；这些是小矩阵配置的HLS估计，尚非布局布线或板测结果。上游dataflow非规范形式警告仍存在，此配置协同仿真通过不证明所有参数组合正确。
UNVERIFIED：作者端到端性能在本机复现、ImageNet准确率、XC7Z035板上频率和功耗、最新工作检索完整性。
AUTHOR_INPUT_NEEDED：当前无需用户补充即可继续算子级开发。FlexViT若需复制/改编代码，应先确认适用许可。

Verilog协同仿真实际报告：单次延迟52周期，启动间隔53周期，4次执行总计211周期；与HLS的49周期估计区分记录。生成RTL已通过hls/add_hg_to_vivado.tcl加入mypaper源码集，保留现有系统顶层；尚未连接到DMA。
