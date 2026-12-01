# PS / DMA 回环集成

2026-11-04。当前设计 dma_system，顶层 dma_system_wrapper。

连接：PS GP0 -> AXI-Lite -> DMA，DMA MM2S/S2MM -> 双输入 AXI Interconnect -> PS HP0。DMA 数据流经 axis_stream_buffer 原样返回。全部 PL 逻辑使用 PS FCLK_CLK0 100 MHz。复位控制器已核对 C_EXT_RESET_HIGH=0，与 FCLK_RESET0_N 匹配。

DMA 采用非 SG 模式，32 位流宽度。寄存器基址 0x40400000，读写通道映射 0x00000000 至 0x3fffffff；软件必须在实际分配的 DDR 缓冲区操作，不能直接覆盖这个地址范围。

DDR 初始配置依据手册：MT41J256M16、32 位、533.333333 MHz，PS 参考时钟 33.333333 MHz。Vivado 选项名称为 MT41J256M16 RE-125。与实板料号、板级延迟参数及稳定性仍需核对和板测，不视为厂家验证配置。

第一轮自动连接错误已经修正：两个 DMA 主接口共用 HP0，回环模块使用标准 AXIS 接口元数据。修正后 validate_bd_design 未报告 ERROR/CRITICAL WARNING，仍有 AXI ID 宽度适配警告，应在完整仿真中核验。

dma_system_export.tcl 是修正后的连接导出。build_dma.tcl 为首次构建记录，不能单独作为最终正确重建入口；repair_dma.tcl 为一次性修复记录。完整可重复重建流程仍待整理。

修正后系统综合于 2026-11-04 15:37:45 完成，Vivado 返回 synth_design Complete，进程退出码 0。各 IP 使用独立综合，顶层资源报告不能作为完整系统资源统计，需在实现阶段链接 IP 检查点后统计。

尚未完成：PS/DMA 端到端仿真、系统实现与时序验证、Vitis应用、DDR板测、DMA板测、DeiT模型、矩阵乘核心与性能评估。未生成或下载系统 bitstream。
