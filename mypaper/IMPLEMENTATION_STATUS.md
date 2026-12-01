# 回环模块实现记录

2026-11-04：Vivado 2025.2 新进程未显式设置许可证环境变量，成功获得 xc7z035 综合和实现授权。

implement_loopback.tcl 完成综合、优化、布局、布线及报告，进程退出码 0。目标器件 xc7z035fbg676-2。生成 axis_loopback_routed.dcp。

当前是假设 100 MHz、输入输出最大延迟 2 ns 的 OOC 模块实验。报告 setup slack 4.648 ns、hold slack 0.011 ns。由于未指定模块边界 HD.PARTPIN_LOCS，Vivado 明确提示边界布线与接口时序不准确；不能据此声称整板或集成系统达到 100 MHz。整合 PS/DMA 后必须重新验证时钟、接口和完整时序。

未生成 bitstream，未下载板卡。PS DDR、DMA、整数矩阵乘核心、DeiT 模型及板上性能验证仍待完成。
