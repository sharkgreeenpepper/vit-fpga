# 第一阶段执行记录

状态：进行中，未完成硬件基线。

已检查：Vivado/Vitis 安装目录 C:/AMDDesignTools/2025.2；用户工程 mypaper 的 part 为 xc7z035fbg676-2。尚未运行工具确认许可证与器件支持。手册 FFG676 与工程 FBG676 的差异仍待官方配置或实物核对。

软件：baseline.py 提供 INT8 输入、INT32 输出的分块整数参考。内部使用 INT64 检查溢出，在每个 K 分块边界拒绝超出 INT32 的结果；不模拟块内每次 MAC 的溢出行为，不是量化 DeiT 模型。

测试：python -m unittest discover -s tests，必须在本目录运行。覆盖极值、随机、非整块、零值及最终累加溢出。

审计：small 目录未搜索到 .v/.sv/.csv/.log 文件。不能因此断言其他位置不存在源码。Tiny_LeViT README 已声明功能限制，不作黄金参考。

待完成：官方权重与校验值、FP32推理、校准/评估分离、定点网络路径、AXI DMA回环、矩阵乘硬件、仿真、综合、时序、板测、代价模型与近期文献对比。当前无准确率、FPS、功耗或优化收益数据。
