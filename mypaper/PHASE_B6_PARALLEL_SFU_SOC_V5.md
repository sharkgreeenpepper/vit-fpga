# 阶段 B6 ｜ vit_soc_v5 并行非线性算子与双 HP 读通路

AX7Z035B 上两次独立烧录，均通过 15 项算子的逐轮 0-LSB 比对。按 175 MHz 实板计数器加权，含写回尾部的 PL+DDR3 吞吐估计为 **7.36 FPS**。该值不含 PS 端完整推理流程。

## 研究问题与口径

[B5](PHASE_B5_BURST_P128_SOC.md) 的 57.0% 来自 36 次融合 QKᵀ → Softmax 和 25 次独立 LayerNorm 在 PL+DDR3 算子加权周期中的占比。分子包括 QKᵀ 的矩阵乘、读写、反压和重叠。B6 保留 B5 的核心周期口径做纵向比较，同时新增统计至最后写响应排空的总周期。两个口径分别计算，避免用估算尾部替代寄存器读数。

## 硬件与软件接口

- [GEMM](rtl/gemm_tiled_dual.v) 保留 P=128、64×32×128 瓦片和 DSP48E1 MAC。A 与 B 独立发起请求，独立维护行、子拍和剩余字节，全部返回后才发布计算 Bank。[融合封装](rtl/gemm_sfu_burst_wrapper_v2.v) 通过 HP0 读 A、写 C，通过只读主口 `M_AXI_B` 连接 HP2 读 B。每个读引擎最多 8 笔在途。三条 HP 口共享 PS DDR 控制器。
- [Softmax](rtl/sfu_softmax_par8.v) 在 Requant 输出写入时逐行更新最大值。沿 N 维分片收齐后，两个 Bank 交替接收和读出 M 维瓦片。每个 Bank 按列低 3 位分成 8 路，分组读取、流水乘 378193、查 UQ0.16 表、移位并屏蔽尾部。单路累加 21 位，四路部分和 23 位。分母至少 65535，故可从余数 32768 开始，8 拍基 4 恢复除法得到 `floor(2^31 / sum_e)`，四路乘法和舍入输出 UQ0.15。
- `ONLINE_FLASH=0` 是严格默认值。设为 1 时按新最大值更新历史分母，旧和乘指数并在 Q16 舍入，分子仍使用最终最大值。该开关只消融在线归一化，保留行缓存和第二遍分子计算。它没有融合后续 AV，也未用于板测。
- [LayerNorm](rtl/sfu_layernorm_vec4.v) 用两个行 Bank 重叠接收和处理。四路并行累加行和、计算差平方与仿射变换。行均值按符号向零截断，方差、整数平方根、倒数、两次舍入及饱和沿用 [Python 参考](../vit_z7035/sfu_fixed.py)。方差和仿射阶段可逐拍处理 4 个元素，行级除法和开方仍为迭代逻辑。
- [独立 SFU](rtl/sfu_axi_burst_wrapper_v2.v) 使用 HP1。LayerNorm 输入允许跨 64 B 缓存行取数，参数按半字预装。独立 Softmax 使用逐元素输入、四路输出，GELU 保留标量流水线。[打包和突发引擎](rtl/b6_burst.v) 跨行保留未满拍的数据，每拍按字节生成 WSTRB，最多合并 8 拍。A/B 允许字节偏移，INT32 输出要求 4 字节对齐，INT16 张量要求 2 字节对齐。
- 发生 RRESP/BRESP 错误时停止新工作，保留已拉高的 AXI VALID 直到握手，排空已接收的传输，清空计算与暂存状态后返回 `STATUS=0x6`。已写入 DDR 的内容不回滚，软件须弃用出错任务的输出。

### 计数器

GEMM 基址 `0x43C00000`，SFU 基址 `0x43C10000`。沿用 B5 的控制地址，任务运行中忽略配置写入。新增 GEMM 寄存器均为 32 位只读计数，启动时清零，完成后保持。超长任务需考虑 32 位回绕。

| 偏移 | 计数 | 解释 |
|---|---|---|
| `0x24/0x28` | core | GEMM 核周期，低字在前。独立 SFU 同地址为该封装总周期 |
| `0x50` | service | Mode 2 的 Softmax 处理状态周期，含流水线填充和收尾，扣除输出阻塞 |
| `0x54` | blocked | Softmax 输出有效且打包器未就绪的周期 |
| `0x58` | overlap | service 与 GEMM busy 同时成立的周期 |
| `0x5C` | wall | active_job 周期，覆盖读写排空和融合尾部。测试台从 host_start 开始多计一拍 |

service 与 blocked 互斥，overlap 是 service 的子集。GEMM busy 含加载和排空，overlap 不能解释成 MAC 与指数单元同时发射的拍数。全网汇总直接使用 wall，避免把重叠重复计入。

## Python 与 XSim 2025.2

[向量核回归](test_b6_vectors.tcl) 输出 `B6_VECTORS_PASS`。18 种长度覆盖 1 到 256 的边界、奇数尾部和整组长度，每种 6 行，共 8,514 个元素。包含正负极值、常量行、递增最大值、随机输入和周期性反压。严格 Softmax 和 LayerNorm 分别对 Python 逐元素 0-LSB。在线版本对[独立在线递推](../vit_z7035/gen_b6_vectors.py) 也逐元素一致，但相对严格 Softmax 有 **1,531** 个不同元素。这是压力样本差异，不能据此推断 ImageNet 准确率。

两套 AXI 测试台使用 `RD_LAT=26, WR_LAT=12`。PS DDR 仲裁、刷新和物理时序由实板另行验证。

[独立 SFU 测试台](sim/tb_sfu_axi_burst_v2.sv) 输出 `B6_SFU_ALL_PASS`。输入、输出均取 8 字节边界后偏移 6 字节的位置，gamma 和 beta 分别偏移 2、60 字节。Block-0 的 227,929 个结果和相邻金丝雀均通过。补测了 13×5 奇数行、单元素完成时序、非法参数、持续与预取 DECERR、LayerNorm 写 SLVERR 及无全局复位重启。

| 算子 | 形状 | 总周期 | 核周期 | AR / AW |
|---|---|---:|---:|---:|
| LayerNorm | 197×192 | 49,878 | 49,311 | 1,197 / 1,183 |
| Softmax | 197×197 | 43,829 | 43,800 | 1,213 / 1,213 |
| GELU | 197×768 | 170,272 | 170,249 | 4,729 / 4,729 |

[融合测试台](sim/tb_gemm_sfu_burst_v2.sv) 使用独立的 HP0 和 HP2 响应队列，基址 A、B、C 分别为 `0x3`、`0x20005`、`0x60004`。断言检查两端口的地址归属和同拍读握手、4 KiB 边界、WLAST、写字节总数、C 两侧金丝雀、计数器和错误排空。Mode 0 逐项用测试台 DDR 字节重算，Mode 1/2 对照 [Python 黄金向量](../vit_z7035/gen_fused_golden_hex.py)，单元素和等值行使用解析结果。

`B6_FUSED_ALL_PASS` 覆盖 10 个正常任务、2 个非法参数和 3 个总线故障。HP0 读 DECERR、HP2 读 SLVERR、HP0 写 SLVERR 都在无全局复位下恢复。下表给出主要任务，周期从 DUT 寄存器读取。

| 模式与形状 | core | load | wall | service | blocked | overlap | HP0 / HP2 同拍读 |
|---|---:|---:|---:|---:|---:|---:|---:|
| INT32 197×64×197 | 73,527 | 17,236 | 73,551 | 0 | 0 | 0 | 3,907 |
| INT32 64×64×260 | 33,807 | 6,809 | 33,832 | 0 | 0 | 0 | 1,600 |
| GELU 64×64×192 | 24,593 | 4,203 | 24,629 | 0 | 0 | 0 | 1,386 |
| GELU 197×64×197 | 73,037 | 17,236 | 73,071 | 0 | 0 | 0 | 3,907 |
| Softmax 70×32×197 | 20,846 | 4,312 | 26,484 | 6,510 | 700 | 1,493 | 384 |
| Softmax 197×64×197 | 72,316 | 17,236 | 77,078 | 18,321 | 1,970 | 14,092 | 3,907 |
| Softmax 7×5×256，TM=3，等值且写反压 | 2,219 | 1,338 | 2,524 | 798 | 158 | 573 | 8 |

197×64×197 的 Mode 2 向 C 写回 77,618 B，发出 1,213 个 AW。另有三个连续 1×1×1 任务，INT32 和两次 GELU 的 wall 分别为 73、81、81 拍。回归中修复了半行指数和溢出风险、短行打包后 DONE 提前可见、跨任务完成标志残留三个问题。表中只列修复后的数据。

Python 在 `vit_z7035/` 下执行 `python -m unittest discover -s tests -v`，31 项通过。[B6 测试](../vit_z7035/tests/test_b6.py) 覆盖在线递推、阶段计数约束、XSDB 脚本、混用不同版本 XSA（含 `fabric_mhz.txt` 与 HWH 端口时钟核对）、运行日志完整性与 AFI 读队列校验、双目录回放隔离、非整字输出的长度与逐轮比对。这些单测不使用实物板。

## Vivado 2025.2 全系统实现

器件 `xc7z035ffg676-2`，沿用 AX7Z035B V2.0 的 DDR、Y15 风扇约束和 PS 初始化复位流程。综合使用 25,200 个 Slice LUT、17,134 个 FF、105 个 BRAM Tile 和 172 个 DSP。综合日志有 210 条普通警告，主要包括未用端口、寄存器裁剪及 AR 标签队列以寄存器实现，0 条严重警告，0 个错误。BD 的 PS HP ID 宽度提示来自 1 位主口和 6 位 PS 口，主口固定使用 ID 0。

### 布线后结果

[板级约束](constraints/ax7z035b_vit_soc_v3.xdc) 和 MMCM 生成时钟生效，PS FCLK0 为 100 MHz，PL 为 **175.000 MHz**，周期 5.714 ns。首选频率收敛，未运行 150 MHz 保底档。

| 指标 | 布线后报告 |
|---|---:|
| Slice LUT / 其中 LUTMem | 22,413（13.04%） / 768 |
| Slice FF | 17,150（4.99%） |
| BRAM Tile / DSP48E1 | 105（21.00%） / 172（19.11%） |
| WNS / WHS / WPWS | +0.138 / +0.050 / +2.089 ns |
| 建立 / 保持 / 脉宽违例端点 | 0 / 76,659，0 / 76,659，0 / 18,903 |
| 无约束内部端点 / 布线错误 | 0 / 0 |
| 已布线 / 需布线网络 | 46,039 / 46,039 |

依据 `build/soc5_175/vit_soc_v5_{routed_timing,routed_util,route,routed_power}.rpt`。无向量功耗估算为片上总计 **2.959 W**，其中动态 2.728 W（含 PS7 1.553 W）、静态 0.231 W。Vivado 置信度 Medium，`Power 33-332` 提示高扇出复位网的推定有效时间可能过长。未导入开关活动文件，未用功率计实测整板功耗。

| 本地交付文件 | 字节 | SHA-256 |
|---|---:|---|
| `vit_soc_v5.bit` | 4,805,420 | `33e581d6294f9bd67e83f1cbfd39bc889166ebb03b21fb903ae1877cab90c1ec` |
| `vit_soc_v5.xsa` | 1,308,019 | `b13d11cce7b8e7e84d36491bc605489e8983a4d4ccf1b1b3a57067f276cf701a` |

板测前核对 XSA 中的比特流和 `ps7_init.tcl` 与导出文件逐字节一致。以上哈希仅标识本次产物，重新构建会改变时间戳。

## AX7Z035B V2.0 实物板

使用 [板测脚本](board_bench_vit_soc_v5.py) 通过 JTAG 下载上述 175 MHz 比特流。初次全量运行中 LayerNorm 在 20,000 次轮询后仍忙。仅复位 PL 能恢复完成信号，但随后一次回读中独立 GELU 整体错开 32 个半字，空闲 HP1 的 `0xF800900C` 仍为 2。两次异常结果均弃用。现于烧录前执行 `rst -system`、保持 PL 复位并隔离电平转换，在初始化后检查 HP0/1/2 的读队列。若任一非空或 XSDB 未正常运行至结束标志则拒绝汇总。

下表采用修正后首次完整运行。三处 DDR3 地址读写通过，Mode 1 的 K=0 和 Mode 2 的 N=257 均返回 0x6。15 项共 43 轮，每轮单独保存快照，比对 **2,664,151 个元素，差异为 0**。对齐填充字节不计入比较。非对齐、金丝雀和总线注错的证据来自 XSim。表中周期按轮次取均值并显示至整数，独立 SFU 的总周期含参数预装和写回。

`deit_attn_qk` 使用由 DeiT-Tiny 权重重新导出的 Block-0 向量，并以 NumPy INT32 点积复算。3 项独立 SFU 使用同一权重和合成输入生成的 Block-0 向量。其余 11 项使用确定性矩阵，包括融合 QKᵀ 压测，未将 15 项串联成分类任务。

| 任务 | M×K×N 或行×列 | 轮次 | load | core | 总周期 | 差异 |
|---|---|---:|---:|---:|---:|---:|
| `smoke_17x33x131` | 17×33×131 | 1 | 1,791 | 5,098 | 5,132 | 0 |
| `deit_patch_embed` | 196×768×192 | 3 | 180,628 | 436,756 | 436,794 | 0 |
| `deit_attn_qkv` | 197×192×576 | 3 | 127,225 | 367,025 | 367,063 | 0 |
| `deit_attn_qk` | 197×64×197 | 3 | 18,910 | 75,314 | 75,353 | 0 |
| `deit_attn_av` | 197×197×64 | 3 | 24,933 | 64,081 | 64,119 | 0 |
| `deit_attn_proj` | 197×192×192 | 3 | 45,665 | 137,242 | 137,280 | 0 |
| `deit_mlp_fc1` | 197×192×768 | 3 | 162,030 | 459,277 | 459,315 | 0 |
| `deit_mlp_fc2` | 197×768×192 | 3 | 180,708 | 436,965 | 437,003 | 0 |
| `deit_cls_head` | 1×192×1000 | 3 | 62,778 | 63,020 | 63,059 | 0 |
| `fused_m1_qk_197x64x197` | 197×64×197 | 3 | 18,146 | 74,109 | 74,154 | 0 |
| `fused_m1_fc1_197x192x768` | 197×192×768 | 3 | 162,585 | 459,125 | 459,171 | 0 |
| `fused_m2_qk_197x64x197` | 197×64×197 | 3 | 18,687 | 72,466 | 78,534 | 0 |
| `sfu_b0_ln_197x192` | 197×192 | 3 | — | 52,438 | 53,008 | 0 |
| `sfu_b0_sm_197x197` | 197×197 | 3 | — | 50,653 | 50,697 | 0 |
| `sfu_b0_ge_197x768` | 197×768 | 3 | — | 201,716 | 201,754 | 0 |

重新复位、烧录并执行第二次全量测试后，43 轮再次逐元素一致。两次运行的融合 wall 加权吞吐分别为 7.3632 和 7.3635 FPS。两组日志均用各自的回读快照离线核对，除回放标志和 XSDB 运行时间外，JSON 结果完全一致。两次复测不代表长期稳定性验证。

### 融合 QKᵀ → Softmax 分阶段读数

| 轮次 | core | service | blocked | overlap | wall |
|---|---:|---:|---:|---:|---:|
| 1 | 72,490 | 18,321 | 5,910 | 13,829 | 78,537 |
| 2 | 72,467 | 18,321 | 5,910 | 13,808 | 78,541 |
| 3 | 72,441 | 18,321 | 5,910 | 13,798 | 78,524 |

其余 GEMM 模式的 service、blocked、overlap 全为零。Mode 2 平均有 75.4% 的 service 与 GEMM busy 重叠。实板比 XSim 多 3,940 拍输出阻塞，平均 wall 比 core 多 6,068 拍。直接用 core 会漏掉这部分尾部。

### DeiT-Tiny 12 层算子加权

每帧按 Patch Embed 和分类头各 1 次，QKV、投影、FC1 和 FC2 各 12 次，QKᵀ 和 AV 各 36 次，LayerNorm 25 次累加。融合时以 Mode 1 FC1 替换 FC1 与 GELU，以 Mode 2 QKᵀ 替换 QKᵀ 与 Softmax。独立 SFU 始终取总周期。冒烟和 Mode 1 QKᵀ 不参与加权。

| 口径 | 周期 / 帧 | FPS | QKᵀ → Softmax 与 LayerNorm 占比 |
|---|---:|---:|---:|
| B5，150 MHz，融合 core | 46,080,394 | 3.255 | 57.0% |
| B6，175 MHz，融合 core | 23,544,972 | 7.433 | 16.71% |
| B6，175 MHz，未融合 wall | 27,900,133 | 6.272 | — |
| B6，175 MHz，融合 wall | **23,766,785** | **7.363** | **17.47%** |

同口径下 B6 的周期缩短至 B5 的 51.1%，计入提频后吞吐为 2.28 倍。Mode 2 的 core 从 419,622 降至 72,466 拍，LayerNorm 总周期从 447,082 降至约 53,008 拍。以完整写回计，B6 融合估计每帧 **135.810 ms**，跨过 7 FPS，尚未达到 10 FPS。当前 FC1、FC2 与 QKV 合计占融合 wall 约 64%。各项改动一起部署，数据不足以拆分双 HP、提频以外各单项优化的独立贡献。

FPS 由实板 PL+DDR3 算子计数加权推算，未计 PS 调度、数据重排、残差、预处理和分类后处理。没有测端到端分类帧率或 ImageNet 精度。

### PS-XADC

| 采样时刻 | 温度 °C | VCCINT V | VCCAUX V | VCCBRAM V | VCCPINT V | VCCPAUX V | VCCDDR V |
|---|---:|---:|---:|---:|---:|---:|---:|
| 执行前 idle | 31.50 | 0.9976 | 1.7966 | 0.9983 | 0.9946 | 1.7966 | 1.4890 |
| 执行后 load | 32.11 | 0.9983 | 1.7959 | 0.9983 | 0.9954 | 1.7966 | 1.4890 |

load 在最后一轮结果回读后采集。两个采样点无法反映持续满载温度、峰值电流或整板能耗。

## 复现实验

工具为 Vivado、XSDB 2025.2 和 Python。Windows 下从仓库根目录使用空闲盘符缩短工程路径。预先准备转换后的 DeiT-Tiny 权重 `vit_z7035/weights/deit_tiny_fb_in1k.npz`。生成向量时使用系统 Python，防止与 Vivado 内置 Python 混用。

```powershell
subst U: (Get-Location).Path
Set-Location U:\vit_z7035
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
python -m unittest discover -s tests -v
python sfu_fixed.py --weights weights/deit_tiny_fb_in1k.npz --export-sfu-hex ../mypaper/sim
python deit_tiny_quant.py --weights weights/deit_tiny_fb_in1k.npz --export-hex ../mypaper/sim
python gen_fused_golden_hex.py --out-dir ../mypaper/build/b6gold
python gen_b6_vectors.py ../mypaper/build/b6_vectors.hex
Set-Location U:\mypaper
$vivado = 'C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat'
& $vivado -mode batch -source test_b6_vectors.tcl
& $vivado -mode batch -source test_sfu_axi_burst_v2.tcl
& $vivado -mode batch -source test_gemm_sfu_burst_v2.tcl -tclargs build/b6gold
& $vivado -mode batch -source build_vit_soc_v5.tcl
python board_bench_vit_soc_v5.py --smoke-only
python board_bench_vit_soc_v5.py --all
python board_bench_vit_soc_v5.py --all --replay-log build/vit_soc_v5/board_bench.log
```

[构建脚本](build_vit_soc_v5.tcl) 优先使用 PS FCLK0 100 MHz 和 MMCM 输出 175 MHz。若实现后的 setup、hold 或脉宽检查失败，保留报告并改用 150 MHz 直连。可用 `-tclargs 150` 单独复跑。各档工程保存在 `build/soc5_<MHz>/`，只有通过时序检查才将交付文件导出到 `build/vit_soc_v5/`。板测需要独占开发板，会经 JTAG 复位系统、重配 PL、初始化 PS 和写入测试 DDR 区域。离线回放仅读取匹配的日志与各轮二进制快照，另存为 `*_replay_results.json`。构建目录、临时向量、权重和原始日志均不入库。
