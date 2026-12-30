# B7  ARM Cortex-A9 实板推理与独立训练样本校准

2026-12-30，在 AX7Z035B V2.0 上运行 DeiT-Tiny 224，batch=1。两张真实图片各自重新烧录，未融合与融合交替各 3 轮。**从 DDR 中的 patch 到 ARM 完成 Top-1，平均用时从 1715.33 ms 降到 1302.30 ms，提速 1.317×**。12 轮共 12,000 个 logits 都与相应的 [NumPy 量化参考](../vit_z7035/arm_reference.py) 数值相等。

## 实板结果

两张图按 ImageFolder 路径排序取前两张，均来自 `val/n01440764`。表内类别为从 0 开始的 ImageNet 索引。每行含 3 次推理，单张同模式各轮 logits 的 SHA256 相同。[图 293 逐轮记录](b7_00000293.json)和[图 2138 逐轮记录](b7_00002138.json)保存了原始 ticks、PL 计数、AFI 值、参考对比及输入和构建摘要。

| 验证图编号 | 模式 | 板端 / 量化参考 Top-1 | FP32 Top-1 | 相对 FP32 余弦 | 相对 FP32 SQNR (dB) | 平均 ms |
|---|---|---:|---:|---:|---:|---:|
| 00000293 | 未融合 | 0 / 0 | 391 | 0.971412 | 11.979 | 1715.319 |
| 00000293 | 融合 | 391 / 391 | 391 | 0.974129 | 12.728 | 1302.271 |
| 00002138 | 未融合 | 0 / 0 | 0 | 0.984717 | 15.161 | 1715.335 |
| 00002138 | 融合 | 0 / 0 | 0 | 0.986168 | 15.611 | 1302.330 |

图 293 的 FP32 前两名是 391 和 0。未融合的 Top-1 与 FP32 有差异，这一差异在同口径软件模型中也出现。两种路径使用相同的 FC1 权重，但偏置与重定标的舍入位置不同。余弦与 SQNR 用 [Python 浮点参考](../vit_z7035/deit_tiny_quant.py) 的 1,000 维输出作基准，SQNR 取 `10 log10(Σref² / Σ(ref−board)²)`。表格只描述这两张图，不能推算验证集准确率。

### Global Timer 分项

每个模式 6 帧等权平均，包含首次推理。FPS 为平均延迟的倒数。

| 模式 | t_e2e (ms) | t_pl_gemm | t_pl_sfu | t_arm_post_quant | t_cache_maint | FPS |
|---|---:|---:|---:|---:|---:|---:|
| 未融合 | 1715.327 | 127.821 | 31.920 | 1477.652 | 77.934 | 0.583 |
| 融合 | 1302.301 | 132.000 | 7.607 | 1114.360 | 48.334 | 0.768 |

- 在 `0xF8F00200` 高低高读 64 位计数，按同一 XSA 的 `ps7_init.tcl` 所示 APU 666,666,666 Hz 的一半换算。计时从 patch 投影前到分类结束，不含 JPEG 解码、裁剪、patch 排列、JTAG 下载、启动、邮箱复制和主机回读。
- PL 两列包含寄存器配置、启动及轮询至完成的 ARM 等待时间。融合 SFU 与 GEMM 共用一次调度，计入 GEMM 列。独立 SFU 列仅含单独下发的工作。Cache 列为 DMA 前后 L1 维护。ARM 列由总量减去上述三项得到，含动态量化、反量化、张量重排、残差、分类、计数器读取及其余调度开销。
- 融合后 ARM 部分占 85.57%，仍是主要瓶颈。[B6](PHASE_B6_PARALLEL_SFU_SOC_V5.md) 的 7.36 FPS 是 PL+DDR3 算子周期加权估计，不能代替这里的整网计时。B7 沿用其 175 MHz 设计，未改 RTL 或 SoC，未重新运行 XSim、综合或布局布线。未采集外置 DC 功率，也未将 Vivado 无向量估算用于计算 GOPS/W。

## 板级实现

[运行时](sw/vit_deit_runtime.c) 以 64×32×128 为最大瓦片。每轮有 122 次 GEMM。未融合另有 73 次独立 SFU。融合时 12 次 Mode 1 和 36 次 Mode 2 直接输出 16 位张量，余下 25 次独立 LayerNorm。每个任务检查错误位与超时，并核验融合输出或独立 SFU 元素数。

- Mode 1 每次任务仅有一组乘数和移位。两条路径使用 [导出器](../vit_z7035/export_vit_runtime.py) 的 `shared_fc1=True`，FC1 每层共用一个 INT8 权重尺度，其他静态线性层仍逐输出通道量化。未融合路径在 ARM 加浮点 bias。融合路径将 `round(bias/(sa·sw))` 分解成 31 个 127 的整数倍与一个余数，扩充 A 的常量列和 B 的对应行，K 从 192 增至 224。多出的 MAC、复制与 Cache 开销均计时。若权重尺度不共享或 bias 无法表示，程序报错退出。
- Mode 2 按头使用 `sq·sk/8` 重定标，将 197×197 的 QKᵀ 转为 Q7.8 后在 PL 求 Softmax。两种融合都用 64 位乘积、加半单位再算术右移。ARM 用对称 INT8 激活量化，未部署下文 P2 双区间策略。
- [启动代码](sw/arm_start.S) 初始化 SVC 栈、VFP/NEON、BSS 和 L1。[板级入口](sw/arm_main.c) 建立恒等映射，普通 DDR 开启 L1，要求外部 L2 关闭。邮箱与 MMIO 使用强序访问。UART1 复用 PS7 初始化。HP 非一致性端口采用独占缓存行的缓冲区，PL 读前清理，PL 写前后失效。
- ELF 从 `0x00100000` 启动，权重位于 `0x02000000`，196×768 FP32 patch 位于 `0x03000000`。工作区从 `0x04000000` 起按 MiB 分开。邮箱 `0x08000000` 前三字为状态、重复数、已写轮数。成功值 `0xB7000001`。第 i 轮从 `0x08001000 + 4096·i` 开始，依次为 88 字节统计、4,000 字节 logits、轮号、融合开关。
- [板测脚本](board_e2e_arm_bench.py) 先比对 XSA 内的 bit、PS 初始化和 GEMM/SFU 时钟。沿用 B6 的 `rst -system`、复位保持与电平转换隔离，烧录后做 PS7 初始化、二次复位及 HP0/1/2 AFI 读队列零值检查。XSDB 复位 CPU0 后装载权重、patch 和 ELF，等待完成再回读。两次烧录的三个读队列均为 0。

## 128 张独立训练图校准

本机只有完整 val。使用 [fast.ai Imagenette](https://github.com/fastai/imagenette) 原尺寸包的 `train` 目录，限定 ImageNet 训练文件名 `n########_数字.JPEG` 且目录与前缀相符。样本覆盖该子集的 10 类，未按全体 1,000 类分层。只用图像，不向校准算法提供真实标签。

[抽样脚本](../vit_z7035/sample_train128.py) 固定归档 SHA256，只读取合法普通文件，按文件名 SHA256 升序预选 160 张。逐张排除解码尺寸与 RGB 字节相同的样本，取前 128 张。首轮发现 `n02979186_11699.JPEG` 与 `ILSVRC2012_val_00032988.JPEG` 像素一致，故跳过并按序补足。在任何验证集抽样或分片之前，[评测器](../vit_z7035/eval_imagenet.py) 再核验所选 128 张与全部 50,000 张 val 的文件和解码像素 SHA256，两种交集都是 0。该检查不覆盖经过缩放、裁剪或有损重编码的近似重复图。

[训练样本清单](../vit_z7035/p2_calib_train128_manifest.json) 记录样本摘要、按验证集顺序拼接文件摘要再求出的 SHA256、权重摘要及各层候选 MSE。固定 `crop_pct=0.875`，用 FP32 Attention 输出为参照，搜索 `k=0…5`，最小化三头平均 MSE。两次独立运行均得到

```text
k_0 … k_11 = 4,4,3,3,3,4,4,4,4,4,4,4
```

与[旧 val 128 清单](../vit_z7035/p2_calib_128_manifest.json)逐层一致。仅对这两组样本观察到跨集不变性。例如第 2 层（从 0 起）的 k=3 与 k=4 分别为 1.30715e−5 和 1.30970e−5，差距很小。按任务条件未重跑 50k。[原 50k 软件评估](../vit_z7035/imagenet_eval_50k.json) 保留原始口径。

## 复现

Windows PowerShell，在仓库根目录执行。下例使用约定的本地数据路径。实测 Python 3.13、NumPy 2.3.5、Pillow 12.0.0、PyTorch 2.11.0 CPU。该机 Anaconda 默认同时加载两套 OpenMP，运行进程采用 `MKL_THREADING_LAYER=SEQUENTIAL`。Vivado/XSDB 路径沿用 B6。运行板测会复位并重新烧录所连接的 XC7Z035。

```powershell
winget install --id Arm.ArmGnuToolchain --exact --source winget
# 安装后在新终端核验，实测 GCC 12.2.1
arm-none-eabi-gcc --version
$env:MKL_THREADING_LAYER = "SEQUENTIAL"
$env:OPENBLAS_NUM_THREADS = "1"
$w = "vit_z7035/weights/deit_tiny_fb_in1k.npz"
$val = "vit_z7035/data/imagenet/val"
python mypaper/sw/build_arm_runtime.py
foreach ($id in "00000293","00002138") {
    python mypaper/board_e2e_arm_bench.py --weights $w --image "$val/n01440764/ILSVRC2012_val_$id.JPEG" --repeats 3
    if ($LASTEXITCODE -ne 0) { throw "板测失败" }
    Copy-Item mypaper/build/b7/mail.bin "mypaper/build/b7/mail_$id.bin" -ErrorAction Stop
    Copy-Item mypaper/build/b7/e2e.log "mypaper/build/b7/e2e_$id.log" -ErrorAction Stop
    Copy-Item mypaper/build/b7/results.json "mypaper/build/b7/results_$id.json" -ErrorAction Stop
}
```

[构建脚本](sw/build_arm_runtime.py) 使用 `-mcpu=cortex-a9 -mfpu=neon-vfpv3 -mfloat-abi=hard -O2 -ftree-vectorize`，产物为 `mypaper/build/b7/vit_deit_e2e.elf`。板测自动重新编译并导出适配两种路径的权重。使用 [B6 构建目录](PHASE_B6_PARALLEL_SFU_SOC_V5.md) 下的 `vit_soc_v5.bit`、`vit_soc_v5.xsa`、`ps7_init.tcl` 和 `fabric_mhz.txt`。每次运行会覆盖本地 `mail.bin`、`results.json` 与 `e2e.log`。上面的循环在下一张图开始前按图片编号备份这三个文件。重复运行同一编号时会覆盖该编号的备份。

```powershell
# 已有独立 train 时直接指定 --calib-dir。复现实验样本时仅首次下载与筛选。
curl.exe --fail --location --output mypaper/build/b7/imagenette2.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz
python vit_z7035/sample_train128.py mypaper/build/b7/imagenette2.tgz $val
python vit_z7035/eval_imagenet.py --weights $w --data-dir $val --calib-dir vit_z7035/data/imagenette2_train128 --calib-p2-samples 128 --calib-only --num-threads 6 --calib-manifest vit_z7035/p2_calib_train128_manifest.json
Set-Location vit_z7035
python -m unittest discover -s tests -v
```

36 项单测通过。主机模拟寄存器的测试只检查调度与栈，邮箱解析和重叠拒绝用合成数据验证。板测证据来自两次 XSDB 会话，权重、ELF、原图、临时向量及 Vivado 构建目录不入库。
