# 仓库协作与 Git 工作流规范（AGENTS.md）

## 1. 分支与 Pull Request（PR）强制规范
- **严禁直接向 `main` 分支执行 `git push`**（禁止 `git push origin main` 或强制推送 `main`）。
- 所有修改（包括 RTL、HLS、仿真测试台、Python 模型、脚本、报告及文档）均须从最新的 `main` 分支切出独立特性分支：
  - `feat/<简短名称>`：新功能或阶段性架构里程碑
  - `exp/<简短名称>`：消融实验或性能验证
  - `fix/<简短名称>`：缺陷修复
  - `docs/<简短名称>`：项目文档与论文相关记录更新
- 每次改动在本地完成验证后，必须推送到远端特性分支（`git push -u origin <分支名>`），再通过 **GitHub Pull Request（PR）** 审阅合并进 `main`。

## 2. 中文文档与 PR 语言规范
- 本仓库所有项目文档（`README.md`、`STATUS.md`、`TODO.md`、`AGENTS.md` 及各阶段实验报告）、Commit 说明以及每次提交 PR 的**标题与简介**，除代码片段、文件路径和英文专业名词（如 FPGA、ViT、DeiT-Tiny、INT8、AXI4、SQNR、Roofline、Pareto、OOC 等）外，**一律以中文为主**。

## 3. 仓库卫生与第三方代码隔离
- 严格维护 `.gitignore`：严禁提交 `mypaper/third_party/`、外部参考工程目录、Vivado 构建目录 `build/`、`*.dcp`、`*.log`、`*.jou`、`*.xsa`、`*.bit` 以及脚本生成的临时 `.hex` 测试向量。
- 严禁混淆第三方工作、芯片前期工作（如 SMIC 180nm ASIC / VGG16）与本硕士课题的自研 FPGA/ViT 实验成果。

## 4. 提交 PR 前的核验与证据边界
- Python 代码修改后须通过 `python -m unittest discover -s tests -v`。
- RTL 与 SoC 修改须通过对应的 Vivado XSim 仿真（`*_PASS`）及综合/布局布线检查，且在文档中明确区分**Python 参考、XSim 仿真、Vivado 综合/布局布线、无向量功耗估算与实物板测**的结论边界，禁止编造或混用数据。
