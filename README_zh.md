# Qwen3.5-0.8B 跑在 Apple 神经网络引擎上

把 **Qwen3.5-0.8B-Base**（Gated DeltaNet + 注意力）转成 4 位 / 8 位混合的 Core AI 程序，在 Mac 或 iPhone 的 **ANE** 上运行的全部脚本，
外加一个用来检查和测速的 Python 运行时。一次调用输入一棵 token **树**，验证草稿和多个候选时不用恢复循环状态。

> 螺壳实验室的研究性发布，不保证支持和更新。

完整文章和数据：[在 iPhone 的 ANE 上完成语音转写和整理](https://luoke.ai/zh/blog/iphone-asr-tidy-ane-vs-gpu?utm_source=github&utm_medium=referral)

[English](README.md) · 模型权重：[Hugging Face](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE) ·
结果：[docs/results.md](docs/results.md) · 工程笔记：[docs/engineering_notes.md](docs/engineering_notes.md) ·
相关项目：[qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane)、[qwen3.5-9b-ane](https://github.com/luokelabs/qwen3.5-9b-ane)

| iPhone 17 Pro Max，整理一句口述文字（4 句，两边都是 4 位） | ANE | GPU，MLX Swift |
|---|---|---|
| 逐字生成 | **214–269 ms** | 292–322 ms |
| 缓存提示词前缀 + 用转写原文当草稿 | **59–103 ms** | 126–175 ms |
| 每句净耗电 | **约 0.48 J** | 约 1.31 J |

上表是 2026-12-21 用第一版（全部 4 位）测的。2026-12-25 起前 8 层改成 8 位：中文选择题（CMMLU）从 48.3% 提高到 52.5%
（bf16 是 53.9%），英文选择题（MMLU）在误差内没有变化，这四句耗时 60–129 ms。耗电没有重测。

转换后的模型 446 MB，另有 485 MB 的词嵌入表。两者都可以从
[luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE) 下载，也可以按下面的步骤自己做。

## 里面有什么

- `quant/calib_data.py`、`quant/gptq.sh`：校准数据和 4 位 GPTQ 配方（调用 ANEMLL Forge 的 GPTQ）。
  `quant/early_int8.py` 再把前 8 层换成 8 位。`quant/rtn_export.py` 是直接取整的对照。
- `export/tree_build.py`：模型改写和 Core AI 导出：树形入口 `t2 t8 t12 t32`，预填充入口 `p64`。
- `tree_ane.py`：运行时（IOSurface 缓冲只绑定一次，KV 历史和 DeltaNet 状态放在主机）。
- `check.py`：把每个编译好的入口和 `t8` 对比。换芯片或 macOS 版本后都要跑一遍。
- `tidy.py`：上表例子的 Mac 版，可以跑 ANE，也可以用 MLX 跑 GPU。
- `eval/`：每个 token 和每次调用的耗时；量化后和 bf16 相比的 KL、top-1 一致率、困惑度；用编译好的程序做 CMMLU 和 MMLU（`public.py`）。
- `scripts/`：安装、下载、完整流程（`build.sh`）、重任务的内存看门狗。

## 制作步骤

需要 Apple 芯片的 Mac、macOS 27（Core AI）、Xcode 27 命令行工具、Python 3.13。在 32 GB 的 Mac mini M6 上制作和测量。
请保持 15 GB 以上空闲磁盘。

```bash
git clone https://github.com/luokelabs/qwen3.5-0.8b-ane && cd qwen3.5-0.8b-ane
scripts/setup.sh --gptq          # Python 环境、固定版本的 ANEMLL Forge、Swift 桥
scripts/download.sh              # Qwen/Qwen3.5-0.8B-Base
scripts/build.sh                 # 数据、GPTQ（M6 上约 11 分钟）、导出（约 1 分钟）、ANE 编译、检查
.venv/bin/python tidy.py ane     # 四句示例
.venv/bin/python eval/speed.py
```

GPU 对照：`scripts/setup.sh --gpu`、`scripts/download.sh --gpu`，再跑
`.venv-mlx/bin/python tidy.py gpu models/Qwen3.5-0.8B-Base-4bit`。和 bf16 比质量的命令见[英文说明](README.md#build-it)。

## 原理

- **树形入口。** ANE 每次调用都有固定开销，一个候选调用一次很慢。这里一次调用输入 T 行，组成一棵 token 树：分块 delta rule
  和注意力掩码里的因果三角换成祖先矩阵，短卷积按每行的选择矩阵去取前三个 token。每条分支的结果都和单独跑一遍相同。
- **看完结果再提交。** 一次调用不改状态，只返回每行要加进循环状态的增量；主机看完结果，再把猜对的行加进去。
  所以草稿猜错了不用回退，猜对了也不用再算一遍。（GPU 上 DeltaNet 状态不能截断，验证一次草稿要调用两次。）
- **状态放在主机。** KV 历史和 DeltaNet 状态是输入，调用只返回新增的行。缓存提示词前缀只要拷贝很小的循环状态，KV 不用动。
- **4 位和 8 位。** 第 8–23 层和输出头：每个矩阵一张 16 项的表，每个输出行一个缩放，GPTQ 用 64 行英文 + 64 行中文校准。
  只用英文校准，中文会崩掉。第 0–7 层：8 位直接取整，因为 4 位在中文上的损失主要来自这几层（[测量](docs/results.md)）。

## 局限

- **T = 1 和 T = 16 能编译，但在 M6 的 ANE 上结果是错的。** 默认的几种大小在 M6 和 iPhone 17 Pro Max 上都正确；换别的芯片请先跑 `check.py`。
- **M3 Pro 上结果正确，但跑不到 ANE 上**：它的编译器不接受 6144 组的分组卷积（上限 4096），每次调用约 90 ms，M6 上是 5–12 ms。其他芯片没测过。
- 一次树形调用里，超过 8 行深的链会损失 fp16 精度；运行时会自动拆开，或者改用 `p64`。
- KV 历史 2048 行。示例只支持贪心解码。
- 用的是基础模型加少量示例的提示词，只在四句英文上测过，不是通用的文字整理模型。
  这份提示词只适合英文：用它整理中文，模型（包括 bf16 原版）大多会翻译成英文。
- **运行时和权重要配套。** 2026-12-25 起的权重需要同一天或更新的运行时；新运行时仍能加载旧权重。
- 一个程序放 12 层以上，运行时会报 `no procedureInfo entry found`，所以分成 3 块、每块 8 层。
- macOS 清掉编译缓存后，加载可能报 `nilError`：运行 `python fix_cache.py <模型目录>`。

## 许可和致谢

代码：Apache-2.0。模型来自 [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)（Apache-2.0）。
Core AI 的层构建、GPTQ 和 Swift 桥来自 [ANEMLL Forge](https://github.com/Anemll/anemll-forge)（MIT），由 `scripts/setup.sh` 获取。
详见 [NOTICE](NOTICE)。
