# OpenMaix-V

[English](README.en.md)

## 让 AI 为自己写引擎

**MaixStation 让你把 AI Token 的入口从云端夺回本地。**

**OpenMaix-V 则让你更彻底地掌控你的本地 AI——从硅片的 NPU ISA 向上，构建一套真正属于自己的完整 AI 工具链。**

听上去似乎不可思议、遥不可及？

其实很简单。在 AI 时代，我们可以让 AI 为自己写引擎。

今天，你对 AI 说一句“帮我做个网站”，几分钟后，就能打开一个漂亮的网页。

三个月后，试试对它说：

> 我想在桌上这台 MaixStation 上跑一个大模型。帮我写个引擎，让它跑得更快。

**AI 行业下一道被打破的技术壁垒，可能就是 AI 推理本身。动手的，正是 AI 自己。**

过去，谁掌握推理引擎，谁就能决定你的模型在哪些芯片上跑、跑得有多快。现在，我们想把这把钥匙交给每一个人。

这就是我们公开这份指南的原因。把它交给你的 AI，一起弄懂这块芯片，写出自己的推理引擎，再到真实的 MaixStation 上试一试。

> **注**：本项目处于非常初期的阶段，目前仅提供了基础的 ISA 分析和教学性的模型编译，欢迎社区贡献完善。

> 🚀 **关注与支持 MaixStation 众筹**：**[Kickstarter · MaixStation — The Most Efficient Local AI at Every Scale](https://www.kickstarter.com/projects/sipeed/maixstation-the-most-efficient-local-ai-at-every-scale)**
>
> 🌐 **产品官网**：[sipeed.com/maixstation](https://sipeed.com/maixstation/) · 📖 **Wiki 文档**：[MaixStation Wiki](https://wiki.sipeed.com/hardware/en/maixstation/index.html) · 💬 **开发者社区**：[Sipeed Discord](https://discord.gg/V4sAZ9XWpN)

![MaixStation 产品家族：MaixStation、MaixStation Pro 与 MaixBlade（32GB 到 4TB）](docs/assets/maixstation_hero.jpg)

[Level 0 · Maix-V NPU 架构概览](docs/level0.md)　　[Level 1 · ISA 详解](docs/level1.md)

[Level 2 · 从 stories260K 开始](docs/level2.md)　　[Level 3 · 试试 4B 小模型](docs/level3.md)　　[Level 4 · 亲手运行 35B 实用级 MoE 大模型](docs/level4.md)

[公开资料](docs/resources.md) · [AI Agent](AGENTS.md)

---

## 一、从 CNN 到百亿级 LLM：端侧 AI 算力为什么变了？

### 1. 模型与内存规模演进 × Maix-I 到 Maix-V 代际跨越

端侧 AI 硬件的架构变化，本质上是由模型结构从 **CNN** 扩展到 **Transformer**，并进一步发展为以 Transformer 为核心的**小型 LLM/VLM** 与**几十上百 B 级大模型**所推动的（注：LLM 常用 Transformer 架构，两者是规模与任务演进关系，并非互斥类别）。下表列出 [Sipeed Wiki 首页对照表](https://wiki.sipeed.com/index.html) 中的 **Maix-I 至 Maix-IV** 规格以及 **Maix-V（MaixStation）** 的演进定位：

| 代际 | Wiki 首页内存参考 | Wiki 首页算子口径 | 典型平台形态与应用演进 |
| :--- | :---: | :--- | :--- |
| **Maix-I** | `8 MB` | 有限 CNN 算子 | 单片机（MCU / RTOS）端侧视觉与语音，权重复用高、极低功耗入门 |
| **Maix-II** | `64 MB` | 有限 CNN 算子 | 入门级 Linux 端侧 AI，打通完整 Linux 生态与轻量视觉部署 |
| **Maix-III** | `2 GB` | 常用 CNN | 以 CNN 与高清视觉为主，并开始探索初步 Transformer 支持 |
| **Maix-IV** | `8 GB` | CNN 与 Transformer | 同时支撑 CNN 与 Transformer，开始运行几 B 参数级小型 LLM / VLM，带宽与低比特权重重要性凸显 |
| **Maix-V（MaixStation）** | *Wiki 首页未列*（公开规格上限 `128 GB`） | 自编设备图与离线算子核验 | **新一代桌面 / 端侧大内存平台**，正式面向几十至上百 B 级本地大模型，核心突破在于大统一内存、高带宽总线与多精度多核 NPU 协同 |

> **Maix 这个名字怎么读？** 它读起来像 Max。把 Matrix（矩阵）里的 tr 拿掉，留下的正好是 Maix，中间藏着 AI。这个名字也道出了我们做这系列硬件的初衷，让 AI 更高效地做矩阵运算。
>
> 参考出处：Maix-I–IV 内存与算子口径见 [Sipeed Wiki 首页对照表](https://wiki.sipeed.com/index.html)；Maix-IV 模型示例见 [M4N 部署页](https://wiki.sipeed.com/hardware/zh/maixIV/m4n/axmodel-deploy.html)（含 Qwen3-0.6B 与 Qwen2.5-1.5B 等）与 [M4Chat 说明](https://wiki.sipeed.com/hardware/en/maixIV/m4chat/intro.html)（含 SmolVLM、Qwen2.5-VL-3B 图像编码器示例，非完整文本生成速度）；MaixStation 桌面本地大模型定位见 [MaixStation 专页](https://wiki.sipeed.com/hardware/en/maixstation/index.html)。同一平台实际能装载的模型参数量与上下文上限，仍取决于具体板卡内存配置、量化位宽与对应运行库版本。

### 2. LLM 推理到底在算什么、卡在哪里？

![从 LLM 计算结构到 CPU、GPU 与 Maix-V NPU 加速路径](docs/assets/llm_to_npu.svg)

1. **Prefill（预填）**：并行处理多词元，QKV / FFN 投影为大矩阵乘（GEMM），权重复用高，**较长预填常偏向计算受限**（短预填仍可能受访存或启动开销影响）。
2. **Decode（解码）**：单序列小批生成时，**常受所用权重和有效 KV 的访问带宽制约**，具体取决于激活专家（MoE）、缓存复用与注意力窗口。
3. **复用直觉算例（纯理想计算，非实测）**：`4096 × 4096` 16 位投影层按权重读一次、输入读一次、输出写一次估算——`1` 行搬运约 `32.016 MiB`，`128` 行仅增至 `34.000 MiB`，但乘加计算量变成 **128 倍**。

---

## 二、为什么需要 NPU？三类典型平台实例对比

![典型平台公开规格对比：AMD Ryzen AI Max+ 395、RTX 5090 与 Maix-V](docs/assets/hw_compare.svg)

- **容量决定“装不装得下”（以 95B 级稀疏 MoE 为例）**：`95B × 4-bit` 仅裸权重就约 **`47.5 GB`（`~44.24 GiB`）**（如 [Mistral NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/README.md) 公开 `95.2B` 总参 / `6.7B` 激活：紧密 4-bit 常驻裸重约 `47.6 GB` / `44.33 GiB`；`6.7B` 激活决定单步访存，不能用来算常驻容量），未计分组缩放与 KV 缓存已超单卡 `32 GB` 独显（RTX 5090 跨 PCIe 借内存会断崖掉速）；`128 GB` 统一内存平台（AMD Ryzen AI Max+ 395 / MaixStation）可将整套大模型留在本地。
- **带宽决定单序列 Decode 上限**：以 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)（36 层 × 8 KV 头 × 128 维，32K BF16 KV 占 `4.5 GiB`）为例，理想顺序搬运 `8 GB` 权重耗时 AMD 395（`256 GB/s`）/ RTX 5090（`1,792 GB/s`）/ Maix-V 7500（`240 GB/s`）分别为 **`31.25 / 4.46 / 33.33 ms`**，再读 `4.5 GiB` KV 另占 **`18.87 / 2.70 / 20.13 ms`**（纯理想估算，非实速）。
- **算力与功耗决定形态**：高功耗独显（`575 W` TGP）适合 `32 GB` 显存内极致吞吐；通用 APU（16C/32T + 8060S + NPU，平台 `126 TOPS`，默认 `55 W` TDP）与专用 NPU（`Maix-V` 显式 OCM + SDMA 双缓冲，`256` 等效 TOPS）则在低功耗下以大内存装下大模型，实际速度高度依赖低比特量化、MoE 稀疏激活与片上复用。

> 出处：[AMD 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) · [AMD Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) · [NVIDIA RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/) · [MaixStation](https://sipeed.com/maixstation/)（各平台公开 TOPS 与 TDP/TGP 口径不同，不可相除推算词速）。

---

## 三、架构与实验

### Level 0 · Maix-V NPU 架构概览

![Maix-V 平台 Neutron v7 两核数据与同步示意](docs/assets/cores.svg)

- **三层硬件视图**：**Maix-V**（MaixStation 平台代际名，非指令集名）搭载四核 **Neutron v7** NPU。片外 256-bit LPDDR5/5X 最高 `128 GB`（芯片上限 `8533 Mbps` / `273.056 GB/s`，实板供货可能采用 `7500 Mbps` / `240.000 GB/s`）；每核 `4 CONV · 4 TENG · 2 SDMA · 4 DAU`；片上通过 `Local OCM` / `Shared OCM` 与 `SyncManager` 协同。
- 👉 **[进入 Level 0 · 完整架构、执行模型与 16 类 EU 控制字全表 →](docs/level0.md)**

---

### Level 1 · ISA 详解

先拆开一个 64 位控制字，再改一次跳转目标，看看[模拟器](docs/flow.md)接下来执行哪几条指令。

![Level 1 LLM 核心算子从零构建与性能分析流程](docs/assets/level1_flow.svg)

- 修改第二个词元的值，第一个位置的输出会变吗？在[因果注意力实验](docs/causal.md)中移除掩码，再比较两次输出。
- 在自编四核实板实验中，把一次门控与上投影改用多块连续搬运与四计算单元并行后，同轮中位耗时从 `534.5 μs` 降至 `330.6 μs`（逐轮节省中位数 `38.42%`）；多头旋转、打分与加权和并入单图循环后，每轮分别节省 `489.31 / 148.67 / 422.40 μs`。
- 👉 **[进入 Level 1 · 完整 11 步目录、自编算子实测与实操命令 →](docs/level1.md)**

---

### Level 2 · 从 stories260K 开始

![Level 2 极小完整模型 stories260K 验证闭环](docs/assets/level2_story.svg)

- 给 stories260K 一个开头，让这个只有 5 层的模型再写 8 个词元。清空历史 KV 后，哪些位置的预测会改变？
- OpenMaix-V 自有编译器已把 `stories260K` 5 层的归一化（RMSNorm）、全部线性投影、RoPE、1/2/4 核多头注意力、`SiLU×Up` 与残差加全部送上 MaixStation 实板跑通 8 步自由生成（`8/8` 词元全中，实板与本地回环 `26,624 B` 轨迹逐字节一致；融合 21 次版整步中位 `4.35 ms`，全算子四核版 31 次调用中位 `6.49 ms`；主机保留词嵌入查表、位置表、KV 缓存、打包、验界与选词），并完成四格式 512 步实板长跑（FP4 自由生成 `182.62` 词/秒）。
- 👉 **[进入 Level 2 · 完整 5 步目录与实操命令 →](docs/level2.md)**

---

### Level 3 · 试试 4B 小模型

> **说明**：开源工具链正在迭代中，目前为教学与逐层验证属性，运行效率较低。

- 已在 MaixStation 实板上以自编 FP4 图跑通 **Qwen3-VL-4B-Instruct**（纯文本 36 层语言塔）完整 36 层 1,592 词元批量读入实验：v2.1 实测 1,592 词元至首词 `4.234 s`（不含模型装载，折合约 `376` 输入词元/秒，36 层 K/V 与首词的全部分数均与 CPU 参考逐字节一致），14 词短题首词 `313.7 ms`，解码沿用旧图约 `25.7` 词元/秒。
- 👉 **[进入 Level 3 · 4B 小模型当前实板进展与边界 →](docs/level3.md)**

### Level 4 · 亲手运行 35B 实用级 MoE 大模型

TODO

## 离线跑通第一个样例

在仓库根目录用 Python 3.10 或更高版本运行以下命令。只需标准库，普通电脑即可。

```sh
python3 guide.py check examples/attention.json
```

输出中应有 `"backend": "cpu_reference"`，第一行结果为 `[2.0, 4.0]`。第一个词元只能看到自己。想知道第二行怎么算，见[因果注意力入门](docs/causal.md)。

下面第一条命令检查张量布局，第二条按预热与失败口径汇总示例计时文件（5 次成功、1 次失败、中位 `4 ms`、P95 `6 ms`）。两条命令均无需连接开发板。

```sh
python3 llm_ops.py
python3 lab.py timing examples/timing.json
```

前三条只需 Python 3.10+ 标准库。完整测试先在虚拟环境运行 `python3 -m pip install -r requirements.txt`（见 [requirements.txt](requirements.txt)），再运行 `python3 -B -m unittest discover -s tests -v`，核对跳过计数。

---

## 四、AI Agent 应该怎么看、怎么用这个仓库？

本仓为 AI Coding Agent（Claude / Codex / Gemini / Cursor 等）内置了**证据优先、可机检、默认离线**的工作入口，完整规范见 **[AGENTS.md](AGENTS.md)**：

1. **先取结构化证据卡，再回答**：运行 `python3 guide.py lookup "*"` 查看 8 张本地双语证据卡（[data/cards.json](data/cards.json)），或用 `python3 guide.py search RMSNorm` 搜索。`doc` 与 `url` 为仓库相对路径（见 [data/sources.json](data/sources.json) 与 [data/snapshot.json](data/snapshot.json)），`sha256` 对应示例文件，每张卡列出复核命令与预期退出码（7 正例退出 `0`，反例 `linear.layout` 预期退出 `2`）。
2. **`search` 连续子串检索**：提取简短术语检索（如 `python3 guide.py search RMSNorm` → `python3 guide.py lookup norm.rms` 核对 `avoid` 边界）；无命中返回 `[]`（退出 `0`）时用 `lookup "*"` 列全卡；`lookup` 未知 ID 退出 `2`。
3. **脚本校验不口算**：使用 `guide.py` / `bench.py` / `schedule.py` / `trace_summary.py` / `lab.py` / `compare_story.py` / `check_cache.py`；四个主工具（`guide.py` / `schedule.py` / `trace_summary.py` / `lab.py`）校验数据失败统一返回 JSON 错误与退出码 `2`。
4. **输出带边界、操作守授权**：禁止把 Maix-V 产品名误当指令集名或把理论峰值当实测速度；实板操作或对外发布须经显式授权。

---

## 五、希望社区一起协作的方向 & 资深开发者远程 SSH 申请

我们希望与底层系统、编译器和推理引擎开发者一起，把 MaixStation / Maix-V 的真实硬件能力与边界彻底打透（提交规范见 **[CONTRIBUTING.md](CONTRIBUTING.md)**；完整认领清单、验收标准与按难度分级的 8 项工程方向见 **[社区开发路线与待办清单（docs/roadmap.md）](docs/roadmap.md)**）：

1. **自动结构识别与算子合并（面向真实模型）**：从模型文件自动识别并合并多头注意力、线性注意力、门控前馈（SwiGLU / 归一化与残差）、混合专家（MoE 路由打分、选专家与加权归并）乃至整层/整模型执行图，减少中间落地与调用次数，并用同板合并前后对照验证收益。
2. **优化实际模型推理效率与发现硬件边界**：围绕真实 LLM / VLM 持续优化分块（Tiling）、OCM 复用、SDMA 搬算重叠、低比特权重打包与长上下文 KV 管理；同时通过对齐/越界、跨核同步、缓存一致性与低精度边界压测沉淀最小可复现反例。
3. **可复现板测、机读反例与工具链完善**：贡献不同板型配置下的自编图 `NPU1/2/4` 实测（附完整原始采样、预热、失败记录与同板前后对照）、脱敏时间线对比以及新的离线算子校验样例与本地证据卡。

> 🖥️ **申请 MaixStation 远程 SSH 测试环境（仅面向资深底层 NPU 引擎开发者）**
>
> 为支持社区攻关硅片边界排查、底层算子与推理引擎深度优化，我们为**资深底层 NPU / 编译器 / AI 推理引擎开发者**开放限量远程 SSH 实板测试机：
> - **申请方式**：发送邮件至 **`support@sipeed.com`**，邮件标题注明 **`[Apply for MaixStation Remote SSH Test]`**；
> - **请附信息**：GitHub 主页或代表性底层项目（如 NPU/GPU Kernel、编译器、llama.cpp/vLLM/SGLang/ONNX Runtime 等引擎优化经历）+ 计划验证的具体技术方向与周期。
> - *说明：远程 SSH 权限仅针对具备底层 NPU/引擎开发经验的资深开发者审核发放；一般模型体验请关注产品官网与 Kickstarter 动态。*

---

## 六、公开资料导航

本仓库只提供 OpenMaix-V 自主构建的架构文档、编译器与离线模拟器、参考实现及校验工具，不分发闭源 SDK、固件或模型权重。仓库含本项目的实板测试记录，供复核。外部公开硬件页、开放标准与模型出处见 **[公开资料汇总（docs/resources.md）](docs/resources.md)**。本项目采用 **[MIT 协议（LICENSE）](LICENSE)**；外部模型权重不在本仓库内，各自遵循其原有协议。
