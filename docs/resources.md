# 公开资料汇总

[返回首页](../README.md) · [Level 0](level0.md) · [Level 1](level1.md) · [Level 2](level2.md) · [Level 3 · 试试 4B 小模型](level3.md) · [Level 4 · 亲手运行 35B 实用级 MoE 大模型](level4.md) · **当前：公开资料** · [English](resources.en.md)

本仓库遵循“只提供 OpenMaix-V 自主构建的架构文档、编译器、离线参考实现与可复现校验工具，不分发闭源 SDK、固件、模型权重或设备日志”的边界。下面按类别整理本仓库引用的公开硬件页面、开放标准与开源模型链接。

---

## 一、Sipeed / MaixStation 公开资料

| 资料名称 | 链接 | 说明 |
| :--- | :--- | :--- |
| **MaixStation Kickstarter 众筹页** | [Kickstarter · MaixStation](https://www.kickstarter.com/projects/sipeed/maixstation-the-most-efficient-local-ai-at-every-scale) | 产品定位、版本形态与社区更新 |
| **MaixStation 产品官网** | [sipeed.com/maixstation](https://sipeed.com/maixstation/) | 产品概览、规格介绍与最新动态 |
| **MaixStation Wiki 专页** | [wiki.sipeed.com/hardware/en/maixstation/index.html](https://wiki.sipeed.com/hardware/en/maixstation/index.html) | 桌面本地大模型硬件定位与文档入口 |
| **Sipeed Wiki 首页（Maix-I 至 Maix-IV 对照）** | [wiki.sipeed.com/index.html](https://wiki.sipeed.com/index.html) | Maix-I 到 Maix-IV 内存与算子代际演进表 |
| **Maix-IV M4N / M4Chat 示例页** | [M4N 部署](https://wiki.sipeed.com/hardware/zh/maixIV/m4n/axmodel-deploy.html) · [M4Chat 说明](https://wiki.sipeed.com/hardware/en/maixIV/m4chat/intro.html) | Maix-IV 端侧小型 LLM / VLM 参考 |
| **Sipeed 开发者 Discord 社区** | [discord.gg/V4sAZ9XWpN](https://discord.gg/V4sAZ9XWpN) | 社区讨论、问题反馈与开发交流 |

---

## 二、开放算子标准与离线参考工具

| 项目 / 标准 | 链接 | 说明与参考边界 |
| :--- | :--- | :--- |
| **ONNX 算子规范与参考执行器** | [ONNX Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html) · [ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html) | Level 1 / Level 2 离线导出与纯 CPU 核对标准 |

---

## 三、本仓库用到的公开模型与硬件对比出处

- **Level 2 微型模型**：Andrej Karpathy · [`llama2.c`](https://github.com/karpathy/llama2.c) 与 [`stories260K`（固定目录）](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K)（260,032 参数，5 层 GQA + RoPE + SwiGLU）
- **Level 3 公开模型结构**：[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) · [Mistral NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/README.md)（仅用于结构与内存容量算例）
- **首页三类平台公开规格**：[AMD Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) · [AMD Ryzen AI Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) · [NVIDIA GeForce RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/)

---

[返回首页](../README.md) · [English](resources.en.md)
