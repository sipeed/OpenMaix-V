# Public Resources

[Home](../README.en.md) · [Level 0](level0.en.md) · [Level 1](level1.en.md) · [Level 2](level2.en.md) · [Level 3 · Try a 4B model](level3.en.md) · [Level 4 · Run a practical 35B MoE model yourself](level4.en.md) · **Current: Public Resources** · [中文](resources.md)

This repository provides OpenMaix-V's own architecture guides, self-contained compiler, offline reference implementations, and verifiable tooling without redistributing closed SDKs, firmware, model weights, or device logs. Below is a curated directory of public product pages, open standards, and open models cited here.

---

## 1. Sipeed / MaixStation Public Links

| Resource | Link | Description |
| :--- | :--- | :--- |
| **MaixStation Kickstarter Campaign** | [Kickstarter · MaixStation](https://www.kickstarter.com/projects/sipeed/maixstation-the-most-efficient-local-ai-at-every-scale) | Product positioning, configurations, and campaign updates |
| **MaixStation Product Page** | [sipeed.com/maixstation](https://sipeed.com/maixstation/) | Product overview and specifications |
| **MaixStation Wiki Page** | [wiki.sipeed.com/hardware/en/maixstation/index.html](https://wiki.sipeed.com/hardware/en/maixstation/index.html) | Desktop local-LLM platform documentation |
| **Sipeed Wiki Index (Maix-I to Maix-IV)** | [wiki.sipeed.com/index.html](https://wiki.sipeed.com/index.html) | Maix-I through Maix-IV RAM and operator evolution table |
| **Maix-IV M4N / M4Chat Examples** | [M4N Deploy](https://wiki.sipeed.com/hardware/zh/maixIV/m4n/axmodel-deploy.html) · [M4Chat Intro](https://wiki.sipeed.com/hardware/en/maixIV/m4chat/intro.html) | Maix-IV edge small LLM / VLM references |
| **Sipeed Developer Discord** | [discord.gg/V4sAZ9XWpN](https://discord.gg/V4sAZ9XWpN) | Community discussion and developer Q&A |

---

## 2. Open Operator Standards & Offline Reference Tools

| Project / Standard | Link | Scope & Reference Boundary |
| :--- | :--- | :--- |
| **ONNX Standards & Evaluator** | [ONNX Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html) · [ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html) | Standard operator definitions and CPU reference checker for Levels 1–2 |

---

## 3. Public Models & Hardware Spec Sources Cited

- **Level 2 Minimal Model**: Andrej Karpathy · [`llama2.c`](https://github.com/karpathy/llama2.c) & [`stories260K` (pinned dir)](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) (260,032 params, 5-layer GQA + RoPE + SwiGLU)
- **Public Model Configs**: [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) · [Mistral NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/README.md) (used for architecture & memory-capacity math)
- **Homepage Platform Spec Sources**: [AMD Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) · [AMD Ryzen AI Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) · [NVIDIA GeForce RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/)

---

[Home](../README.en.md) · [中文](resources.md)
