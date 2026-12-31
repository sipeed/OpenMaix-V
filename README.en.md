# OpenMaix-V

[中文](README.md)

## Let AI Build Its Own Engine

**MaixStation brings the AI token gateway back from the cloud to your desk.**

**OpenMaix-V takes that ownership all the way down—building a complete local AI toolchain from the silicon's NPU ISA up.**

Sound too ambitious, or too far out of reach?

It doesn't have to be. In the age of AI, we can let AI build its own engine.

Today, you can ask AI to build a website and have a beautiful page ready in minutes.

Three months from now, try asking it this:

> I want to run a large AI model on the MaixStation on my desk. Build me an engine that makes it run faster.

**The next barrier AI breaks may be the one that makes AI run. Inference itself.**

For years, the teams building inference engines held the keys to where your model could run and how fast it could go. We want everyone to have a key.

That’s why we’re opening up this guide. Share it with your AI. Together, you can explore how the chip works and build your own inference engine. Then put it to the test on a real MaixStation.

> **Note**: This project is at a very early stage. It currently provides foundational ISA analysis and educational model compilation; community contributions are warmly welcome.

> 🚀 **Follow & Back MaixStation on Kickstarter**: **[MaixStation — The Most Efficient Local AI at Every Scale](https://www.kickstarter.com/projects/sipeed/maixstation-the-most-efficient-local-ai-at-every-scale)**
>
> 🌐 **Product Page**: [sipeed.com/maixstation](https://sipeed.com/maixstation/) · 📖 **Wiki**: [MaixStation Wiki](https://wiki.sipeed.com/hardware/en/maixstation/index.html) · 💬 **Community**: [Sipeed Discord](https://discord.gg/V4sAZ9XWpN)

![MaixStation product family: MaixStation, MaixStation Pro, and MaixBlade (32GB to 4TB)](docs/assets/maixstation_hero.jpg)

[Level 0 · Maix-V NPU architecture](docs/level0.en.md)　　[Level 1 · The instruction set in detail](docs/level1.en.md)

[Level 2 · Start with stories260K](docs/level2.en.md)　　[Level 3 · Try a 4B model](docs/level3.en.md)　　[Level 4 · Run a practical 35B MoE model yourself](docs/level4.en.md)

[Public Resources](docs/resources.en.md) · [AI Agent](AGENTS.md)

---

## 1. From CNNs to 100B-Class LLMs: Why Edge AI Hardware Changed

### 1. Model & Memory Progression × Maix-I to Maix-V

Edge AI hardware evolved alongside model shifts—from **CNNs** to **Transformers**, and onward to Transformer-based **small LLMs/VLMs** and **tens-to-100B-class LLMs** (LLMs commonly use Transformer architectures; these mark workload scale rather than mutually exclusive categories). Below are the published specs from the [Sipeed Wiki index table](https://wiki.sipeed.com/index.html) (**Maix-I to Maix-IV**) alongside **Maix-V (MaixStation)**:

| Generation | Wiki Index RAM | Wiki Index Ops | Platform Positioning & Application Shift |
| :--- | :---: | :--- | :--- |
| **Maix-I** | `8 MB` | Limited CNN ops | MCU-class bare-metal / RTOS vision & audio at ultra-low power |
| **Maix-II** | `64 MB` | Limited CNN ops | Entry Linux edge-AI boards with full Linux stack + lightweight vision |
| **Maix-III** | `2 GB` | Common CNNs | CNN-primary HD vision; early Transformer support began emerging |
| **Maix-IV** | `8 GB` | CNN & Transformer | Dual CNN + Transformer support, starting multi-billion-param small LLMs & VLMs |
| **Maix-V (MaixStation)** | *Not on Wiki index* (published ceiling up to `128 GB`) | Self-compiled graphs & offline op checks | **Next-gen desktop / edge high-memory platform** targeting tens-to-100B-class local LLMs via large unified LPDDR5/5X, multi-precision, and 4-core Neutron v7 NPU |

> **How do you say Maix?** It sounds like Max. Drop the tr from Matrix and you get Maix, with AI in the middle. The name captures why we built this family of devices. We wanted AI to get the most out of every matrix operation.
>
> References: Maix-I–IV RAM and operator columns cite the [Sipeed Wiki index table](https://wiki.sipeed.com/index.html); Maix-IV model examples appear on [M4N deployment](https://wiki.sipeed.com/hardware/zh/maixIV/m4n/axmodel-deploy.html) (Qwen3-0.6B and Qwen2.5-1.5B) and [M4Chat](https://wiki.sipeed.com/hardware/en/maixIV/m4chat/intro.html) (SmolVLM & Qwen2.5-VL-3B image encoder figures—not full text-generation speeds); MaixStation desktop local-LLM positioning is listed on the [MaixStation Wiki page](https://wiki.sipeed.com/hardware/en/maixstation/index.html). Actual runnable model size and context length depend on board RAM configuration, quantization format, and runtime release.

### 2. Where LLM Inference Spends Time

![From LLM workload structure to CPU, GPU, and Maix-V NPU execution](docs/assets/llm_to_npu.en.svg)

1. **Prefill**: Parallel multi-token QKV/FFN GEMM with high weight reuse; **longer prefills lean compute-bound** (short prefills may still be limited by memory access or launch overhead).
2. **Decode**: Single-sequence small-batch generation is **commonly bounded by memory bandwidth for active weights and effective KV cache**, depending on active MoE experts, cache reuse, and attention window.
3. **Reuse intuition (ideal math, not a measurement)**: For a `4096 × 4096` 16-bit projection reading weights once, input once, and writing output once, `1` row transfers `~32.016 MiB` while `128` rows transfer only `34.000 MiB`—with **128×** the multiply-accumulate work.

---

## 2. Why an NPU? Representative Hardware Trade-Offs

![Representative Hardware Comparison: AMD Ryzen AI Max+ 395, RTX 5090, and Maix-V](docs/assets/hw_compare.en.svg)

- **Capacity sets model fit (95B-class sparse MoE example)**: A `95B × 4-bit` model takes **`~47.5 GB` (`~44.24 GiB`)** in raw weights alone (e.g., [Mistral NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/README.md) lists `95.2B` total / `6.7B` active: tight 4-bit resident weights take `~47.6 GB` / `44.33 GiB`; the `6.7B` active count governs per-token traffic, not resident capacity)—exceeding a `32 GB` discrete GPU before scales and KV cache (RTX 5090 spills over PCIe), while `128 GB` unified-RAM platforms (AMD Ryzen AI Max+ 395 / MaixStation) keep the full model resident locally.
- **Bandwidth sets single-sequence decode**: On [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) (36 layers × 8 KV heads × 128 dim, `4.5 GiB` BF16 KV at 32K), ideal transfer time for `8 GB` weights is **`31.25 / 4.46 / 33.33 ms`** on AMD 395 (`256 GB/s`) / RTX 5090 (`1,792 GB/s`) / Maix-V 7500 (`240 GB/s`), plus **`18.87 / 2.70 / 20.13 ms`** for `4.5 GiB` KV (ideal math, not measured speed).
- **Compute & power shape deployment**: High-TGP GPUs (`575 W`) maximize speed inside `32 GB` VRAM; unified APUs (16C/32T + 8060S + NPU, `126` platform TOPS, `55 W` default TDP) and dedicated NPUs (`Maix-V` explicit OCM + SDMA double-buffering, `256` equiv TOPS) trade peak VRAM bandwidth for compact high-RAM local LLMs—making low-bit weights, sparse MoE, and OCM reuse decisive.

> Sources: [AMD 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) · [AMD Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) · [NVIDIA RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/) · [MaixStation](https://sipeed.com/maixstation/) (published TOPS and TDP/TGP scopes differ; not measured wall power or token/s).

---

## 3. Architecture and experiments

### Level 0 · Maix-V NPU architecture

![Maix-V (Neutron v7) Dual-Core Dataflow and Synchronization Overview](docs/assets/cores.en.svg)

- **Three-layer hardware view**: **Maix-V** (platform generation name, not an ISA) integrates a 4-core **Neutron v7** NPU, 256-bit LPDDR5/5X up to `128 GB` (`8533 Mbps` / `273.056 GB/s` SoC ceiling; actual boards may ship at `7500 Mbps` / `240.000 GB/s`), `4 CONV · 4 TENG · 2 SDMA · 4 DAU` per core, and `Local / Shared OCM` + `SyncManager`.
- 👉 **[Open Level 0 · Full Architecture, Execution Model & 16 EU Control Words →](docs/level0.en.md)**

---

### Level 1 · The instruction set in detail

Decode a 64-bit word, then change a branch target and see which instructions run in the [simulator](docs/flow.en.md).

![Level 1 Core LLM Operators and Performance Flow](docs/assets/level1_flow.en.svg)

- Can the second token change the output at the first position? Remove the mask in the [causal attention example](docs/causal.en.md) and compare the outputs.
- On MaixStation silicon with our own self-compiled 4-core graphs, bursting multi-block weight loads across four compute units cut gate+up projection median latency from `534.5 μs` to `330.6 μs` (`38.42%` paired median savings), while folding multi-head rotation, scoring, and weighted-V loops saved `489.31 / 148.67 / 422.40 μs` per round.
- 👉 **[Open Level 1 · Full 11-Step Index, Self-Compiled Board Micro-Benchmarks & Commands →](docs/level1.en.md)**

---

### Level 2 · Start with stories260K

![Level 2 Minimal End-to-End Model stories260K Verification Loop](docs/assets/level2_story.en.svg)

- Give stories260K the start of a story and let this five-layer model write eight more tokens. Which predictions change if you clear the KV cache between steps?
- Our own OpenMaix-V compiler runs `RMSNorm`, all linear projections, RoPE, 1/2/4-core multi-head attention, `SiLU×Up`, and residual adds across all 5 layers of `stories260K` on MaixStation for 8-step greedy decode (`8/8` tokens exact, `26,624 B` trace byte-identical between board and PC self-sim loopback; `4.35 ms`/step for fused 21-call, `6.49 ms`/step for 4-core 31-call `Heads`; embedding lookup, position tables, KV cache, packing, range checks, and argmax remain on the host), plus 512-step board runs across four weight formats (`182.62 tok/s` free decode in FP4).
- 👉 **[Open Level 2 · Full 5-Step Index & Commands →](docs/level2.en.md)**

---

### Level 3 · Try a 4B model

> **Note**: This open-source toolchain is still under active iteration; it is currently educational in scope and has low runtime efficiency.

- On MaixStation silicon, our self-compiled FP4 batch-prefill prototype has run all 36 layers of the **Qwen3-VL-4B-Instruct** text tower on a 1,592-token prompt: v2.1 reached the first token in `4.234 s` (excluding model load; `~376` input tokens/s, with all 36 layers' K/V and full first-token logits matching the CPU reference byte for byte), `313.7 ms` to first token on a 14-token prompt, and `~25.7` tokens/s decode using the earlier decode graph.
- 👉 **[Open Level 3 · Current 4B Board Progress & Boundaries →](docs/level3.en.md)**

### Level 4 · Run a practical 35B MoE model yourself

TODO

## Run the first example offline

From the repository root, run this command with Python 3.10 or later. It uses the standard library and runs on your CPU.

```sh
python3 guide.py check examples/attention.json
```

Look for `"backend": "cpu_reference"` and the first output row `[2.0, 4.0]`. The first token can only attend to itself. [Walk through the calculation](docs/causal.en.md).

The first command below checks tensor layouts. The second summarizes a sample timing file with warmup and failure handling (5 successes, 1 error, median `4 ms`, P95 `6 ms`). Neither command requires a board.

```sh
python3 llm_ops.py
python3 lab.py timing examples/timing.json
```

The first three commands require only the Python 3.10+ standard library. For the full test suite, install the dependencies in a virtual environment with `python3 -m pip install -r requirements.txt` (see [requirements.txt](requirements.txt)), then run `python3 -B -m unittest discover -s tests -v` and check the skipped count in the summary.

---

## 4. How AI Agents Should Use This Repository

See **[AGENTS.md](AGENTS.md)** for the full agent contract:
1. **Query structured evidence first**: Run `python3 guide.py lookup "*"` to inspect all 8 local bilingual evidence cards ([data/cards.json](data/cards.json)), or search with `python3 guide.py search RMSNorm`. Both `doc` and `url` are repository-relative paths ([data/sources.json](data/sources.json), [data/snapshot.json](data/snapshot.json)), `sha256` digests cover the example files, and each card lists its verification command and expected exit code (`0` for the 7 valid cases, `2` for the `linear.layout` anti-example).
2. **Use `search` as substring lookup**: Extract concise terms (e.g., `python3 guide.py search RMSNorm` → `python3 guide.py lookup norm.rms` to check `avoid`); if `search` returns `[]` (exit `0`), list all via `lookup "*"`; unknown IDs in `lookup` exit `2`.
3. **Verify offline, never guess**: The four main tools (`guide.py` / `schedule.py` / `trace_summary.py` / `lab.py`) return JSON errors with exit code `2` on data validation failure; examples and board measurements are tracked separately by origin.
4. **Report boundaries**: Never treat Maix-V as an ISA or extrapolate specs into measured tok/s; device writes or publishing require explicit authorization.

---

## 5. Community Collaboration & Remote SSH Access (Senior NPU Engine Developers)

We invite systems, compiler, and inference-engine engineers to push MaixStation / Maix-V to its real hardware limits (see **[CONTRIBUTING.md](CONTRIBUTING.md)**; full open tasks, acceptance criteria, and engineering targets are listed in **[Community Roadmap & Open Tasks (docs/roadmap.en.md)](docs/roadmap.en.md)**):

1. **Automatic Graph Recognition & Structural Fusion (For Real Models)**: Automatically detect and fuse multi-head attention, linear attention, gated FFN (SwiGLU + norm/residual), sparse MoE (router scoring, expert selection, and weighted combine), and multi-layer / whole-model graphs straight from model files—verified with same-board before/after comparisons.
2. **Real-Model Efficiency & Silicon Edge-Case Discovery**: Push tiling, OCM reuse, SDMA/compute overlap, low-bit weight packing, and long-context KV management on real LLMs/VLMs, while stress-testing alignment, cross-core sync, cache coherency, and low-precision edge cases into minimal reproducible anti-examples.
3. **Reproducible Board Benchmarks, Anti-Examples & Toolchain Improvements**: Contributing self-compiled `NPU1/2/4` timing records (with raw samples, warmup, failure counts, and same-board before/after diffs), anonymized timeline studies, and new offline operator checks and local evidence cards.

> 🖥️ **Apply for Remote SSH Test Access (Senior Low-Level NPU Engine Developers Only)**
>
> To support deep silicon-bug investigation and low-level NPU/inference-engine optimization, we provide limited remote SSH test units **exclusively for experienced low-level NPU, compiler, and inference-engine developers**:
> - **How to apply**: Email **`support@sipeed.com`** with subject **`[Apply for MaixStation Remote SSH Test]`**;
> - **Include**: Your GitHub profile or prior low-level systems/kernel/engine work (e.g., NPU/GPU kernels, compilers, llama.cpp/vLLM/SGLang/ONNX Runtime optimization) + your target experiment and timeline.
> - *Note: Remote SSH access is reviewed strictly for senior low-level NPU/engine contributors; for general product updates, follow our website and Kickstarter.*

---

## 6. Public Resources

This repository provides OpenMaix-V's own architecture guides, self-contained compiler and offline simulators, reference implementations, and verifiable tooling. We do not distribute closed SDKs, firmware, or model weights. We include measurements from our own board tests for verification. See **[Public Resources (docs/resources.en.md)](docs/resources.en.md)** for the full directory of cited product pages, open standards, and open models. This project is licensed under the **[MIT License](LICENSE)**; external model weights are not bundled in this repository and remain subject to their respective original licenses.
