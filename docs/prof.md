# 剖析器与原生 SVG 可视化工具（`maix-prof` / `prof.py`）

[返回首页](../README.md) · [Level 0](level0.md) · [Level 1](level1.md) · [English](prof.en.md)

`bin/maix-prof`（入口脚本 `prof.py`）是 `OpenMaix-V` 原创的零依赖剖析与可视化工具（仅需 Python 3.10+ 标准库，在仓库根目录运行），支持两类核心工作流并严格区分来源与时间单位：

## 一、NPU 采样、ISA 剖析与关联报告

1. **`maix-prof profile`（读入 `/proc/ax_proc/npu/top_detail` 并聚合）**：
   - 直接解析 MaixStation 板端 `/proc/ax_proc/npu/top_detail` 文本（支持文件路径、标准输入 `-`，在板端省略路径时默认读 `/proc/ax_proc/npu/top_detail`）。
   - 按 `task_id / start / waiting / prepare_ns / running_ns / queue / name / status` 列解析，自动检出并列出 `TIMEOUT / ERROR / CANCELED / FAIL` 或非正运行时间异常行，不混入成功统计。
   - 按模型子图与队列分别汇总 `running_us` 与 `prepare_us` 的最小值、中位数、P95（统一采用 `lab.py` 第 `⌈0.95n⌉` 项口径）、最大值与 `prepare` 占比；支持 `--model <子串>` 过滤、`--format json|text` 及 `--svg out.svg`。

```sh
python3 bin/maix-prof profile examples/top_detail_sample.txt --format text
cat examples/top_detail_sample.txt | python3 bin/maix-prof profile - --model line_demo
```

2. **`maix-prof isa`（程序指令字与执行单元分布统计）**：
   - 离线解析 `OpenMaix.line.1`（`.om`）、`.ctrl` 控制流源（仅解析语法树，不执行）、调度器汇编、64 位十六进制字列表或 64 位小端 `.bin` 流。
   - 统计各条流与合计的 16 类操作码直方图、五大功能分类占比、目标执行单元（`LDI`/`MV` 的 `eu` 字段）、`WAIT_AUTH` 授权单元掩码与保留位非零字计数。

```sh
python3 bin/maix-asm line examples/flow/line.json /tmp/line.om
python3 bin/maix-prof isa /tmp/line.om --format text
python3 bin/maix-prof isa examples/counter.ctrl --format text
```

3. **`maix-prof correlate`（板端采样与 ISA / 传输字节数关联）**：
   - 把 `top_detail` 运行耗时与静态程序指令字统计关联，计算换算口径的 `words/us`、`ns/word`；提供 `--bytes <字节数>` 时同时给出按十进制 `GB/s`（`10^9 B/s`）折算的中位与 P95 等效带宽（明确标为由 `--bytes` 与运行时间折算，不等同于原始 DRAM 硬件计数器）。

```sh
python3 bin/maix-prof correlate examples/top_detail_sample.txt /tmp/line.om --model line_demo --bytes 32 --format text
```

4. **`maix-prof svg`（由 `top_detail` 生成独立 SVG 拆解图）**：
   - 将逐条任务的 `running` 与 `prepare` 微秒堆叠绘制为独立 SVG（异常行标红，附中位与 P95 参考线，并保留原始 `origin` 标注）。

```sh
python3 bin/maix-prof svg examples/top_detail_sample.txt /tmp/top_detail.svg --lang zh
```

## 二、模拟器时间线、板测多核与回归对比

5. **`maix-prof trace`（任务时间线剖析与甘特图）**：
   - 兼容本地模拟器逐步轨迹（`origin: "sim"`、`time_unit: "model_cycle"`）、自编 `.axmodel` 的图级工作量导出（`bin/maix-sim graph-trace`）与 Chrome Trace（`ph: "X"`）。
   - 计算总跨度（`span`）、全部事件覆盖（`event_coverage_pct`）、非停滞工作覆盖（`work_union` / `work_coverage_pct`）、停滞统计（`stall_union` / `stall_only_union`）、各通道占比、Top 空隙、独占 DDR 换入换出时间及片上缓冲 `slot` 读写冲突；传 `--svg out.svg` 生成独立 SVG 甘特图。
   - 注：`bin/maix-sim graph-trace` 按每核搬运字节、乘加次数、向量元素与循环次数折算理论 `model_cycle`（假设各核独立、核内串行，不计争用、重叠、屏障、IDMA 与运行时开销，未校准实板时延）。

```sh
python3 bin/maix-prof trace examples/trace.json --svg /tmp/trace_gantt.svg --lang zh
python3 bin/maix-sim graph-trace /tmp/model.axmodel > /tmp/graph_trace.json
python3 bin/maix-prof trace /tmp/graph_trace.json --svg /tmp/graph_gantt.svg --lang zh
```

6. **`maix-prof board`（板测多核加速比汇总与对比图）**：
   - 读取用户实测目录中的 `<name>_npu{1,2,4}.json`（如 `maix-bench run --json timing` 生成的逐次采样），按 `lab.py` 同一口径现场复算并自动配对 `NPU1 / NPU2 / NPU4` 加速比。

```sh
python3 bin/maix-prof board <timing_dir> --svg /tmp/board_scaling.svg --lang zh
```

7. **`maix-prof inspect`（单图逐次耗时序列与预热/异常可视化）**：
   - 检查单份计时文件的预热次数、正式尝试次数、失败计数、中位数与 P95，并可绘制带中位线与 P95 参考线的逐次耗时分布 SVG。

```sh
python3 bin/maix-prof inspect examples/timing.json --svg /tmp/timing_series.svg --lang zh
```

8. **`maix-prof diff`（优化前后回归对比与 CI 门禁）**：
   - 同源同单位比对两份时间线或两份板测计时 JSON，输出中位差值、P95 差值、加速比、独占 DDR 换入换出变化与冲突数变化；支持 `--max-regress-pct` 在性能回退超阈值时返回退出码 `3`，跨来源/跨单位比对直接拒绝（退出码 `2`）。

```sh
python3 bin/maix-prof diff <before_npu1.json> <after_npu4.json>
```

## 错误处理与证据边界

- 输入缺字段、空文件、非正时长、非法 JSON、未知来源或文件超 8 MiB / 100,000 记录时统一输出 JSON 错误到标准错误并返回退出码 `2`。
- `examples/top_detail_sample.txt` 显式标为 `origin: example_procfs`，仅用于离线演练格式，不代表实板实测成绩；真实板端采集默认标为 `board_procfs`。
- `sim`（`model_cycle`）、`synthetic`、`compiler_estimate`、`board`（`sync_call` ms）与 `board_procfs`（`top_detail` us）严格隔离，绝不混算或冒充。

---

[返回首页](../README.md) · [Level 1](level1.md) · [English](prof.en.md)
