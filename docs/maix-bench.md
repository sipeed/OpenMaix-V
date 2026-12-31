# NPU 小程序离线核验与测速框架（`maix-bench`）

[返回 Level 1](level1.md) · [English](maix-bench.en.md)

`maix-bench` 是 OpenMaix-V 的基准定义与运行校验框架，覆盖 **15 类、29 种配置**（核间归约计划、条件分支、循环、四位权重矩阵乘与稀疏专家路由）。每类用例都自带多组输入和纯 CPU 参考答案，运行框架会在每次调用时逐字节核对输出，并把耗时与一致性结果分开记录。

## 1. 查看 15 类基准定义与核间传话方案

```sh
python3 bin/maix-bench list
python3 bin/maix-bench plans
```

15 类基准分为四组：
- **核间归约与传话（7 类）**：`echo`、`pairs`、`ring_pass`、`ring_gather`、`ring_sum`、`exchange`、`halving`（`plans.py` 用纯 Python 演练每种传法的轮数与传送量）。
- **运行时条件与循环（4 类）**：`branch`、`branch_skip`、`loop`、`wait`（相邻输入组交替只改 `flag` 或只改 `X`，用于区分“条件未生效”与“输入未刷新”）。
- **四位权重矩阵（2 类）**：`fp4_matmul`、`fp4_gate`（权重占 4 位，每 16 个数共用一个 FP8 E4M3FN 缩放，`fp4.py` 负责压缩与还原）。
- **稀疏专家路由（2 类）**：`experts`（BF16）、`experts_fp4`（FP4），对比分散挑专家与集中挑同两个专家。

## 2. OpenMaix-V 自有编译器离线核验（15 类 29 种配置 · 主机模拟）

无需开发板或任何外部编译器，通过统一入口 `bin/maix-bench` 与 `bin/maix-asm` 可直接使用 OpenMaix-V 自有编译器与本地文件模拟器离线覆盖全部 15 类 29 种配置（**均为主机端本地模拟，非板测**）：

```sh
# 1) 列出并离线运行全部 29 种自编功能路径（或按 --case 单跑）
python3 bin/maix-bench native --list
python3 bin/maix-bench native --case loop

# 2) 分项调用：7 类 13 张集合图 / 条件分支与循环 / shift / 4 类整形状矩阵与专家
python3 bin/maix-bench collective --out /tmp/collect13
python3 bin/maix-bench conditional --out /tmp/cond29
python3 bin/maix-sim graph-trace /tmp/cond29/loop0/model.axmodel --control 100
python3 bin/maix-bench shift branch_skip
python3 bin/maix-bench tile-check fp4_matmul --cores 4

# 3) 自有编译器 CLI 直接生成多核/长 K 流式图与本地替身
python3 bin/maix-asm graph examples/flow/twin.omk /tmp/attend8.axmodel --cores 4
python3 bin/maix-asm stream g128 9728 /tmp/g128_19.axmodel
python3 bin/maix-client stand-in --native
```

- **边界说明**：以上提供本仓库 15 类 29 种配置的主机本地模拟结果覆盖，不代表实板性能；`collective` 与 `wait` 用共享输入实现功能与归约次序，不含物理核间传输或真实跨核等待；`tile-check` 对多次自编设备图逐指令模拟并由主机管理切片、路由、加权合并与跨 K 部分和，非单张整图。若需复现完全一致的 `.axmodel` 字节摘要，请固定 `onnx==1.17.0` 与 `flatbuffers==25.2.10`（其他 `flatbuffers` 版本生成的等价容器可能因尾部 vtable 共享编码差十余字节）。

## 3. 加入并运行自己的自编图

任何用 OpenMaix-V 编译生成的图都可以加入 `maix-bench` 运行目录，在 MaixStation（`client/npu_serve`）或电脑本地替身（`client/stand_in.py --native`）上批量验算和测速：

```sh
# 1) 注册自编图与多组输入/参考输出（my_inputs/0/, 1/, ... 含 输入名.bin 和 want_输出名.bin）
python3 maix-bench/bench.py add out my_op 4 my_op.axmodel my_inputs --close 0.999

# 2) 在板端运行（先按 docs/client.md 启动 npu_serve）
python3 maix-bench/bench.py run out my_op --times 200 --json timing

# 3) 在电脑上配合本地替身核对结果（时间一栏留空，电脑耗时不代表 NPU）
python3 client/stand_in.py --native &
python3 maix-bench/bench.py run out my_op --times 5 --warmup 0

# 4) 只测一张图（全零输入，不核对结果，报最小/中位/P95）
python3 maix-bench/bench.py time model.axmodel --runs 50
```

`run`、`add` 和 `time` 只用 Python 标准库。连别的地址用 `--server 地址:端口`，或者设环境变量 `NPU_SERVER`。

## 4. 结果怎么读与查哪些错

| 列 | 意思 |
| :--- | :--- |
| `median ms`、`P95 ms` | 去掉预热后，一次调用用时的中位数和第 95 百分位。连的是电脑替身时为 `-` |
| `answer` | `every number equal` 表示每个数与 CPU 答案完全相同；低位量化程序打印最低余弦 |
| `unlike the first` | 同一组输入，后来的结果和第一次有任何一个字节不同的次数 |

运行器自动检出六类故障：**上一次结果冒充这一次**（轮换多组不同输入）、**输入未更新**、**图文件校验值被篡改**、**缺输入或参考文件**、**输出含 NaN**、**同输入结果不稳定**（`unlike the first > 0`）。有任意 `FAIL` 时退出码为 `1`，在真机上立刻停止后续用例。

## 5. 画图和比较

```sh
python3 prof.py board timing                         # 汇总 timing/ 下多核 JSON 的中位数与加速比
python3 prof.py inspect timing/my_op_npu4.json       # 查看单图逐次耗时
```

## 6. 检查这套工具

```sh
python3 maix-bench/test_bench.py     # 30 项，不到 1 秒，不需要板子
```

## 文件

| 文件 | 内容 |
| :--- | :--- |
| `bench.py` | 入口：`list`、`add`、`run`、`time` |
| `cases.py` | 15 类基准的输入构造与纯 CPU 正确答案 |
| `plans.py` | 核与核传话的安排，支持纯 Python 演练 |
| `fp4.py` | 四位权重的压缩和还原 |
| `test_bench.py` | 30 项离线故障注入与回归单测 |
