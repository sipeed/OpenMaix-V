# 调用 NPU：同一份程序，在板上跑，也能在电脑上先跑通

[返回 Level 1](level1.md) · [English](client.en.md)

编译好的图要送进 NPU、给输入、取输出。`client/` 用公开的引擎接口做这件事，有三种用法：

| 你想做的事 | 用什么 | 在哪里跑 |
| :--- | :--- | :--- |
| 用 Python 调 NPU | `client.py` 连 `npu_serve` | Python 在板上或电脑上，NPU 在 MaixStation |
| 用 C++ 直接调 NPU | `npu.h`、`run_op.cpp` | MaixStation |
| 手边没有板子，先查程序对不对 | 同样的 Python / C++，连 `stand_in.py` | 电脑 |

## 1. 在 MaixStation 上

系统自带 `g++` 和 `make`。编译板端程序时通过 `SDK=...` 指定设备自带的运行库目录（仅用于链接板端运行库；本仓库不附带外部头文件或二进制库）。

```sh
cd client
make SDK=/path/to/device/runtime
./npu_serve &                                  # 只在本机 127.0.0.1:8861 等着
python3 client.py info model.axmodel           # 看输入输出的名字、类型、形状
python3 client.py run  model.axmodel in out 200  # in/ 里放 输入名.bin；跑 200 次
```

`in/` 里若有 `want_输出名.bin`，会顺便报最大差和余弦。跑多次时，会数出有几次结果和第一次不一样。

在自己的程序里：

```python
from client import Device

with Device() as npu:
    g = npu.load("model.axmodel")
    y = g.run({"X": x})["Y"]        # x 可以是 numpy 数组，也可以是标准库的 array
    print(y[0, 5], g.us)            # 一个数；这次 NPU 调用用了多少微秒
```

`client.py` 只用标准库，板上不用装任何东西。

从电脑连板子，先开一条加密通道，再照样运行：

```sh
ssh -N -L 8861:127.0.0.1:8861 root@<板子地址>
```

`npu_serve` 没有密码，不要让它直接对外网开放。它一次只接待一个客户端，后来的要等前一个断开。

## 2. 在电脑上

需要 `g++`、`numpy`、`onnx`。

```sh
cd client
python3 stand_in.py &               # 冒充一块板子
python3 client.py run model.onnx in out
```

- 给 `.onnx`：用 onnx 的参考实现算，查**程序和构图**对不对。
- 给自己写的格式：`--with 文件.py` 接自己的模拟器，文件里写一个 `load(data)`。
- 给自己的编译器编出来的程序：直接传 `--native`，或用 `--with client/maix_sim.py` 交给 OpenMaix-V 自己的模拟器。

```sh
python3 bin/maix-asm line examples/flow/line.json line.om    # 自己的编译器
python3 client/stand_in.py --with client/maix_sim.py &
python3 client/client.py run line.om in out                  # in/X.bin 是 4 个字节，程序不用它；out/Y.bin 是 8 个 FP32 数
```

整条链路完全使用 OpenMaix-V 自有编译器与本地模拟器。`python3 client/test_maix_sim.py` 用两组参数核对：从客户端取回的 32 个字节和直接调模拟器得到的相同。

C++ 程序不改一个字，也能在电脑上编译运行：

```sh
make pc
pc/run_op model.onnx in out
```

电脑上显示的微秒是电脑的时间，**不能当作 NPU 的速度**。

## 3. 两张图接起来，中间不搬数据

大模型一层一张图。前一层的输出就是后一层的输入，`join` 让两张图共用同一块内存，`series` 让整串图在板上一口气跑完：

```python
b.join("A", a, "Y")                 # b 的输入 A 直接读 a 的输出 Y
a.run({"X": x}, calls=0)            # 只送输入，不跑
us = npu.series([a, b])             # 依次跑 a、b，返回每张图的用时
y = b.run(calls=0)["B"]             # 只取结果
```

## 4. 最容易错的一处：缓存

CPU 写内存先写进缓存，NPU 看不到缓存。所以：

- 写完输入，要 `flush`，把缓存推到内存；
- 读输出前，要 `inval`，把旧缓存扔掉。

漏掉一次，程序不报错，结果却是旧的，而且时对时错。`stand_in.py` 配合 `make pc` 编出来的程序会**故意**让这种错每次都出现：测试里各删掉一行 `flush`、`inval`，两次都能查出来。

## 5. 检查这套工具

在已安装 `g++`、`numpy`、`onnx` 的环境中运行（不需要板子，也不需要板端运行库）：

```sh
# 1. 在 client/ 目录跑客户端 22 项测试（约 10 秒）
python3 test_client.py

# 2. 在仓库根目录跑本地 tiles 模拟器联调测试（仅测本地模拟器后端，未接真机）
python3 client/test_tile_link.py
```

同一组测试分别对 `stand_in.py` 和电脑版 `npu_serve` 跑：数值、重复、保留输入、连接两张图、连续运行，以及送错名字、错长度、错类型后连接是否还能用。

## 现在没有的

- 后台排队：一次调用做完才接下一次。多张图连续跑用 `series`。
- 多个程序同时用：`npu_serve` 一次只接一个。
- 动态形状：每张图的输入输出大小是固定的。
