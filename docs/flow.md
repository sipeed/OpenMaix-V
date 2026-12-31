# 控制程序的编译与模拟

[Level 1](level1.md) · [English](flow.en.md)

编译器把程序翻译成指令。模拟器读入这些指令，跟踪寄存器、存储器和输出怎样变化。我们先拆开一个指令字，再让两段程序配合工作，最后编译一个生成八个数的小程序，核对输出的每个字节。以下命令在仓库根目录运行，使用 Python 3.10 或更高版本。只有可选的文件封装步骤需要额外的库。

## 核对一个控制字

```sh
python3 -m tools.control unpack 0x12345678001203a1
python3 -m tools.control pack '{"op":"LDI","values":{"eu":3,"address":18,"value":305419896}}'
python3 -m tools.control layout SYNC
```

第一行解出 LDI，第二行还原原值。第三行列出起始位和宽度。低八位决定这张表里的名称，未说明的位存进 other。0x100 和全零都会归入 NOP，前者的 other 是 256。能解码不代表该字一定被执行。更不能据此写入硬件。

## 运行一对程序

```sh
python3 -m tools.flowasm examples/flow/send.flow -o send.mvf
python3 -m tools.flowasm --disassemble send.mvf
python3 -m tools.flowsim send.mvf examples/flow/receive.flow > flow.json
```

MVF1 是本项目为解释执行顺序设计的格式。它和上面的控制字表只共享操作名称及编号。操作数、跨核握手和延迟都由本实验定义。不能将 .mvf 作为板端程序。每份程序有 16 个 32 位寄存器。核间共享 65536 个字地址，未初始化读取会失败。

发送核把 20 加 22 写到地址 8，再发出中断、同步值和一个许可。接收核依次等到三个条件满足，读取地址 8，复制给 r3。两个核到达同一栅栏才可退出。检查 memory 的 8、registers 的第二行第 4 列，均为 42。合计 20 个模型周期。读写默认占 3 周期，SLEEP 按参数等待，其余默认 1 周期。

将接收核中的 WAIT 1, 9 改成 WAIT 1, 8 会报告死锁。将发送核的 22 改为 -20，分支会跳到 zero，r3 变为 4294967295。events 中的 pc 是执行时的位置，ts 和 dur 是模型周期，不是实测时延。可用 --limit 限制执行周期。

## 改一个数，检查实际走过的分支

[源程序](../examples/flow/branch.ctrl)用上面的 64 位字段表，和 MVF1 分开运行。以下命令输出十六进制小端字节、带字段的汇编清单和逐步执行轨迹。

```sh
python3 -m tools.dispatch assemble examples/flow/branch.ctrl
python3 -m tools.dispatch listing examples/flow/branch.ctrl
python3 -m tools.dispatch simulate examples/flow/branch.ctrl > branch.json
```

汇编时，未写的字段为零。offset=@标签 计算相对当前指令的字偏移。可以把多个源文件按顺序传给同一个命令。未定义的标签、超出位宽的数或重复字段都会报错。

- 20 加 22 得 42。STM 写到字节地址 16，LDM 读回。BRANCH_Z 不跳，MV 将 42 写入 TENG0 的寄存器 12，JUMP 跳过 LDI。执行 13 条指令，17 个模型周期。
- 把 immediate=22 改为 immediate=0xffffffec。32 位加法回绕到 0，分支跳到 zero，LDI 写入 99。执行 12 条指令，16 个模型周期。
- 两份程序各有两个全零字。只有 EXIT 前的一个进入轨迹。比较 counts 和 events，不要把文件中的零字数量直接当成执行次数。

这个单核实验支持 11 类控制字的部分字段。内存地址按 4 字节对齐，LDM 与 STM 仅做普通搬运，MV 限全掩码和低 32 个寄存器。用 5 位或 6 位解释 MV 起始寄存器的差别在这里不会影响结果。SYNC 只支持本地立即数，等待条件是现值达到设定值。WAIT 只接受零屏蔽，因为本例按顺序完成写入。描述符快照记录寄存器写入，不启动计算引擎。ADD 模式 3、其他未支持的字段组合、未初始化的读取、循环超限都会报错。这个模型的 STM 行为和周期成本是实验假设。SLEEP、INTERRUPT、WAIT_AUTH、BARRIER、SEMAPHORE 在此模式只做字段检查。两个软件实验都不能证明芯片实际执行了这些动作。

## 十组对照

运行 `python3 -m tools.probes > pairs.json`。每组保存两份源码、十六进制字、路径和观测量。所有输入都由本地汇编器产生。没有向设备提交控制字。

|操作|只改变什么|软件观测 A / B|
|---|---|---|
|NOP|将 EXIT 从第二个字移到第一个字|执行的 NOP 数 1 / 0，两份均含两个零字|
|JUMP|目标移到写 99 的语句前|寄存器 1 为 42 / 99|
|BRANCH_Z|条件值 0 / 1|寄存器 1 为 42 / 99|
|STM|偏移 4 / 5 个字|写入字节地址 16 / 20|
|EXIT|将提前退出替换为空操作|寄存器 1 为 42 / 99|
|SLEEP|延迟字段 0 / 7|EXIT 发出时刻 1 / 8|
|INTERRUPT|发出事件 / 空操作|模型记录 1 / 0 个事件|
|WAIT_AUTH|固定授权掩码 2，请求 2 / 4|退出 / 到达步数上限|
|BARRIER|第二个核参与 / 跳过|退出 / 到达步数上限|
|SEMAPHORE|双方使用同槽 / 异槽|退出 / 到达步数上限|

前五项用单核电脑模拟器。后五项为自写模拟器设定的同步与计时规则（输出 JSON 中以 `model="hypothesis"` 区分，不计为芯片规格）：延迟取字段加一，授权要求覆盖所请求的每一位，所有参与核须同时到达栅栏，信号量模式 0 在下一拍发布许可、模式 1 消耗一个许可，中断仅计数；64 周期上限用于终止刻意构造的阻塞反例。真实芯片行为需以独立执行路径、时间戳、回读或事件记录为准，不可直接将刻意缺失配对事件的反例送上设备。

## 编译并运行一行数据

[读回实验](opcodes.md)最后得到八个数。这八个数怎样到达输出？这里在同一颗核上运行两条指令流。一条生成数据，另一条准备搬运。双方在屏障会合，随后才开始搬运。

打开 [line.json](../examples/flow/line.json)。初始值是 1，每写一个字就把二进制指数加 1，最后用第 0 个字覆盖末尾。文件还选择搬运单元 SDMA0，并指定不插入额外的 NOP。

```sh
python3 bin/maix-asm line examples/flow/line.json line.om
python3 bin/maix-sim line line.om
```

每次编译用一个新文件名。中间文件只保存两列 64 位指令字，没有原来的参数或预先算好的答案。模拟器逐条解码，重建读取、搬运和输出三个队列，检查请求的单元和目标单元是否一致，生成 32 字节输出。读成浮点数就是 `1 2 4 8 16 32 64 1`。

把 `read` 改为 1，`nop` 改为 true，重新编译，末尾会变成 2。把 `power_step` 改为 −1，看看数值怎样逐次减半。模拟器只校验授权掩码是否与配置相符，无法预测设备会等待多久。

### 可选的文件封装

安装 `onnx==1.17.0` 和 `flatbuffers==25.2.10`。第一条命令在内存中重建四份文件，逐一比对板测记录中的摘要。第二条把一份文件保存到本地。两条命令都不连接设备。

```sh
python3 bin/maix-asm link-line --verify
python3 bin/maix-asm link-line --source examples/flow/line.json --out line.axmodel
```

四个板测样例分别是默认程序、插入 NOP、保留 NOP 并改读第 1 个字、默认程序改用 SDMA1。其他参数组合只按软件实验看待。这个小程序只写一行数据，声明的输入没有参与计算。

## 把投影分给多个核

[投影配置](../examples/flow/projection.tile)将行和输出通道各切成长度 1 的块。用与第一个投影实验相同的输入，先看分块描述符，再运行数值模型。

```sh
python3 -m tools.tiles examples/flow/projection.tile examples/linear.json --plan
python3 -m tools.tiles examples/flow/projection.tile examples/linear.json > tile.json
python3 prof.py trace tile.json --svg tile.svg
```

输出是 [[0, -2], [7, 1]]。四个块轮流分给两个核，每核两个槽。每个槽装入 3 个 BF16 输入（6 字节）、3 个有符号四位权重（按行补齐到 2 字节）、1 个 BF16 偏置（2 字节）和 1 个 FP32 输出（4 字节），共 14 字节。把 ocm 从 64 改成 27 就放不下两个槽。s4 只接受 −8 到 7 的整型权重，偶数索引放低半字节。也可用 weights=bf16。

每个块依次装入、投影、加偏置、写回。每种单元同一时间只服务一个块。写回结束才能重用该槽。实验假设每次操作有 1 周期启动成本，传输每周期 32 字节，投影每周期 32 个乘加，偏置每周期 8 个数，均向上取整。模型不计共享总线争用。它生成的是本仓的 JSON 调度描述符，不是设备二进制或物理执行单元的实测参数。

|核数|每核 1 槽的模型周期|每核 2 槽的模型周期|
|---|---|---|
|1|32|18|
|2|16|10|
|4|8|8|

四核时每核只分到一块，没有下一块可以提前装入。再加一个槽不会缩短这个模型的时间。

## 复核批量字段处理

可选实验需要支持 C++17 的编译器。在干净的仓库副本中构建本地程序。验证脚本会执行指定的文件，只传入自己从所附源码编译的程序。

```sh
c++ -std=c++17 -O3 native/wordbatch.cpp -o wordbatch
python3 -m tools.verify_native ./wordbatch --repeats 50000
```

第一轮逐项核对 16 类共 2976 个合成字的字段和未分配位，再检查空输入、截断和未知操作码是否报错。第二轮对重复排列的 6 个合成字核对重编码、分类计数和加权字段和。50000 组即 30 万个字。C++ 路径按 32 KiB 输入块处理，计时包括进程启动和管道。Python 路径逐字建立字典。比较的是两种具体程序处理固定样本的开销，不能据此预测模型编译时间。
