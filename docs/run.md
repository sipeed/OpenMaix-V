# 从算子到自编设备图与上板运行

[返回首页](../README.md) · [Level 1 目录](level1.md) · 上一章：[03 · 导出 ONNX](onnx.md) · **当前：04 · 自编、模拟与上板** · 下一章：[05 · 量化与计时](lab.md) · [English](run.en.md)

完成纯 CPU 参考核对与 ONNX 契约导出后，可以用 OpenMaix-V 自有工具链走通“编译 → 本地模拟 → 板端运行”三步。本仓库不附带闭源 SDK、模型权重或设备日志。

## 1. 在电脑上用 OpenMaix-V 自有编译器生成并本地模拟

无需开发板，先在主机上验证控制流汇编、设备图编译与本地回环模拟（完整控制流与双核模拟见 [控制流与分块模拟](flow.md)）：

```sh
# 1) 验证控制流编译与逐步轨迹
python3 -m tools.controlc examples/counter.ctrl --emit run
python3 bin/maix-asm line examples/flow/line.json /tmp/line.om

# 2) 用统一客户端联调本地模拟器（脚本自动起停临时端口，不依赖外部编译器）
python3 client/test_maix_sim.py
```

核对顺序：先锁住纯 CPU 参考输出与输入/输出字节长度，再运行本地设备图模拟并逐字节比对结果；只有本地模拟逐字节一致后，才准备上板测试。

## 2. 在 MaixStation 上通过运行客户端上板

在具备板端运行环境的 MaixStation 上，可按 [调用 NPU](client.md) 编译并启动本地运行服务 `client/npu_serve`（编译时仅链接设备自带运行库），再用同一套 Python/C++ 客户端送图、喂输入、核对输出与计时：

|阶段|动作|需要验证的事实|
|---|---|---|
|准备输入|保存原始小端字节流与 `want_输出名.bin`|核对张量名称、数据类型、形状与实际字节数，不只看元素数|
|载入与查询|`python3 client/client.py info model.axmodel`|核对板端读出的 I/O 契约与本地参考一致|
|缓存与边界|输入前 `flush`，读回前 `inval`，保留保护字节|避免读到旧缓存或遗漏写回（可用 `make pc` 在电脑上先复现检错）|
|预热与计时|`python3 client/client.py run model.axmodel in out 200`|把首次加载、预热、正式重复与端到端耗时分开，失败调用单列|
|逐次核对|比对每次输出与首次输出、与参考输出|若 `unlike the first` 非零或误差超界，立即停止并保存复现输入|

## 3. 对不上时从哪里查

|现象|第一份可比较的证据|下一步|
|---|---|---|
|参考实现与导出图不同|相同输入数组的形状、数据类型和输出|先定位布局或转置差异（见 `examples/wrong_layout.json`）|
|本地模拟与参考不同|逐层中间张量与舍入口径|冻结输入，按输出通道看最大误差与末位差异|
|实板与本地模拟不同|输入原始字节、缓冲长度、对齐与缓存同步|查拷贝长度、对齐、`flush`/`inval` 与保护区字节|
|输出接近但选词不同|分数最高的两个词元与分差|核对后处理、标量精度和并列时的选择|
|核数增加但没有提速|分段耗时、搬运与计算重叠关系|检查串行段、片外访存与同步等待，避免单看理论峰值|

### 本地证据卡复核

运行 `python3 guide.py lookup compiler.control` 与 `python3 guide.py lookup sim.flow` 可查看对应的本地证据卡与复核命令，详见 [数据快照](../data/snapshot.json)。

---

[返回首页](../README.md) · [Level 1 目录](level1.md) · 上一章：[03 · 导出 ONNX](onnx.md) · **当前：04 · 自编、模拟与上板** · 下一章：[05 · 量化与计时](lab.md) · [English](run.en.md)
