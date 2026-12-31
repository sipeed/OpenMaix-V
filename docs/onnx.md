# 把线性层导出为可核对的 ONNX 小图

[返回首页](../README.md) · [Level 1 目录](level1.md) · 上一章：[02 · 算子验算与测速](bench.md) · **当前：03 · 导出 ONNX** · 下一章：[04 · 编译与上板](run.md) · [English](onnx.en.md)

问一个具体问题：读入两个词元时，每行有三个特征，投影到两个输出通道，怎样知道一份编译后的结果和原计算一致？先确定输入值、权重布局和预期输出。本章到主机导出为止，该图的三种核数实测见 [Level 1](level1.md)。

## 先手算，再看图

[输入样例](../examples/linear.json) 中 X 的两行为 (1,2,−1) 和 (0,−1,3)。W 的两行为 (1,0,2) 和 (−2,1,1)。每行权重描述一个输出通道，计算时使用 W 的转置。第一个词元的第二个分量是 −2×1+1×2−1−1=−2。第二个词元的第一个分量是 0+0+2×3+1=7。

先跑 `python3 guide.py check examples/linear.json`，不需要安装包。然后用可选的 [ONNX Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html) 小图做另一遍，固定 opset 13、IR 8、transB=1，X 是输入，W 和 bias 是常量。

## 导出与复核

只在已准备依赖的独立 Python 环境里运行。复核环境为 CPython 3.11、NumPy 1.26.4、ONNX 1.17.0、protobuf 5.29.6。脚本不下载文件，不加载其他模型。输出目录必须尚不存在。

```sh
python3 optional/export_linear.py linear_demo
python3 optional/check_linear.py linear_demo
```

生成图经 ONNX 检查器做完整检查，再将序列化结果读回，用 [ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html) 对自建图计算。期望两行分别为 (0,−2) 和 (7,1)。本例数值小且能精确表示，采用逐元素相等。一般浮点图、量化图应另定误差策略。

|文件|含义|
|---|---|
|linear.onnx|单个 Gemm，固定输入 [2,3]、输出 [2,2]|
|X.f32le|6 个单精度数，小端、行优先，共 24 字节|
|Y.f32le|4 个预期输出，共 16 字节|
|manifest.json|生成环境、形状、输出值与三个文件的 SHA-256|

检查程序只用标准库重新计算参考值与摘要，不执行 ONNX。摘要用于发现文件改变，不能认证提供者。两个脚本都不调用设备。

## 下一步：进入自编与模拟

导出并核对完 `linear_demo` 后，可继续在 [控制流与分块模拟](flow.md) 中用 OpenMaix-V 分块模型核对单/双/四核切分，再按 [04 · 自编、模拟与上板](run.md) 完成本地模拟与板端核对。

---

[返回首页](../README.md) · [Level 1 目录](level1.md) · 上一章：[02 · 算子验算与测速](bench.md) · **当前：03 · 导出 ONNX** · 下一章：[04 · 自编、模拟与上板](run.md)
