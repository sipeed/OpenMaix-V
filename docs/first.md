# 从零写出 LLM 投影矩阵乘（Q / K / V / FFN 最小切片）

[返回首页](../README.md) · [Level 1 目录](level1.md) · 上一章：[01a · 因果注意力入门](causal.md) · **当前：01b · LLM 投影矩阵乘** · 下一章：[02 · 算子验算与测速](bench.md) · [English](first.en.md)

在上一课的[因果注意力](causal.md)里，我们直接手选了 Q、K、V 向量；在真实 LLM 中，每层的 **Q / K / V / O 投影**与 **SwiGLU 门控前馈（Gate / Up / Down）**都反复使用矩阵投影（`Y = X Wᵀ + b` 或无偏置 `X Wᵀ`，实际算力与访存占比随模型结构、上下文长度、批量与缓存复用而变）。打开仓库根目录，准备 Python 3.10 或更新版本，先做一个极小 2 词元投影切片（3 维输入 → 2 维输出，偏置仅作教学设置），核对四个数字。全程可离线完成，无需开发板或第三方包。

## 第一步，规定输入和输出

假设每一行代表一个词元的三个特征，记作 `a, b, c`。同一行要算两个分数。

|分数|计算规则|三个权重|偏置|
|---|---|---|---|
|左列|a + 2c + 1|1，0，2|1|
|右列|−2a + b + c − 1|−2，1，1|−1|

把第一行 `(1, 2, -1)` 代入，左列是 1 − 2 + 1 = 0，右列是 −2 + 2 − 1 − 1 = −2。第二行 `(0, -1, 3)` 得到 7 和 1。先把这四个答案写下来，稍后用它们检查程序。

## 第二步，写一个能跑的模型

在仓库根目录新建空文件 `first_linear.py`，写入以下内容。每一行权重负责一个输出，所以输入行和权重行恰好都含三个数。

```python
x = [[1, 2, -1], [0, -1, 3]]
weight = [[1, 0, 2], [-2, 1, 1]]
bias = [1, -1]

def linear(row):
    scores = []
    for w, offset in zip(weight, bias, strict=True):
        score = offset
        for value, coefficient in zip(row, w, strict=True):
            score += value * coefficient
        scores.append(score)
    return scores

y = [linear(row) for row in x]
print(y)
if y != [[0, -2], [7, 1]]:
    raise ValueError("Check weights and bias")
```

运行 `python3 first_linear.py`，应看到 `[[0, -2], [7, 1]]`。这就是矩阵写法 `Y = X Wᵀ + b` 中的两行输出。这里直接给定权重，跳过训练。

## 第三步，用另一种实现复核

在仓库根目录运行 `python3 guide.py check examples/linear.json`。查看 [输入文件](../examples/linear.json)，确认它与上一步的输入、权重、偏置及预期输出相同。这个命令独立读取 JSON，用浮点运算检查结果。应看到 `backend` 为 `cpu_reference`、`max_abs_error` 为 `0.0`。

试着只把自己程序的偏置改成 `[0, -1]`。左列两个值都会减一，右列保持原样，程序会打印 `[[-1, -2], [6, 1]]` 并报错。若只检查形状，就会放过这个错误。恢复偏置并重新运行。

## 下一步，把计算交给其他工具

到这里你已经有了能独立运行的模型和四个可核对的答案。要交给编译器，先看[如何导出 ONNX 小图](onnx.md)。导出器读取仓库中的 JSON，修改自己的 Python 文件不会改变导出结果。导出需要额外依赖。

接下来再看[自编、模拟和运行](run.md)，先在 OpenMaix-V 本地模拟器中逐步核对这四个数字，再上板验证。

---

[返回首页](../README.md) · [Level 1 目录](level1.md) · 上一章：[01a · 因果注意力入门](causal.md) · **当前：01b · LLM 投影矩阵乘** · 下一章：[02 · 算子验算与测速](bench.md) · [English](first.en.md)
