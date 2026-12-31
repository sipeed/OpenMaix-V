# 只改后一个词，前一个词的输出会变吗？

[返回首页](../README.md) · [Level 1 目录](level1.md) · **当前：01a · 因果注意力入门** · 下一章：[01b · LLM 投影矩阵乘](first.md) · [English](causal.en.md)

想象一个模型正读到“今天 下雨”。预测“今天”后面是什么时，模型还不能看到“下雨”。训练时整句往往一起送进去，怎样保证这一点？写一个只有两个位置、一个头的因果注意力，就能亲手检查。

## 先写十几行 Python

在仓库根目录新建 `first_attention.py`。把“今天”和“下雨”各看作一个词元。下面的数字是手工选的教学向量。Q 用来发起查询，K 用来匹配，V 是最终要加权取回的内容。

```python
import math

q = [[1, 2], [2, -1]]
k = [[1, 2], [0, 1]]
v = [[2, 4], [8, 0]]

def attention(i):
    scores = [sum(a*b for a,b in zip(q[i], key)) / math.sqrt(2) for key in k[:i+1]]
    peak = max(scores)
    weights = [math.exp(s - peak) for s in scores]
    total = sum(weights)
    return [sum(w*x for w,x in zip(weights, col)) / total for col in zip(*v[:i+1])]

print(attention(0), attention(1))
v[1] = [80, 0]
print(attention(0), attention(1))
```

运行 `python3 first_attention.py`。观察两次打印的结果。

|第二个位置的 V|第一个位置输出|第二个位置输出，约值|
|---|---|---|
|[8, 0]|[2, 4]|[3.9814, 2.6790]|
|[80, 0]|[2, 4]|[27.7586, 2.6790]|

## 哪一行挡住了未来？

关键在两个切片 `[:i+1]`。位置 0 只能读第一行，唯一的权重是 1。位置 1 可以读两行，两个分数分别是 0 和 −1/√2。经过 softmax，后一个位置的权重约为 0.3302。第二个 V 的第一项增加 72，第二个输出的第一项就增加约 23.78。

试着同时去掉两个切片再运行。第一个位置的输出也会跟着变，这说明未来信息泄漏了。恢复切片后用 `python3 guide.py check examples/attention.json` 对照[第一组输入](../examples/attention.json)的参考答案。

## Q、K、V 从哪里来？

真实模型会把每个位置的隐藏状态分别乘上三组权重，得到 Q、K、V。下一步[自己写一次投影](first.md)，把两个位置的三维输入映射到二维。这个例子使用另一组权重与偏置，输出不用和本页手选的 Q 相同。接着[测三个基础算子](bench.md)，最后在[五层微型模型](story.md)中看多组查询头如何共享 K、V。

---

[返回首页](../README.md) · [Level 1 目录](level1.md) · **当前：01a · 因果注意力入门** · 下一章：[01b · LLM 投影矩阵乘](first.md) · [English](causal.en.md)
