# Can a later token change an earlier output?

[Home](../README.en.md) · [Level 1](level1.en.md) · [Next · Projections](first.en.md) · [中文](causal.md)

Imagine reading “rain falls” one token at a time. When predicting what follows “rain”, the model must have no access to “falls”. Training often presents the whole sentence at once. Build a single attention head with two positions to see how a causal mask keeps the future hidden.

## Write a small attention function

Create `first_attention.py` in the repository root. Treat each word as one token. We chose the vectors by hand. The query Q matches keys K to decide how much to take from each value V.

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

Run `python3 first_attention.py`. Compare the two lines of output.

|Second value vector|First output|Second output, rounded|
|---|---|---|
|[8, 0]|[2, 4]|[3.9814, 2.6790]|
|[80, 0]|[2, 4]|[27.7586, 2.6790]|

## Where does the future disappear?

Both slices `[:i+1]` matter. Position 0 sees only the first row, so its weight is 1. Position 1 sees both rows. Its scores are 0 and −1/√2. Softmax gives the later value a weight of about 0.3302. Increasing its first component by 72 therefore adds about 23.78 to the first component of the second output.

Remove both slices and rerun the script. The first output now changes too. The model has seen the future. Restore the slices, then run `python3 guide.py check examples/attention.json` to check the [original inputs](../examples/attention.json) against the reference.

## Where do Q, K and V come from?

A Transformer projects each hidden state through three sets of weights to obtain Q, K and V. Next, [write one projection](first.en.md) that maps two three-dimensional inputs to two dimensions each. That example uses its own weights and bias, so its output can differ from the hand-picked Q above. Then [benchmark three operators](bench.en.md) and explore how groups of query heads share keys and values in the [five-layer model](story.en.md).
