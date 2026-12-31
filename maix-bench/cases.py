"""What is measured: the inputs, the right answer worked out on the CPU, and which kernel to compile."""
import numpy as np

import fp4
from plans import cut

LENGTH = 4096
EXACT = 1.0


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def silu(x):
    return x / (1 + np.exp(-x))


class Case:
    """feed(rng, cores, n) makes input set n; answer(feed, cores) is the CPU result; close is the lowest cosine
    accepted (EXACT means every number must be equal); forms are the data types numpy cannot name; sets, if given,
    is the number of input sets whatever the command line asks for."""

    def __init__(self, about, cores, feed, answer, build, close=EXACT, forms=None, fixed=(), sets=None):
        self.about, self.cores, self.feed, self.answer, self.build = about, cores, feed, answer, build
        self.close, self.forms, self.fixed, self.sets = close, forms or {}, fixed, sets

    def feeds(self, cores, sets):
        """Several input sets. Weights stay the same, the rest changes, so an old result never looks right by luck."""
        rng = np.random.default_rng(20261231)
        out = [self.feed(rng, cores, n) for n in range(self.sets or sets)]
        for f in out[1:]:
            f.update({name: out[0][name] for name in self.fixed if name in f})
        return out


def whole(rng, *shape):
    """Whole numbers: sums are exact in FP32 whatever the order."""
    return rng.integers(-1000, 1000, shape).astype("<f4")


def messages(name, about, cores, answer):
    def build(cores):
        import kernels
        return kernels.messages(name, LENGTH)(cores)
    return Case(about, cores, lambda rng, c, n: dict(X=whole(rng, c, LENGTH)), lambda f, c: dict(Y=answer(f["X"])), build)


def everyone(x):
    return np.repeat(x.sum(0, keepdims=True), len(x), 0)


def gathered(x):
    return np.repeat(np.concatenate([x[c, a:b] for c, (a, b) in enumerate(cut(LENGTH, len(x)))])[None], len(x), 0)


def echoed(x):
    y = x.copy()
    y[1] = x[0]
    return y


TURNS = (1, 0), (0, 0), (0, 1), (1, 1)                          # (flag, which X): one of the two changes from each set to the
                                                                # next, and from the last back to the first


def branch_feed(rng, cores, n):
    x = np.arange(16, dtype="<f4")[None]
    flag, which = TURNS[n % 4]
    return dict(flag=np.array([flag], "<i4"), X=70.5 + x + 8 * which, D=28.5 - x)


def skip_feed(rng, cores, n):
    turn = np.roll(np.eye(256, dtype="<f4"), 1, 1)              # every product shifts the columns by one
    flag, which = TURNS[n % 4]
    x = np.random.default_rng(which).integers(0, 100, (256, 256)).astype("<f4")
    return dict(flag=np.array([flag], "<i4"), X=x, W=turn)


TURN_COUNTS = 100, 200, 400, 300                                # never 0: the loop looks at the count after each turn


def loop_feed(rng, cores, n):
    return dict(count=np.array([TURN_COUNTS[n % 4]], "<i4"), X=whole(rng, 1, 16))


STEPS, ROWS = 32, 64


def wait_feed(rng, cores, n):
    flag, which = TURNS[n % 4]
    x = np.random.default_rng(10 + which).integers(0, 100, (2 * ROWS, 256)).astype("<f4")
    return dict(flag=np.array([flag], "<i4"), X=x, W=np.roll(np.eye(256, dtype="<f4"), 1, 1))


def wait_answer(f, cores):
    """Each core returns the rows of the other; those of core 0 went through the products first."""
    return dict(Y=np.concatenate([f["X"][ROWS:], np.roll(f["X"][:ROWS], STEPS * f["flag"][0], 1)]))


def packed(names, matrices):
    """Three inputs per matrix: four-bit codes, block scales, matrix scale."""
    out = {}
    for name, m in zip(names, matrices):
        codes, scale, scale2 = fp4.pack(m)
        out.update({"W" + name: codes, "S" + name: scale, "G" + name: np.array([scale2], "<f4")})
    return out


def opened(f, name):
    return fp4.unpack(f["W" + name], f["S" + name], f["G" + name][0]).astype("f8")


def matmul_feed(rng, cores, n):
    return dict(X=rng.normal(size=(64, 1024)).astype("<f4"), **packed([""], [rng.normal(size=(2048, 1024))]))


def gate_feed(rng, cores, n):
    return dict(X=rng.normal(size=(64, 1024)).astype("<f4"), **packed("GUD", [rng.normal(0, 0.05, s) for s in ((3072, 1024), (3072, 1024), (1024, 3072))]))


WORDS, WIDTH, INNER, EXPERTS, CHOSEN = 8, 512, 1024, 16, 2


def expert_feed(four_bit):
    def feed(rng, cores, n):
        """Input set 0 spreads the words over many experts, set 1 sends every word to the same two."""
        x = rng.normal(size=(WORDS, WIDTH))
        x = x if n % 2 == 0 else x[:1] + 0.001 * x
        size = (EXPERTS, INNER, WIDTH), (EXPERTS, INNER, WIDTH), (EXPERTS, WIDTH, INNER)
        f = dict(X=x.astype("<f4"), R=rng.normal(0, 0.05, (EXPERTS, WIDTH)).astype("<f4"))
        for name, s in zip("GUD", size):
            w = rng.normal(0, 0.05, s).astype("<f4")
            if four_bit:
                codes, scale, scale2 = zip(*[fp4.pack(m) for m in w])
                f.update({"W" + name: np.concatenate(codes), "S" + name: np.concatenate(scale), "G" + name: np.array(scale2, "<f4")})
            else:
                f["W" + name] = w.reshape(-1, s[-1])
        return f
    return feed


def expert_answer(four_bit):
    def answer(f, cores):
        x, y = f["X"].astype("f8"), np.zeros((WORDS, WIDTH))
        score = x @ f["R"].T.astype("f8")
        block = lambda name, e: f[name].reshape(EXPERTS, -1, f[name].shape[1])[e]
        for word in range(WORDS):                                # one word at a time, unlike the kernel
            best = np.argsort(-score[word])[:CHOSEN]
            for share, e in zip(softmax(score[word][best]), best):
                if four_bit:
                    g, u, d = [fp4.unpack(block("W" + n, e), block("S" + n, e), f["G" + n][e]).astype("f8") for n in "GUD"]
                else:
                    g, u, d = [block("W" + n, e).astype("f8") for n in "GUD"]
                y[word] += share * (d @ (silu(g @ x[word]) * (u @ x[word])))
        return dict(Y=y.astype("<f4"))
    return answer


def late(name, *args):
    """Import the kernels only when something is compiled: running and checking need no compiler."""
    def build(cores):
        import kernels
        make = getattr(kernels, name)
        return (make(*args) if args else make)(cores)
    return build


def gate_answer(f, cores):
    x = f["X"].astype("f8")
    return dict(Y=((silu(x @ opened(f, "G").T) * (x @ opened(f, "U").T)) @ opened(f, "D").T).astype("<f4"))


CODES = {f"W{n}": "fp4x2" for n in ("", *"GUD")} | {f"S{n}": "fp8" for n in ("", *"GUD")}
FIXED = tuple(f"{a}{b}" for a in "WSG" for b in ("", *"GUD")) + ("R",)

CASES = {
    "echo": messages("echo", "core 0 to core 1 and back", (2,), echoed),
    "pairs": messages("pairs", "cores swap vectors in pairs", (2, 4), lambda x: x[np.arange(len(x)) ^ 1]),
    "ring_pass": messages("ring_pass", "one vector goes around all cores", (2, 4), lambda x: np.repeat(x[:1], len(x), 0)),
    "ring_gather": messages("ring_gather", "every core collects one slice from each core", (2, 4), gathered),
    "ring_sum": messages("ring_sum", "sum over cores, slices go around the ring", (2, 4), everyone),
    "exchange": messages("exchange", "sum over cores, partners swap whole vectors", (2, 4), everyone),
    "halving": messages("halving", "sum over cores, partners swap halves, then quarters", (2, 4), everyone),
    "branch": Case("add or subtract, decided by an input", (1,), branch_feed,
                   lambda f, c: dict(Y=f["X"] - f["D"] if f["flag"][0] else f["X"] + f["D"]), late("branch"), fixed=("D",), sets=4),
    "branch_skip": Case(f"{STEPS} matrix products or nothing, decided by an input", (1,), skip_feed,
                        lambda f, c: dict(Y=np.roll(f["X"], STEPS * f["flag"][0], 1)), late("branch_skip", STEPS), fixed=("W",), sets=4),
    "loop": Case("count up as many times as an input says", (1,), loop_feed,
                 lambda f, c: dict(Y=f["X"] + np.float32(f["count"][0])), late("loop"), sets=4),
    "wait": Case(f"core 1 waits for core 0, which does {STEPS} matrix products first or none", (2,), wait_feed, wait_answer,
                 late("wait", STEPS, ROWS), fixed=("W",), sets=4),
    "fp4_matmul": Case("[64,1024] x [1024,2048], four-bit weights", (1, 2, 4), matmul_feed,
                       lambda f, c: dict(Y=(f["X"].astype("f8") @ opened(f, "").T).astype("<f4")), late("fp4_matmul", 2048), 0.9999, CODES, FIXED),
    "fp4_gate": Case("SwiGLU 1024 -> 3072 -> 1024, four-bit weights", (1, 2, 4), gate_feed, gate_answer, late("fp4_gate", 64), 0.999, CODES, FIXED),
    "experts": Case(f"{WORDS} words pick {CHOSEN} of {EXPERTS} experts, BF16 weights", (1, 2, 4), expert_feed(False), expert_answer(False),
                    late("experts", WORDS, WIDTH, EXPERTS, CHOSEN, False), 0.999, dict(WG="bf16", WU="bf16", WD="bf16"), FIXED),
    "experts_fp4": Case(f"{WORDS} words pick {CHOSEN} of {EXPERTS} experts, four-bit weights", (1, 2, 4), expert_feed(True), expert_answer(True),
                        late("experts", WORDS, WIDTH, EXPERTS, CHOSEN, True), 0.999, CODES, FIXED),
}
