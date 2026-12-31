"""Who sends what to whom, round by round.

A plan is a list of rounds. A round is a list of messages (source, target, start, stop, how):
the source core sends elements start..stop of its vector, the target core adds them to its own
vector (how = "add") or writes them over it (how = "copy"). All messages of one round leave
before any of them is applied.

The same plan is played here in plain Python and recorded as an NPU kernel in kernels.py.
"""


def cut(length, parts):
    """Split 0..length into equal pieces, longer pieces first."""
    edges = [0]
    for i in range(parts):
        edges.append(edges[-1] + length // parts + (i < length % parts))
    return list(zip(edges, edges[1:]))


def power_of_two(cores):
    if cores < 1 or cores & (cores - 1):
        raise ValueError(f"this plan needs 1, 2, 4, 8 ... cores, not {cores}")


def exchange(cores, length):
    """Sum over all cores. Partners swap whole vectors, at distance 1, 2, 4 ..."""
    power_of_two(cores)
    rounds, step = [], 1
    while step < cores:
        rounds.append([(c, c ^ step, 0, length, "add") for c in range(cores)])
        step *= 2
    return rounds


def halving(cores, length):
    """Sum over all cores. Partners swap half, then a quarter ... and the way back copies."""
    power_of_two(cores)
    rounds, back = [], []
    mine = [(0, length)] * cores
    step = cores // 2
    while step:
        half = [cut(b - a, 2) for a, b in mine]
        keep, send = [], []
        for c in range(cores):
            low, high = [(mine[c][0] + a, mine[c][0] + b) for a, b in half[c]]
            upper = bool(c & step)
            keep.append(high if upper else low)
            send.append(low if upper else high)
        rounds.append([(c, c ^ step, *send[c], "add") for c in range(cores)])
        back.insert(0, [(c, c ^ step, *keep[c], "copy") for c in range(cores)])
        mine, step = keep, step // 2
    return rounds + back


def ring_sum(cores, length):
    """Sum over all cores. One slice per message, always to the next core."""
    part = cut(length, cores)
    add = [[(c, (c + 1) % cores, *part[(c - r) % cores], "add") for c in range(cores)] for r in range(cores - 1)]
    copy = [[(c, (c + 1) % cores, *part[(c + 1 - r) % cores], "copy") for c in range(cores)] for r in range(cores - 1)]
    return add + copy


def ring_gather(cores, length):
    """Core c starts with slice c only. After cores - 1 rounds every core has all slices."""
    part = cut(length, cores)
    return [[(c, (c + 1) % cores, *part[(c - r) % cores], "copy") for c in range(cores)] for r in range(cores - 1)]


def ring_pass(cores, length):
    """One message goes once around: core 0 to core 1 ... and back to core 0."""
    return [[(c, (c + 1) % cores, 0, length, "copy")] for c in range(cores)] if cores > 1 else []


def pairs(cores, length):
    """Cores 0 and 1, 2 and 3 ... swap whole vectors at the same time."""
    if cores % 2:
        raise ValueError("pairs needs an even number of cores")
    return [[(c, c ^ 1, 0, length, "copy") for c in range(cores)]]


def echo(cores, length):
    """Core 0 sends to core 1, core 1 sends it back."""
    if cores < 2:
        raise ValueError("echo needs two cores")
    return [[(0, 1, 0, length, "copy")], [(1, 0, 0, length, "copy")]]


PLANS = dict(exchange=exchange, halving=halving, ring_sum=ring_sum, ring_gather=ring_gather,
             ring_pass=ring_pass, pairs=pairs, echo=echo)


def play(plan, vectors):
    """Run a plan on one list per core. Returns the lists after the last round."""
    now = [list(v) for v in vectors]
    for messages in plan:
        mail = [(target, start, now[source][start:stop], how) for source, target, start, stop, how in messages]
        for target, start, values, how in mail:
            for i, value in enumerate(values, start):
                now[target][i] = now[target][i] + value if how == "add" else value
    return now


def cost(plan):
    """Rounds, and the elements the busiest core sends in each round, summed."""
    busiest = 0
    for messages in plan:
        sent = {}
        for source, _, start, stop, _ in messages:
            sent[source] = sent.get(source, 0) + stop - start
        busiest += max(sent.values(), default=0)
    return dict(rounds=len(plan), sent_by_busiest_core=busiest, sent_in_total=sum(m[3] - m[2] for r in plan for m in r))


if __name__ == "__main__":
    print(f"{'plan':<12}{'cores':>6}{'rounds':>8}{'busiest core sends':>20}{'all cores send':>16}   (4096 elements)")
    for name, make in PLANS.items():
        for cores in (2, 4, 8):
            c = cost(make(cores, 4096))
            print(f"{name:<12}{cores:>6}{c['rounds']:>8}{c['sent_by_busiest_core']:>20}{c['sent_in_total']:>16}")
