"""Automatic same-table activation fusion for packed-argument .omk graphs.

Pure Python 3.10+ standard library. Groups independent activation ops
(exp2, log2, silu, sigmoid) that share a lookup table by scheduling their
producers consecutively and emitting one wider table lookup with zero-cost
views, cutting redundant 1,712-byte table loads without changing outputs or
on-chip tensor footprint.
"""
import re
from .element import OPS

ACT_OPS = ("exp2", "log2", "silu", "sigmoid")
MAX_NAMES = 48
MAX_ACT_WIDTH = 4096


def _parse_defs(defs):
    params = {}
    for decl in defs:
        key, sep, val = decl.partition("=")
        if not (sep and key.isidentifier() and key not in params and re.fullmatch(r"[1-9][0-9]{0,4}", val)):
            return None
        params[key] = int(val)
    return params


def _parse_source(source, params):
    inputs = []
    stmts = []
    ret = None
    sizes = {}
    dtypes = {}
    for raw in source.splitlines():
        tokens = raw.partition("#")[0].split()
        if not tokens:
            continue
        op, *args = tokens
        if op == "input":
            if stmts or ret is not None or len(args) != 3:
                return None
            name, dtype, num = args
            if num.startswith("$"):
                if num[1:] not in params:
                    return None
                n = params[num[1:]]
            elif re.fullmatch(r"[1-9][0-9]{0,4}", num):
                n = int(num)
            else:
                return None
            inputs.append((name, dtype, args[2], raw.partition("#")[0].strip()))
            sizes[name] = n
            dtypes[name] = dtype
        elif op == "return":
            if ret is not None or not args:
                return None
            ret = args
        elif op == "view":
            if ret is not None or len(args) < 4:
                return None
            dest, offset, length, *srcs = args
            if not re.fullmatch(r"[1-9][0-9]{0,4}", length) or srcs[0] not in dtypes:
                return None
            stmts.append({"op": "view", "dest": dest, "uses": list(srcs), "args": args, "line": " ".join(tokens)})
            sizes[dest] = int(length)
            dtypes[dest] = dtypes[srcs[0]]
        elif op == "repeat":
            if ret is not None or len(args) < 5:
                return None
            _, _, dest, *srcs = args
            if srcs[0] not in sizes:
                return None
            stmts.append({"op": "repeat", "dest": dest, "uses": list(srcs), "args": args, "line": " ".join(tokens)})
            sizes[dest] = sizes[srcs[0]]
            dtypes[dest] = "f32"
        else:
            if ret is not None or len(args) < 2 or any(v not in sizes for v in args[1:]):
                return None
            dest, srcs = args[0], args[1:]
            n = sizes[srcs[0]]
            if op in ("fp4.bf16", "g128.bf16", "fp4.f32", "g128.f32"):
                out_n, out_t = 128, op.split(".")[-1]
            elif op.endswith((".bf16", ".f32")):
                out_n, out_t = n, op.split(".")[-1]
            elif op in ("rowmul", "rowsum"):
                out_n, out_t = (64 if op == "rowmul" else 8), "f32"
            elif op == "scale":
                out_n, out_t = n, "f32"
            elif op in OPS:
                out_n = 8 if op in ("sum", "squares") else n
                out_t = "f32"
            elif op in ACT_OPS:
                out_n, out_t = n, "f32"
            elif op == "project":
                out_n, out_t = 128, "f32"
            else:
                return None
            stmts.append({"op": op, "dest": dest, "uses": list(srcs), "args": args, "line": " ".join(tokens)})
            sizes[dest] = out_n
            dtypes[dest] = out_t
    if not inputs or not stmts or not ret:
        return None
    return inputs, stmts, ret, sizes, dtypes


def _fresh(prefix, existing):
    k = 0
    while f"{prefix}{k}" in existing:
        k += 1
    name = f"{prefix}{k}"
    existing.add(name)
    return name


def _topo_with_clusters(stmts, clusters):
    """Topologically schedule stmts keeping each cluster contiguous and ordered."""
    n = len(stmts)
    def_idx = {s["dest"]: i for i, s in enumerate(stmts)}
    node_to_cid = {}
    cid_members = {}
    next_cid = 0
    for grp in clusters:
        cid = next_cid
        next_cid += 1
        cid_members[cid] = list(grp)
        for idx in grp:
            if idx in node_to_cid:
                return None
            node_to_cid[idx] = cid
    for i in range(n):
        if i not in node_to_cid:
            cid = next_cid
            next_cid += 1
            node_to_cid[i] = cid
            cid_members[cid] = [i]

    edges = {c: set() for c in cid_members}
    indeg = {c: 0 for c in cid_members}
    for i, s in enumerate(stmts):
        ci = node_to_cid[i]
        for u in s["uses"]:
            if u not in def_idx:
                continue
            j = def_idx[u]
            cj = node_to_cid[j]
            if ci == cj:
                mem = cid_members[ci]
                if mem.index(j) > mem.index(i):
                    return None
            elif ci not in edges[cj]:
                edges[cj].add(ci)
                indeg[ci] += 1

    order_key = {c: min(m) for c, m in cid_members.items()}
    ready = sorted((c for c, d in indeg.items() if d == 0), key=lambda c: order_key[c])
    out = []
    while ready:
        c = ready.pop(0)
        out.extend(cid_members[c])
        for nxt in edges[c]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda x: order_key[x])
    if len(out) != n:
        return None
    return out


def _fuse_once(inputs, stmts, ret, sizes, dtypes):
    input_names = [row[0] for row in inputs]
    existing = set(input_names) | {s["dest"] for s in stmts}
    if len(existing) + 2 > MAX_NAMES:
        return None

    def_idx = {s["dest"]: i for i, s in enumerate(stmts)}

    # Lock contiguous producer groups required by existing multi-source views.
    base_clusters = []
    view_locked = set()
    for s in stmts:
        if s["op"] == "view":
            srcs = s["uses"]
            if len(srcs) > 1:
                view_locked.update(srcs)
                prod_idxs = [def_idx[v] for v in srcs if v in def_idx]
                if len(prod_idxs) == len(srcs):
                    base_clusters.append(prod_idxs)
                elif prod_idxs:
                    return None

    # Group fusable activation ops by (op, table).
    groups = {}
    for i, s in enumerate(stmts):
        if s["op"] not in ACT_OPS:
            continue
        dest, src, tbl = s["args"]
        if dest in view_locked or src in view_locked:
            continue
        if dtypes.get(src) != "f32" or dtypes.get(tbl) != "u8":
            continue
        if src not in def_idx or stmts[def_idx[src]]["op"] == "view":
            continue
        groups.setdefault((s["op"], tbl), []).append(i)

    for (op, tbl), act_idxs in groups.items():
        if len(act_idxs) < 2:
            continue
        chosen = []
        seen_src = set()
        total_w = 0
        for ai in act_idxs:
            src = stmts[ai]["args"][1]
            if src in seen_src:
                continue
            w = sizes[src]
            if total_w + w > MAX_ACT_WIDTH:
                continue
            seen_src.add(src)
            chosen.append(ai)
            total_w += w
        if len(chosen) < 2:
            continue

        prod_idxs = [def_idx[stmts[ai]["args"][1]] for ai in chosen]
        trial_clusters = base_clusters + [prod_idxs]
        sched = _topo_with_clusters(stmts, trial_clusters)
        if sched is None:
            continue

        ft_in = _fresh("ft_in_", existing)
        ft_out = _fresh("ft_out_", existing)
        chosen_set = set(chosen)
        src_names = [stmts[ai]["args"][1] for ai in chosen]

        fused_block = [
            {"op": "view", "dest": ft_in, "uses": list(src_names),
             "args": [ft_in, "0", str(total_w), *src_names],
             "line": f"view {ft_in} 0 {total_w} " + " ".join(src_names)},
            {"op": op, "dest": ft_out, "uses": [ft_in, tbl],
             "args": [ft_out, ft_in, tbl],
             "line": f"{op} {ft_out} {ft_in} {tbl}"},
        ]
        off = 0
        for ai in chosen:
            dest, src, _ = stmts[ai]["args"]
            w = sizes[src]
            fused_block.append({
                "op": "view", "dest": dest, "uses": [ft_out],
                "args": [dest, str(off), str(w), ft_out],
                "line": f"view {dest} {off} {w} {ft_out}",
            })
            off += w

        last_prod = prod_idxs[-1]
        new_stmts = []
        for idx in sched:
            if idx in chosen_set:
                continue
            new_stmts.append(stmts[idx])
            if idx == last_prod:
                new_stmts.extend(fused_block)

        sizes[ft_in] = total_w
        dtypes[ft_in] = "f32"
        sizes[ft_out] = total_w
        dtypes[ft_out] = "f32"
        return inputs, new_stmts, ret, sizes, dtypes
    return None


def fuse_tables(source, defs=()):
    """Return source with independent same-table activations fused, or unchanged if none apply."""
    params = _parse_defs(defs)
    if params is None:
        return source
    parsed = _parse_source(source, params)
    if parsed is None:
        return source
    inputs, stmts, ret, sizes, dtypes = parsed
    changed = False
    while True:
        step = _fuse_once(inputs, stmts, ret, sizes, dtypes)
        if step is None:
            break
        inputs, stmts, ret, sizes, dtypes = step
        changed = True
    if not changed:
        return source
    lines = [row[3] for row in inputs] + [s["line"] for s in stmts] + ["return " + " ".join(ret)]
    return "\n".join(lines) + "\n"
