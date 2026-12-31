"""Stage 3: Hardware-loop (BRANCH_Z + STM) multi-input zero-copy double-buffered FP4 projections.

A single ~16 KB .axmodel graph sweeps ANY number of 512-row tiles (T = 1..300) using a hardware
BRANCH_Z loop on both lanes, patching SDMA W/R/Y offsets in local OCM via STM before each launch,
with 2-slot SDMA/CONV double buffering across passes and constant ~98 KB OCM footprint.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import struct
import numpy as np
import onnx
from flatbuffers.table import Table
from tools.lowbit import ports as lowbit_ports, sizes as lowbit_sizes
from tools.projection import local, words, config, block_unit, assemble
from tools.mixed import patch
from tools.rows import transfer
from tools.idma import attach, load as idma_load
from tools.graphc import emit
from tools.element import fp
from tools.linesim import decode, fetch, check
from tools.rowsim import port as decode_sdma_port
from .link_rows import multi_container
from .device_sim import Memory, matrix_job, compute_jobs

SLOTS = (0x70000, 0x7A000)
X_BASE = 0x88000
RES_IN = 0xB8000
RES_OUT = 0xB9000
SCRATCH = 0xC0000
RESULT = 0xC1000
UNIT_W = 37376
TILE_OUT = 512  # 128 FP32 outputs per core per tile
_LANE1_CNT_REG = 20  # Must stay disjoint from Lane 0 GPRs (12, 13, 14, 15, 18)


def _compile_core(passes: int, tiles: int, replica: int, residual: bool):
    if not (2 <= passes <= 24) or not (1 <= tiles <= 300) or not (0 <= replica < 4):
        raise ValueError("loop projection bounds")
    x_bytes = 1024 * passes
    w_core_bytes = tiles * passes * UNIT_W
    y_core_bytes = tiles * TILE_OUT
    r_core_bytes = y_core_bytes if residual else 0
    traffic = x_bytes + w_core_bytes + y_core_bytes + r_core_bytes

    x_ptr, w_ptr = 0, 2
    r_ptr = 4 if residual else None
    y_ptr = 6 if residual else 4

    # Lay out reusable SDMA descriptors in io local bank starting at 0x800.
    io_data = bytearray()

    def add_sdma(sdma_ports: dict[int, tuple[int, ...]]):
        addrs = {}
        cmds = ["WAIT_AUTH units=256", config(0, 0, 9)]
        for p, stream in sorted(sdma_ports.items()):
            raw = struct.pack(f"<{len(stream)}Q", *stream)
            addr = 0x800 + len(io_data)
            addrs[p] = addr
            io_data.extend(raw)
            cmds.extend(block_unit(9, p, addr, len(stream)))
        cmds.append("WAIT disable=2")
        return cmds, addrs

    x_cmds, _ = add_sdma(transfer(True, 0, X_BASE, x_bytes, ptr=x_ptr))
    w_cmds = []
    w_off_words = []
    for s in range(2):
        cmds, addrs = add_sdma(transfer(True, 0, SLOTS[s], UNIT_W, ptr=w_ptr))
        # Port 0 word 3 is config(5, offset); value sits in high 32-bit word at +28 B.
        w_cmds.append(cmds)
        w_off_words.append((addrs[0] + 28) // 4)

    r_cmds, r_off_word = None, None
    if residual:
        r_cmds, r_addrs = add_sdma(transfer(True, 0, RES_IN, TILE_OUT, ptr=r_ptr))
        r_off_word = (r_addrs[0] + 28) // 4

    y_src = RES_OUT if residual else RESULT
    y_cmds, y_addrs = add_sdma(transfer(False, 0, y_src, TILE_OUT, ptr=y_ptr))
    # Port 3 word 3 is config(5, offset); value sits in high 32-bit word at +28 B.
    y_off_word = (y_addrs[3] + 28) // 4

    # Build lane 0 (IO) hardware loop using disjoint per-core dispatcher GPRs:
    #   Lane 0: r12 = 0 (STM/JUMP base), r13 = tiles, r14 = W offset, r15 = Y offset, r18 = R offset
    #   Lane 1: r19 = 0 (JUMP base),     r20 = tiles (separate from r13 because both lanes share per-core GPRs!)
    w_start = replica * w_core_bytes
    y_start = replica * y_core_bytes
    io_seq = [
        config(3, traffic),
        *x_cmds,
        "ADD target=12 immediate=0",
        f"ADD target=13 immediate={tiles}",
        f"ADD target=14 immediate={w_start}",
        f"ADD target=15 immediate={y_start}",
    ]
    if residual:
        io_seq.append(f"ADD target=18 immediate={y_start}")
    io_seq.append("BARRIER")
    io_seq.append("loop: BRANCH_Z reg=13 offset=@done")
    # Prologue weight load for pass 0 into slot 0
    io_seq.extend([
        f"STM base=12 reg=14 offset_words={w_off_words[0]}",
        *w_cmds[0],
        f"ADD mode=1 target=14 immediate={UNIT_W}",
        "BARRIER",
    ])
    # Overlap W[p+1] load with compute pass p
    for p in range(passes - 1):
        ns = (p + 1) & 1
        io_seq.extend([
            f"STM base=12 reg=14 offset_words={w_off_words[ns]}",
            *w_cmds[ns],
            f"ADD mode=1 target=14 immediate={UNIT_W}",
            "BARRIER",
        ])
    # Final pass overlap (residual load if residual, else wait for final CONV)
    if residual:
        io_seq.extend([
            f"STM base=12 reg=18 offset_words={r_off_word}",
            *r_cmds,
            f"ADD mode=1 target=18 immediate={TILE_OUT}",
            "BARRIER",
            "BARRIER",  # wait for FP32 residual ADD
        ])
    else:
        io_seq.append("BARRIER")
    # Store 512 B tile result to Y
    io_seq.extend([
        f"STM base=12 reg=15 offset_words={y_off_word}",
        *y_cmds,
        f"ADD mode=1 target=15 immediate={TILE_OUT}",
        "BARRIER",
        "ADD mode=1 target=13 immediate=4294967295",
        "JUMP reg=12 offset=@loop",
        "done: BARRIER",
        "INTERRUPT",
        "EXIT",
    ])

    # Build lane 1 (Compute) hardware loop using disjoint GPRs r19 (base 0) and r20 (tile counter):
    n_bytes, w_bytes, _, _ = lowbit_sizes("fp4", 512)
    comp_jobs = [
        (None, ["ADD target=19 immediate=0", f"ADD target={_LANE1_CNT_REG} immediate={tiles}", "BARRIER"]),
        (None, [f"loop: BRANCH_Z reg={_LANE1_CNT_REG} offset=@done", "BARRIER"]),
    ]
    for p in range(passes):
        a = X_BASE + p * n_bytes
        b = SLOTS[p & 1]
        c = b + w_bytes
        final = p == passes - 1
        steps = lowbit_ports("fp4", 512, None, (a, b, c, RESULT if final else SCRATCH), False)
        if final:
            steps[1] = words(local(SCRATCH, 4096))
            steps[3] = words([config(22, 127)]) + tuple(patch(steps[3], {18: 1 << 23, 3: 7}))
        else:
            steps[3] = patch(steps[3], {18: (1 << 28) | ((1 << 22) if p == 0 else 0), 23: 127})
            steps[4] = patch(words(local(SCRATCH, 4096)), {13: 11 if p else 0})
        comp_jobs.extend([(1, steps), (None, ["BARRIER"])])
    if residual:
        unit, streams, _, _ = fp("add", TILE_OUT // 4)
        for p_idx, addr in zip((0, 2), (RESULT, RES_IN)):
            streams[p_idx] = words(local(addr, TILE_OUT))
        streams[4] = words(local(RES_OUT, TILE_OUT))
        comp_jobs.extend([(unit, streams), (None, ["BARRIER"])])
    comp_jobs.append((None, [
        "BARRIER",  # wait for Y store
        f"ADD mode=1 target={_LANE1_CNT_REG} immediate=4294967295",
        "JUMP reg=19 offset=@loop",
        "done: BARRIER",
        "EXIT",
    ]))

    image = bytearray()
    lane0 = attach(image, 0x800, io_data) + assemble("\n".join(io_seq))
    lane1 = emit(comp_jobs, 0xBC00, image, reuse=True)
    image.extend(bytes(-len(image) % 32))
    return [lane0, lane1], struct.unpack(f"<{len(image)//8}Q", image)


def build(passes: int, tiles: int, residual: bool = False) -> bytes:
    """Build a 4-core hardware-loop multi-input zero-copy double-buffered FP4 projection .axmodel."""
    programs, data = [], []
    for i in range(4):
        lanes, section = _compile_core(passes, tiles, i, residual)
        programs.append(lanes)
        data.append(section)
    inputs = [("X", [1, passes * 256]), ("W", [1, passes * tiles * 4 * UNIT_W // 4])]
    if residual:
        inputs.append(("R", [1, 512 * tiles]))
    return multi_container(programs, inputs, [1, 512 * tiles], per_core=data)


def simulate_loop(blob: bytes, tensors: dict[str, bytes]) -> bytes:
    """Dual-lane cycle-phased simulator executing ADD/STM/BRANCH_Z/JUMP/BARRIER/SDMA/CONV/ADD_FP32."""
    model = onnx.load_model_from_string(blob)
    g = model.graph
    d = g.initializer[0].raw_data

    def field(t, i):
        o = t.Offset(4 + 2 * i)
        check(o, "missing field")
        return o

    def child(t, i):
        return Table(d, t.Indirect(t.Pos + field(t, i)))

    def vec(t, i, n):
        o = field(t, i)
        check(t.VectorLen(o) == n, "vector count")
        return [Table(d, t.Indirect(t.Vector(o) + j * 4)) for j in range(n)]

    def word(t, i):
        return struct.unpack_from("<I", d, t.Pos + field(t, i))[0]

    root = Table(d, struct.unpack_from("<I", d)[0])
    count = root.VectorLen(field(root, 7))
    in_names = [v.name for v in g.input]
    in_sizes = {v.name: v.type.tensor_type.shape.dim[1].dim_value * 4 for v in g.input}
    out_size = g.output[0].type.tensor_type.shape.dim[1].dim_value * 4
    check(set(tensors) == set(in_sizes), "tensor keys")
    for k, sz in in_sizes.items():
        check(len(tensors[k]) == sz, f"input {k} size")

    expected_ptrs = []
    for n in in_names:
        expected_ptrs.extend([n.encode(), (n + "_offset").encode()])
    expected_ptrs.extend([b"Y", b"Y_offset"])

    out_buf = bytearray(out_size)
    written_mask = bytearray(out_size // 32)

    for core_idx in range(count):
        core = vec(root, 7, count)[core_idx]
        ptrs = vec(core, 2, len(expected_ptrs) + (1 if count > 1 else 0))
        ptr_map = {}
        for j, label in enumerate(expected_ptrs):
            check(ptrs[j].String(ptrs[j].Pos + field(ptrs[j], 0)) == label and word(ptrs[j], 1) == j, "ptrs")
            if not label.endswith(b"_offset"):
                ptr_map[2 * j] = label.decode()
        code = child(core, 0)
        o = field(code, 1)
        pos = code.Vector(o)
        size = code.VectorLen(o) * 8
        end = word(vec(code, 0, 2)[0], 2)
        section = d[pos : pos + end]
        lanes = []
        for j, entry in enumerate(vec(code, 0, 2)):
            n, base = word(entry, 1), word(entry, 2)
            lanes.append(struct.unpack_from(f"<{n//8}Q", d, pos + base))
            end += n
        check(end == size, "trailing")

        code_mem = {}
        body0 = idma_load(lanes[0], section, 0, code_mem)
        body1 = idma_load(lanes[1], section, 1, code_mem)
        data_mem = Memory()
        produced = set()

        # Execute both lanes in lockstep between BARRIERs with a SINGLE SHARED per-core GPR file
        # Model shared cross-lane GPRs and reject cross-lane GPR write collisions.
        shared_regs = {}
        lane_written = [set(), set()]
        pcs = [0, 0]
        bodies = [body0, body1]
        done = [False, False]

        def step_until_barrier(lane_idx: int):
            body = bodies[lane_idx]
            r = shared_regs
            pc = pcs[lane_idx]
            actions = []
            q_regs = {}
            queues = {}
            cur_unit = None
            steps_guard = 0
            while True:
                steps_guard += 1
                check(steps_guard < 500000 and 0 <= pc < len(body), "loop bound")
                op, f = decode(body[pc])
                nxt = pc + 1
                if op == "BARRIER":
                    pcs[lane_idx] = nxt
                    return actions, "BARRIER"
                elif op == "EXIT":
                    pcs[lane_idx] = nxt
                    done[lane_idx] = True
                    return actions, "EXIT"
                elif op == "INTERRUPT":
                    pass
                elif op == "ADD":
                    mode, tgt = f["mode"], f["target"]
                    check(tgt not in lane_written[1 - lane_idx], f"cross-lane GPR write collision on r{tgt}")
                    lane_written[lane_idx].add(tgt)
                    val = f["immediate"]
                    if mode == 1:
                        val = (r[tgt] + val) & 0xFFFFFFFF
                    elif mode == 2:
                        val = (r[f["source"]] + val) & 0xFFFFFFFF
                    r[tgt] = val & 0xFFFFFFFF
                elif op == "STM":
                    base = r[f["base"]] + 4 * f["offset_words"]
                    check(base % 4 == 0 and 0x800 <= base < 0x10000, "STM bounds")
                    for k in range(1 + f["count_minus_one"]):
                        code_mem[base + 4 * k] = r[f["reg"] + k] & 0xFFFFFFFF
                elif op == "BRANCH_Z":
                    if r[f["reg"]] == 0:
                        nxt = pc + f["offset"]
                elif op == "JUMP":
                    check(r[f["reg"]] == 0 and not f["mode"], "JUMP")
                    nxt = pc + f["offset"] if f["forward"] else pc - f["offset"]
                elif op == "WAIT_AUTH":
                    cur_unit = f["units"].bit_length()
                    q_regs = {}
                elif op == "LDI":
                    if f["eu"] == 0:
                        pass  # traffic config
                    else:
                        addr, val = f["address"], f["value"]
                        q_regs[addr] = val
                        if addr == 82:
                            p_id = val.bit_length() - 1
                            a = 64 + 3 * p_id
                            st = q_regs[a] * 32
                            sz = (q_regs[a + 1] + 1) * 32
                            if cur_unit == 9:
                                queues[p_id] = decode_sdma_port(code_mem, p_id, st, sz, 0x800, ptr_map=ptr_map)
                            else:
                                # Decode compute job using live code_mem
                                from .device_sim import events
                                halves = fetch(code_mem, st, sz // 4)
                                queues[p_id] = events([lo | (hi << 32) for lo, hi in zip(halves[::2], halves[1::2])])
                elif op == "WAIT":
                    check(f["disable"] == 2 and queues, "WAIT")
                    actions.append((cur_unit, queues))
                    queues = {}
                else:
                    raise ValueError(f"unsupported op {op}")
                pc = nxt

        from .element_sim import execute as elem_exec

        while not (done[0] and done[1]):
            a0, s0 = step_until_barrier(0)
            a1, s1 = step_until_barrier(1)
            check(s0 == s1, f"barrier mismatch {s0} vs {s1}")
            # Execute compute (a1) first using already-loaded slots, then IO (a0) writing disjoint slots/Y.
            # Verify strict disjointness of OCM addresses touched in the same phase!
            comp_touched = set()
            for unit, job in a1:
                if unit == 1:
                    comp_touched.add((job[2][0][4], job[2][0][4] + UNIT_W))
                    if job[3][0][4] & ~0x1FFFF == 0x1D200000 and job[3][2][18] == 0x10400000:
                        desc, = job[4]
                        key = (desc[4], desc[2] + 1)
                        if key in produced:
                            for pos_b in range(desc[4], desc[4] + desc[2] + 1, 32):
                                data_mem.blocks.pop(pos_b, None)
                        produced.add(key)
                    # Also clear RESULT/RES_OUT if overwritten by a new tile
                    desc_out, = job[4]
                    if desc_out[4] == RESULT:
                        for pos_b in range(RESULT, RESULT + desc_out[2] + 1, 32):
                            data_mem.blocks.pop(pos_b, None)
                    matrix_job(job, data_mem)
                else:
                    desc_out, = job[4]
                    for pos_b in range(desc_out[4], desc_out[4] + desc_out[2] + 1, 32):
                        data_mem.blocks.pop(pos_b, None)
                    elem_exec(unit, job, data_mem)
            for unit, job in a0:
                check(unit == 9, "IO unit")
                if 0 in job:  # read from DDR -> OCM
                    src, copy, dst = job[0], job[2], job[3]
                    tname, off, n = src[3], src[5], src[2] + 1
                    daddr = dst[5]
                    for cs, ce in comp_touched:
                        check(daddr + n <= cs or daddr >= ce, f"OCM race {hex(daddr)} vs {hex(cs)}")
                    for pos_b in range(daddr, daddr + n, 32):
                        data_mem.blocks.pop(pos_b, None)
                    data_mem.put(daddr, tensors[tname][off : off + n])
                else:  # store from OCM -> DDR (Y)
                    dst = job[3]
                    check(dst[3] == dst[4] == "Y", "store Y")
                    off, n = dst[5], dst[2] + 1
                    payload = data_mem.read({0: 1, **job[1]})
                    check(len(payload) == n, "store len")
                    out_buf[off : off + n] = payload
                    for b_idx in range(off // 32, (off + n) // 32):
                        check(written_mask[b_idx] == 0, "duplicate Y write")
                        written_mask[b_idx] = 1
    check(all(written_mask), "incomplete Y output")
    return bytes(out_buf)


def check_shapes(out: Path | None = None, include_lm_head: bool = False, verify_lm_head: bool = False):
    from .shared_x import build as build_flat
    from .device_sim import plan, evaluate
    from .check_double_buf import sample_input
    from .check_multi_input import split_inputs

    # 1. Exact bit-for-bit match vs flat single-input graphs on tiles <= 8
    for idx, (passes, tiles, res) in enumerate(((5, 1, False), (5, 2, False), (5, 8, False), (8, 5, True), (19, 2, True))):
        flat_img = build_flat(passes, tiles, res, double_buf=False)
        loop_img = build(passes, tiles, res)
        raw = sample_input(passes, tiles, res, 310000 + idx)
        tensors = split_inputs(raw, passes, tiles, res)
        y_flat = evaluate(plan(flat_img), raw)
        y_loop = simulate_loop(loop_img, tensors)
        if y_flat != y_loop:
            raise ValueError(f"mismatch vs flat on {(passes, tiles, res)}")
        print(f"MATCH flat {(passes, tiles, res)}: flat={len(flat_img)}B loop={len(loop_img)}B out={len(y_loop)}B 0_diff")
        if out is not None and (passes, tiles, res) in ((5, 8, False), (8, 5, True)):
            name = f"loop{passes*512}x{tiles}{'r' if res else ''}"
            sub = out / name
            sub.mkdir(parents=True)
            (sub / "flat.axmodel").write_bytes(flat_img)
            (sub / "loop.axmodel").write_bytes(loop_img)
            for k, v in tensors.items():
                (sub / f"{k}.bin").write_bytes(v)
            (sub / "want_Y.bin").write_bytes(y_loop)

    # 2. Full-matrix single-graph shapes beyond the old tiles<=8 cap (QKV 12, Down 5r, Gate+Up 38)!
    for idx, (label, passes, tiles, res) in enumerate((
        ("qkv_6144x2560", 5, 12, False),
        ("down_2560x9728r", 19, 5, True),
        ("gateup_19456x2560", 5, 38, False),
    )):
        loop_img = build(passes, tiles, res)
        raw = sample_input(passes, tiles, res, 320000 + idx)
        tensors = split_inputs(raw, passes, tiles, res)
        y_loop = simulate_loop(loop_img, tensors)
        # Verify EVERY tile across all 4 cores against single-tile flat evaluation (0 diff!)
        flat1 = plan(build_flat(passes, 1, res, double_buf=False))
        for t_check in range(tiles):
            x_part = tensors["X"]
            w_slice = bytearray()
            r_slice = bytearray()
            for c in range(4):
                c_base = (c * tiles + t_check) * passes * UNIT_W
                w_slice.extend(tensors["W"][c_base : c_base + passes * UNIT_W])
                if res:
                    r_base = (c * tiles + t_check) * TILE_OUT
                    r_slice.extend(tensors["R"][r_base : r_base + TILE_OUT])
            y_ref = evaluate(flat1, x_part + bytes(w_slice) + bytes(r_slice))
            for c in range(4):
                got = y_loop[(c * tiles + t_check) * TILE_OUT : (c * tiles + t_check + 1) * TILE_OUT]
                want = y_ref[c * TILE_OUT : (c + 1) * TILE_OUT]
                if got != want:
                    raise ValueError(f"full-matrix tile {t_check} core {c} mismatch on {label}")
        print(f"FULL-MATRIX {label} (T={tiles}, all {tiles} tiles verified): blob={len(loop_img)}B W={len(tensors['W'])/1e6:.2f}MB out={len(y_loop)}B 0_diff!")
        if out is not None:
            sub = out / label
            sub.mkdir(parents=True)
            (sub / "loop.axmodel").write_bytes(loop_img)
            for k, v in tensors.items():
                (sub / f"{k}.bin").write_bytes(v)
            (sub / "want_Y.bin").write_bytes(y_loop)

    # 3. Full 152,064-row lm_head (T=297, 1 call instead of 38; build-only unless --verify-lm-head / --include-lm-head)
    lm_img = build(5, 297, False)
    if verify_lm_head or include_lm_head:
        raw = sample_input(5, 297, False, 330000)
        tensors = split_inputs(raw, 5, 297, False)
        y_lm = simulate_loop(lm_img, tensors)
        flat1 = plan(build_flat(5, 1, False, double_buf=False))
        for t_check in (0, 148, 296):
            w_slice = bytearray()
            for c in range(4):
                c_base = (c * 297 + t_check) * 5 * UNIT_W
                w_slice.extend(tensors["W"][c_base : c_base + 5 * UNIT_W])
            y_ref = evaluate(flat1, tensors["X"] + bytes(w_slice))
            for c in range(4):
                got = y_lm[(c * 297 + t_check) * TILE_OUT : (c * 297 + t_check + 1) * TILE_OUT]
                want = y_ref[c * TILE_OUT : (c + 1) * TILE_OUT]
                if got != want:
                    raise ValueError(f"lm_head tile {t_check} core {c} mismatch")
        print(f"LM_HEAD 152064x2560 (T=297, simulated + tiles 0/148/296 verified): blob={len(lm_img)}B W={len(tensors['W'])/1e6:.2f}MB out={len(y_lm)}B 0_diff!")
        if out is not None and include_lm_head:
            sub = out / "lm_head_152064x2560"
            sub.mkdir(parents=True)
            (sub / "loop.axmodel").write_bytes(lm_img)
            for k, v in tensors.items():
                (sub / f"{k}.bin").write_bytes(v)
            (sub / "want_Y.bin").write_bytes(y_lm)
    else:
        print(f"LM_HEAD 152064x2560 (T=297, build-only; pass --verify-lm-head or --include-lm-head to simulate/export): blob={len(lm_img)}B")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Export synthetic hardware-loop cases for board verification")
    p.add_argument("--include-lm-head", action="store_true", help="Also simulate and export 222MB lm_head_152064x2560 case under --out")
    p.add_argument("--verify-lm-head", action="store_true", help="Simulate lm_head_152064x2560 (T=297) in self-sim")
    args = p.parse_args()
    check_shapes(args.out, include_lm_head=args.include_lm_head, verify_lm_head=args.verify_lm_head)
