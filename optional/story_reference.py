"""Independent NumPy reference for stories260K nonlinear path with pluggable `project(x, w)`.

Extracts all weights directly from `decode8.onnx` (no external `.bin` required) and runs
layers 1..5 (RMSNorm, adjacent-pair RoPE, GQA attention, SiLU MLP, residuals, KV cache,
and greedy token selection) while delegating every linear projection to `project(x, w)`:
  - `x`: 1D float32 array of shape `(K,)`
  - `w`: 2D float32 array of shape `(N, K)`
  - returns: 1D float32 array of shape `(N,)`

Includes `project_fp32` (exact FP32 control) and `project_bf16` (RNE BF16 inputs and weights
with FP32 output) to measure 8-step token, logit, and KV deviations against `decode8` reference
tensors before swapping in self-compiled NPU device kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
except ImportError as exc:
    raise SystemExit("optional.story_reference requires numpy and onnx (see docs/onnx.md).") from exc

ProjectFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

TARGET_TOKENS = [403, 407, 261, 378, 432, 383, 286, 261]
NUM_LAYERS = 5
D_MODEL = 64
D_FF = 172
N_HEADS = 8
N_KV_HEADS = 4
HEAD_DIM = 8
VOCAB_SIZE = 512
KV_NAMES = [f"{kind}{i}" for i in range(NUM_LAYERS) for kind in ("key", "value")]


def round_bf16_to_fp32(arr: np.ndarray) -> np.ndarray:
    """Round float32 values to BF16 (round-to-nearest-even) and unpack back to float32."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
    return (bf16.astype("<u4") << np.uint32(16)).view("<f4")


def _validate_project_io(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xv = np.asarray(x, dtype="<f4")
    wv = np.asarray(w, dtype="<f4")
    if xv.ndim != 1:
        raise ValueError(f"project(x, w) expects 1D x of shape (K,), got {xv.shape}")
    if wv.ndim != 2 or wv.shape[1] != xv.shape[0]:
        raise ValueError(f"project(x, w) shape mismatch: x={xv.shape}, w={wv.shape}")
    return xv, wv


def project_fp32(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact FP32 matrix-vector callback: x (K,), w (N, K) -> y (N,) float32."""
    xv, wv = _validate_project_io(x, w)
    return (wv @ xv).astype("<f4", copy=False)


def project_bf16(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Simulated hardware BF16-in / FP32-out callback matching optional.project_test RNE rounding."""
    xv, wv = _validate_project_io(x, w)
    xb = round_bf16_to_fp32(xv)
    wb = round_bf16_to_fp32(wv)
    return (wb.astype(np.float64) @ xb.astype(np.float64)).astype("<f4")


def _resolve_onnx_path(path: Path) -> Path:
    if path.is_dir():
        cand = path / "decode8.onnx"
        if not cand.is_file():
            raise ValueError(f"decode8.onnx not found in directory: {path}")
        return cand
    if not path.is_file():
        raise ValueError(f"ONNX file not found: {path}")
    return path


def extract_model(path: Path) -> dict[str, Any]:
    """Extract all 5 transformer blocks, final RMSNorm, and tied embedding/lm_head from decode8.onnx."""
    onnx_path = _resolve_onnx_path(path)
    model = onnx.load(str(onnx_path))
    inits = {init.name: nh.to_array(init).astype("<f4", copy=False) for init in model.graph.initializer}

    # Walk graph nodes in execution order to collect RMSNorm scales and MatMul weights.
    rms_scales: list[np.ndarray] = []
    matmuls: list[np.ndarray] = []
    eps: float | None = None

    for node in model.graph.node:
        if node.op_type == "Add" and len(node.input) == 2 and node.input[1] in inits:
            arr = inits[node.input[1]]
            if arr.size == 1 and float(arr.reshape(-1)[0]) > 0.0 and float(arr.reshape(-1)[0]) < 1e-2 and eps is None:
                eps = float(arr.reshape(-1)[0])
        elif node.op_type == "Mul" and len(node.input) == 2 and node.input[1] in inits:
            arr = inits[node.input[1]]
            if arr.shape == (D_MODEL,):
                rms_scales.append(np.ascontiguousarray(arr, dtype="<f4"))
        elif node.op_type == "MatMul" and len(node.input) == 2 and node.input[1] in inits:
            arr = inits[node.input[1]]
            # Skip the 8x8 RoPE flip matrix
            if arr.shape == (HEAD_DIM, HEAD_DIM):
                continue
            matmuls.append(np.ascontiguousarray(arr.T, dtype="<f4"))

    expected_rms = NUM_LAYERS * 2 + 1  # 2 per layer + final
    expected_mm = NUM_LAYERS * 7 + 1   # q, k, v, o, gate, up, down per layer + lm_head
    if len(rms_scales) != expected_rms:
        raise ValueError(f"expected {expected_rms} RMSNorm scales in {onnx_path}, found {len(rms_scales)}")
    if len(matmuls) != expected_mm:
        raise ValueError(f"expected {expected_mm} linear MatMul weights in {onnx_path}, found {len(matmuls)}")

    blocks: list[dict[str, np.ndarray]] = []
    for i in range(NUM_LAYERS):
        q, k, v, o, gate, up, down = matmuls[i * 7 : (i + 1) * 7]
        a, f = rms_scales[i * 2], rms_scales[i * 2 + 1]
        expected_shapes = {
            "a": (D_MODEL,),
            "q": (D_MODEL, D_MODEL),
            "k": (N_KV_HEADS * HEAD_DIM, D_MODEL),
            "v": (N_KV_HEADS * HEAD_DIM, D_MODEL),
            "o": (D_MODEL, D_MODEL),
            "f": (D_MODEL,),
            "gate": (D_FF, D_MODEL),
            "up": (D_FF, D_MODEL),
            "down": (D_MODEL, D_FF),
        }
        blk = {"a": a, "q": q, "k": k, "v": v, "o": o, "f": f, "gate": gate, "up": up, "down": down}
        for key, shp in expected_shapes.items():
            if blk[key].shape != shp:
                raise ValueError(f"layer {i} weight '{key}' shape {blk[key].shape} != {shp}")
        blocks.append(blk)

    final_scale = rms_scales[-1]
    lm_head = matmuls[-1]
    if final_scale.shape != (D_MODEL,) or lm_head.shape != (VOCAB_SIZE, D_MODEL):
        raise ValueError(f"unexpected final/lm_head shapes: {final_scale.shape}, {lm_head.shape}")

    return {
        "eps": 1e-5 if eps is None else eps,
        "blocks": blocks,
        "final": final_scale,
        "lm_head": lm_head,
        "embedding": lm_head,  # stories260K ties token embeddings and lm_head
        "onnx_path": str(onnx_path),
    }


def rmsnorm(x: np.ndarray, scale: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xv = np.asarray(x, dtype="<f4")
    ms = np.mean(xv * xv, dtype=np.float32)
    return (xv / np.sqrt(ms + np.float32(eps)) * scale).astype("<f4", copy=False)


def rope_adjacent(x: np.ndarray, pos: int, heads: int) -> np.ndarray:
    """Apply adjacent-pair RoPE matching decode8.onnx (`cos`/`sin` per head dim 8)."""
    z = np.asarray(x, dtype="<f4").reshape(heads, HEAD_DIM)
    theta = pos / (10000.0 ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
    cos = np.cos(theta).astype("<f4")
    sin = np.sin(theta).astype("<f4")
    even = z[:, 0::2]
    odd = z[:, 1::2]
    out = np.empty_like(z)
    out[:, 0::2] = even * cos - odd * sin
    out[:, 1::2] = odd * cos + even * sin
    return out.reshape(-1)


def silu(x: np.ndarray) -> np.ndarray:
    xv = np.asarray(x, dtype="<f4")
    return (xv * (np.float32(1.0) / (np.float32(1.0) + np.exp(-xv)))).astype("<f4", copy=False)


def _call_project(project: ProjectFn, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.asarray(project(x, w), dtype="<f4")
    if out.ndim != 1 or out.shape[0] != w.shape[0]:
        raise ValueError(f"project(x, w) returned shape {out.shape}, expected ({w.shape[0]},)")
    if not np.isfinite(out).all():
        raise ValueError("project(x, w) returned non-finite values")
    return out


def run_layer(
    x: np.ndarray,
    block: dict[str, np.ndarray],
    pos: int,
    past_k: np.ndarray,
    past_v: np.ndarray,
    project: ProjectFn = project_fp32,
    *,
    eps: float = 1e-5,
    fuse_qkv: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one transformer layer (RMSNorm -> QKV -> RoPE -> GQA -> O -> residual -> RMSNorm -> SiLU MLP -> residual).

    `past_k` and `past_v` have shape `(7, 32)` with valid history in rows `0..pos-1` (exact decode8 layout).
    Returns `(next_x[64], new_k[32], new_v[32])`.
    """
    xv = np.asarray(x, dtype="<f4")
    z = rmsnorm(xv, block["a"], eps)

    if fuse_qkv:
        w_qkv = np.concatenate([block["q"], block["k"], block["v"]], axis=0)
        qkv = _call_project(project, z, w_qkv)
        q_raw, k_raw, v_raw = qkv[:64], qkv[64:96], qkv[96:128]
    else:
        q_raw = _call_project(project, z, block["q"])
        k_raw = _call_project(project, z, block["k"])
        v_raw = _call_project(project, z, block["v"])

    q = rope_adjacent(q_raw, pos, N_HEADS).reshape(N_HEADS, 1, HEAD_DIM)
    new_k = rope_adjacent(k_raw, pos, N_KV_HEADS)
    new_v = v_raw

    # Exact decode8.onnx 7-slot past + current slot 7 + causal mask
    k_all = np.concatenate([past_k, new_k[None, :]], axis=0).reshape(8, N_KV_HEADS, HEAD_DIM)
    v_all = np.concatenate([past_v, new_v[None, :]], axis=0).reshape(8, N_KV_HEADS, HEAD_DIM)
    # Repeat each KV head twice (contiguous pairing: 4 -> 8)
    k_rep = np.repeat(k_all, 2, axis=1).transpose(1, 0, 2)  # (8, 8, 8)
    v_rep = np.repeat(v_all, 2, axis=1).transpose(1, 0, 2)  # (8, 8, 8)

    scale = np.float32(HEAD_DIM ** -0.5)
    scores = np.matmul(q, k_rep.transpose(0, 2, 1)) * scale  # (8, 1, 8)
    mask = np.full((1, 1, 8), -10000.0, dtype="<f4")
    mask[0, 0, :pos] = 0.0
    mask[0, 0, 7] = 0.0
    scores = scores + mask
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    attn = np.matmul(probs, v_rep).reshape(D_MODEL).astype("<f4", copy=False)

    x_mid = (xv + _call_project(project, attn, block["o"])).astype("<f4", copy=False)

    z2 = rmsnorm(x_mid, block["f"], eps)
    gate = _call_project(project, z2, block["gate"])
    up = _call_project(project, z2, block["up"])
    ff = (silu(gate) * up).astype("<f4", copy=False)
    x_out = (x_mid + _call_project(project, ff, block["down"])).astype("<f4", copy=False)
    return x_out, new_k, new_v


def run_step(
    model: dict[str, Any],
    x: np.ndarray,
    pos: int,
    cache: dict[str, np.ndarray],
    project: ProjectFn = project_fp32,
    *,
    num_layers: int = NUM_LAYERS,
    fuse_qkv: bool = False,
) -> dict[str, Any]:
    """Run layers `0..num_layers-1` for one decode step (plus lm_head when `num_layers == 5`)."""
    if not 1 <= num_layers <= NUM_LAYERS:
        raise ValueError(f"num_layers must be in 1..{NUM_LAYERS}, got {num_layers}")
    h = np.asarray(x, dtype="<f4")
    out: dict[str, Any] = {"layer_hidden": []}
    for i in range(num_layers):
        h, nk, nv = run_layer(
            h,
            model["blocks"][i],
            pos,
            cache[f"past_key{i}"],
            cache[f"past_value{i}"],
            project,
            eps=model["eps"],
            fuse_qkv=fuse_qkv,
        )
        out[f"key{i}"] = nk
        out[f"value{i}"] = nv
        out["layer_hidden"].append(h)
    out["hidden"] = h
    if num_layers == NUM_LAYERS:
        logits = _call_project(project, rmsnorm(h, model["final"], model["eps"]), model["lm_head"])
        out["logits"] = logits
        out["pred"] = int(np.argmax(logits))
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    na = math.sqrt(float(np.dot(af, af)))
    nb = math.sqrt(float(np.dot(bf, bf)))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(af, bf) / (na * nb))


def _load_ref_tensor(ref_dir: Path, filename: str, count: int) -> np.ndarray:
    p = ref_dir / filename
    if not p.is_file():
        raise ValueError(f"reference tensor missing: {p}")
    arr = np.fromfile(p, dtype="<f4")
    if arr.size != count:
        raise ValueError(f"reference tensor {p} has {arr.size} floats, expected {count}")
    return arr


def run_decode(
    model: dict[str, Any],
    *,
    steps: int = 8,
    project: ProjectFn = project_bf16,
    start_token: int = 1,
    num_layers: int = NUM_LAYERS,
    fuse_qkv: bool = False,
    ref_dir: Path | None = None,
    dump_dir: Path | None = None,
) -> dict[str, Any]:
    """Run autoregressive greedy decoding (or prefix layers) and audit against optional `decode8` refs."""
    if not 1 <= steps <= 8:
        raise ValueError(f"steps must be in 1..8 for decode8 cache layout, got {steps}")
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
    cache = {f"past_{k}": np.zeros((7, 32), dtype="<f4") for k in KV_NAMES}
    token = start_token
    tokens: list[int] = []
    step_reports: list[dict[str, Any]] = []
    max_logit_abs = 0.0
    min_logit_cos = 1.0
    max_kv_abs = 0.0
    per_kv_max: dict[str, float] = {f"{kind}{i}": 0.0 for i in range(num_layers) for kind in ("key", "value")}
    first_diverge: int | None = None

    for pos in range(steps):
        x = model["embedding"][token]
        if ref_dir is not None and pos == 0:
            ref_x0 = _load_ref_tensor(ref_dir, "0_in_X.f32le", D_MODEL)
            x0_diff = float(np.max(np.abs(x - ref_x0)))
            if x0_diff > 1e-6:
                raise ValueError(f"embedding[BOS] differs from 0_in_X.f32le by {x0_diff}")
        if dump_dir is not None:
            theta = np.repeat(pos / (10000.0 ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM)), 2)[None, None, :]
            mask = np.full((1, 8), -10000.0, dtype="<f4")
            mask[0, :pos] = 0.0
            mask[0, 7] = 0.0
            (dump_dir / f"{pos}_in_X.f32le").write_bytes(np.ascontiguousarray(x, dtype="<f4").tobytes())
            (dump_dir / f"{pos}_in_cos.f32le").write_bytes(np.cos(theta).astype("<f4").tobytes())
            (dump_dir / f"{pos}_in_sin.f32le").write_bytes(np.sin(theta).astype("<f4").tobytes())
            (dump_dir / f"{pos}_in_mask.f32le").write_bytes(mask.tobytes())
            for kname in KV_NAMES:
                (dump_dir / f"{pos}_in_past_{kname}.f32le").write_bytes(cache[f"past_{kname}"].astype("<f4").tobytes())

        res = run_step(model, x, pos, cache, project, num_layers=num_layers, fuse_qkv=fuse_qkv)

        if dump_dir is not None:
            if num_layers == NUM_LAYERS:
                (dump_dir / f"{pos}_out_logits.f32le").write_bytes(res["logits"].astype("<f4").tobytes())
            for i in range(num_layers):
                (dump_dir / f"{pos}_out_key{i}.f32le").write_bytes(res[f"key{i}"].astype("<f4").tobytes())
                (dump_dir / f"{pos}_out_value{i}.f32le").write_bytes(res[f"value{i}"].astype("<f4").tobytes())

        rep: dict[str, Any] = {"pos": pos, "input_token": token}
        if num_layers == NUM_LAYERS:
            pred = res["pred"]
            tokens.append(pred)
            rep["pred"] = pred

        if ref_dir is not None:
            kv_step_max = 0.0
            for i in range(num_layers):
                for kind in ("key", "value"):
                    kname = f"{kind}{i}"
                    ref_arr = _load_ref_tensor(ref_dir, f"{pos}_out_{kname}.f32le", 32)
                    diff = float(np.max(np.abs(res[kname] - ref_arr)))
                    per_kv_max[kname] = max(per_kv_max[kname], diff)
                    kv_step_max = max(kv_step_max, diff)
                    max_kv_abs = max(max_kv_abs, diff)
            rep["kv_max_abs"] = round(kv_step_max, 6)

            if num_layers == NUM_LAYERS:
                ref_logits = _load_ref_tensor(ref_dir, f"{pos}_out_logits.f32le", VOCAB_SIZE)
                ref_pred = int(np.argmax(ref_logits))
                ldiff = float(np.max(np.abs(res["logits"] - ref_logits)))
                lcos = _cosine(res["logits"], ref_logits)
                max_logit_abs = max(max_logit_abs, ldiff)
                min_logit_cos = min(min_logit_cos, lcos)
                rep["ref_pred"] = ref_pred
                rep["token_match"] = res["pred"] == ref_pred
                rep["logits_max_abs"] = round(ldiff, 6)
                rep["logits_cosine"] = round(lcos, 8)
                if res["pred"] != ref_pred and first_diverge is None:
                    first_diverge = pos

        step_reports.append(rep)

        if pos < 7:
            for i in range(num_layers):
                cache[f"past_key{i}"][pos] = res[f"key{i}"]
                cache[f"past_value{i}"][pos] = res[f"value{i}"]

        if num_layers == NUM_LAYERS:
            token = res["pred"]
        elif ref_dir is not None and pos + 1 < steps:
            # For partial-layer prefix verification, advance input token from reference sequence.
            next_ref_logits = _load_ref_tensor(ref_dir, f"{pos}_out_logits.f32le", VOCAB_SIZE)
            token = int(np.argmax(next_ref_logits))

    summary: dict[str, Any] = {
        "origin": "numpy_reference",
        "onnx_path": model["onnx_path"],
        "num_layers": num_layers,
        "steps": steps,
        "fuse_qkv": fuse_qkv,
        "tokens": tokens,
        "target_tokens": TARGET_TOKENS[:steps] if num_layers == NUM_LAYERS else None,
        "tokens_exact": (tokens == TARGET_TOKENS[:steps]) if num_layers == NUM_LAYERS else None,
        "first_diverge": first_diverge,
        "max_logits_abs": round(max_logit_abs, 6) if (ref_dir is not None and num_layers == NUM_LAYERS) else None,
        "min_logits_cosine": round(min_logit_cos, 8) if (ref_dir is not None and num_layers == NUM_LAYERS) else None,
        "max_kv_abs": round(max_kv_abs, 6) if ref_dir is not None else None,
        "per_kv_max_abs": {k: round(v, 6) for k, v in per_kv_max.items()} if ref_dir is not None else None,
        "step_reports": step_reports,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decode_dir", type=Path, help="Directory containing decode8.onnx (and optional *_out_*.f32le refs) or decode8.onnx path")
    parser.add_argument("--mode", choices=("fp32", "bf16", "both"), default="both")
    parser.add_argument("--layers", type=int, default=NUM_LAYERS, choices=range(1, NUM_LAYERS + 1))
    parser.add_argument("--steps", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--fuse-qkv", action="store_true", help="Call project(x, concat(q,k,v)) as one [128, 64] projection per layer")
    parser.add_argument("--dump-dir", type=Path, default=None, help="Optional directory to write check_cache.py-compatible *.f32le tensors (fp32 or bf16 mode)")
    parser.add_argument("--no-ref", action="store_true", help="Skip comparing against *_out_*.f32le reference tensors")
    args = parser.parse_args(argv)

    try:
        model = extract_model(args.decode_dir)
        ref_dir = None if args.no_ref else (args.decode_dir if args.decode_dir.is_dir() else None)
        if args.mode == "fp32":
            out = run_decode(model, steps=args.steps, project=project_fp32, num_layers=args.layers, fuse_qkv=args.fuse_qkv, ref_dir=ref_dir, dump_dir=args.dump_dir)
            out["callback"] = "project_fp32"
        elif args.mode == "bf16":
            out = run_decode(model, steps=args.steps, project=project_bf16, num_layers=args.layers, fuse_qkv=args.fuse_qkv, ref_dir=ref_dir, dump_dir=args.dump_dir)
            out["callback"] = "project_bf16"
        else:
            if args.dump_dir is not None:
                raise ValueError("--dump-dir requires --mode fp32 or --mode bf16")
            fp32_res = run_decode(model, steps=args.steps, project=project_fp32, num_layers=args.layers, fuse_qkv=args.fuse_qkv, ref_dir=ref_dir)
            fp32_res["callback"] = "project_fp32"
            bf16_res = run_decode(model, steps=args.steps, project=project_bf16, num_layers=args.layers, fuse_qkv=args.fuse_qkv, ref_dir=ref_dir)
            bf16_res["callback"] = "project_bf16"
            out = {"fp32": fp32_res, "bf16": bf16_res}
        print(json.dumps(out, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
