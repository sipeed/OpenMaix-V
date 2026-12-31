"""Declarative Model Graph IR (Dense MHA/GQA + Qwen3.5 hybrid MoE), Searchable Schedule IR,
Roofline Calculator, and Separate Measured Cost Table.

Pure Python 3.10+ standard library. Strictly separates:
  1. Semantic Model Graph IR (validates config structure; explicitly rejects unsupported hybrid/MoE configs)
  2. Transform / Schedule IR (knobs for fixed optimizers or AI Agent skills + OCM verifier)
  3. Roofline Calculator (separates GEMM-only vs. full-block prefill FLOPs/bytes and KV read+write)
  4. Measured Cost Table (parsed directly from archived board logs; never mixed with projections)
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

OCM_START = 0x70000
OCM_END = 0xC2000
FP4_TILE_BYTES = 37376  # 128 rows x K=512: 32768 B codes + 512 B zeros + 4096 B FP8 scales

PRESETS: dict[str, dict] = {
    "stories260k": {
        "name": "stories260K",
        "num_hidden_layers": 5,
        "hidden_size": 64,
        "intermediate_size": 172,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "vocab_size": 512,
        "rope_theta": 10000.0,
        "quant": "fp4",
        "qk_norm": False,
    },
    "qwen3_4b": {
        "name": "Qwen3-4B (historical)",
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rope_theta": 1000000.0,
        "quant": "fp4",
        "qk_norm": True,
    },
    "qwen3_vl_4b": {
        "name": "Qwen3-VL-4B-Instruct (text tower)",
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rope_theta": 5000000.0,
        "quant": "fp4",
        "qk_norm": True,
    },
    "qwen35_35b_a3b": {
        "name": "Qwen3.5-35B-A3B (hybrid projections)",
        "model_type": "qwen3_5_moe_text",
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "attn_output_gate": True,
        "mamba_ssm_dtype": "float32",
        "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "rope_theta": 10000000.0,
        "quant": "fp4",
        "qk_norm": True,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "shared_expert_intermediate_size": 512,
    },
}


def bytes_per_weight(quant: str) -> float:
    return {"fp4": 9.0 / 16.0, "mx4": 17.0 / 32.0, "g128": 17.0 / 32.0, "bf16": 2.0}[quant]


def _extract_rope_theta(c: dict) -> float:
    rp = c.get("rope_parameters")
    if isinstance(rp, dict) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    return float(c.get("rope_theta", 10000.0))


def model_from_config(cfg: dict) -> dict:
    """Lower a Dense MHA/GQA or verified Qwen3.5 hybrid MoE HF config into a Semantic Model Graph IR.

    Explicitly rejects unsupported hybrid linear-attention / gated-attention / MoE configs.
    """
    c = cfg.get("text_config", cfg)
    quant = str(cfg.get("quant", "fp4"))
    bpw = bytes_per_weight(quant)
    if c.get("model_type") == "qwen3_5_moe_text":
        from .hybrid import hybrid
        return hybrid(c, cfg.get("name", "Qwen3.5 MoE text"), quant, bpw)
    layer_types = c.get("layer_types")
    if isinstance(layer_types, list) and any(t != "full_attention" for t in layer_types):
        raise ValueError(
            "unsupported hybrid layer_types (contains non-full_attention layers); "
            "only verified qwen3_5_moe_text hybrid configs are supported"
        )
    if c.get("attn_output_gate") or any(k in c for k in ("linear_num_key_heads", "linear_conv_kernel_dim", "full_attention_interval")):
        raise ValueError("unsupported hybrid linear-attention architecture")
    if int(c.get("num_experts", 0) or 0) > 0 or int(c.get("num_local_experts", 0) or 0) > 0:
        raise ValueError("unsupported sparse MoE config (only verified qwen3_5_moe_text is supported)")

    layers = int(c["num_hidden_layers"])
    h = int(c["hidden_size"])
    inter = int(c["intermediate_size"])
    qh = int(c["num_attention_heads"])
    kvh = int(c["num_key_value_heads"])
    hd = int(c.get("head_dim", h // qh))
    vocab = int(c["vocab_size"])
    qk_norm = bool(c.get("qk_norm", True))

    q_dim, kv_dim = qh * hd, kvh * hd
    ops = [
        {"id": "norm1", "op": "rmsnorm", "in": ["h_in"], "out": ["x1"], "shape": [h]},
        {"id": "q_proj", "op": "linear", "in": ["x1"], "out": ["q"], "m": q_dim, "k": h, "w_bytes": int(q_dim * h * bpw)},
        {"id": "k_proj", "op": "linear", "in": ["x1"], "out": ["k"], "m": kv_dim, "k": h, "w_bytes": int(kv_dim * h * bpw)},
        {"id": "v_proj", "op": "linear", "in": ["x1"], "out": ["v"], "m": kv_dim, "k": h, "w_bytes": int(kv_dim * h * bpw)},
        {"id": "qk_rope", "op": "qk_norm_rope" if qk_norm else "rope", "in": ["q", "k"], "out": ["q_r", "k_r"], "q_heads": qh, "kv_heads": kvh, "head_dim": hd},
        {"id": "attn", "op": "gqa_attention", "in": ["q_r", "k_r", "v"], "out": ["attn_out"], "q_heads": qh, "kv_heads": kvh, "head_dim": hd},
        {"id": "o_proj", "op": "linear", "in": ["attn_out"], "out": ["o"], "m": h, "k": q_dim, "w_bytes": int(h * q_dim * bpw)},
        {"id": "res1", "op": "add", "in": ["h_in", "o"], "out": ["h_mid"], "shape": [h]},
        {"id": "norm2", "op": "rmsnorm", "in": ["h_mid"], "out": ["x2"], "shape": [h]},
        {"id": "gate_proj", "op": "linear", "in": ["x2"], "out": ["g"], "m": inter, "k": h, "w_bytes": int(inter * h * bpw)},
        {"id": "up_proj", "op": "linear", "in": ["x2"], "out": ["u"], "m": inter, "k": h, "w_bytes": int(inter * h * bpw)},
        {"id": "swiglu", "op": "swiglu", "in": ["g", "u"], "out": ["act"], "shape": [inter]},
        {"id": "down_proj", "op": "linear", "in": ["act"], "out": ["ffn_out"], "m": h, "k": inter, "w_bytes": int(h * inter * bpw)},
        {"id": "res2", "op": "add", "in": ["h_mid", "ffn_out"], "out": ["h_out"], "shape": [h]},
    ]

    layer_active_w = sum(op.get("w_bytes", 0) for op in ops)
    layer_active_params = sum(op["m"] * op["k"] for op in ops if op["op"] == "linear")
    head_params = vocab * h
    head_w = int(head_params * bpw)
    return {
        "schema": "openmaix.model_ir.v1",
        "arch": "dense_gqa",
        "name": cfg.get("name", "custom"),
        "layers": layers,
        "full_attention_layers": layers,
        "hidden_size": h,
        "intermediate_size": inter,
        "q_heads": qh,
        "kv_heads": kvh,
        "head_dim": hd,
        "vocab_size": vocab,
        "rope_theta": _extract_rope_theta(c),
        "quant": quant,
        "layer_ops": ops,
        "layer_active_params": layer_active_params,
        "layer_active_weight_bytes": layer_active_w,
        "lm_head_params": head_params,
        "lm_head_weight_bytes": head_w,
        "token_active_params": layers * layer_active_params + head_params,
        "token_active_weight_bytes": layers * layer_active_w + head_w,
        "prefill_gemm_flops_per_token": 2 * layers * layer_active_params,
    }


def roofline(
    model_ir: dict,
    bw_gbs: float = 240.0,
    compute_tflops: float = 18.7,
    prior_kv_tokens: int = 0,
    prefill_block: int = 256,
    union: int | None = None,
    include_kv_write: bool = True,
) -> dict:
    """Compute theoretical decode (bandwidth) and prefill (min of compute & bandwidth) upper bounds.

    - Decode KV traffic explicitly accounts for `prior_kv_tokens` BF16 KV reads PLUS 1 new KV write
      when `include_kv_write=True` (default, so `prior_kv_tokens=0` still writes 1 new KV slot;
      pass `include_kv_write=False` / `--weights-only` for weight-only lower bounds).
    - Hybrid models additionally account for `state_rw_bytes` and MoE expert `union` per block.
    """
    if (
        not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (bw_gbs, compute_tflops))
        or type(prior_kv_tokens) != int
        or prior_kv_tokens < 0
        or type(prefill_block) != int
        or not (0 <= prefill_block <= 262144)
    ):
        raise ValueError("invalid roofline rate or length")

    full_layers = model_ir.get("full_attention_layers", model_ir["layers"])
    state_rw = model_ir.get("state_rw_bytes", 0)
    kv_slot_bytes = full_layers * model_ir["kv_heads"] * model_ir["head_dim"] * 2 * 2  # K + V, BF16
    kv_read_bytes = prior_kv_tokens * kv_slot_bytes
    kv_write_bytes = kv_slot_bytes if include_kv_write else 0
    kv_total_bytes = kv_read_bytes + kv_write_bytes

    decode_bytes = model_ir["token_active_weight_bytes"] + kv_total_bytes + state_rw
    decode_ms = (decode_bytes / (bw_gbs * 1e9)) * 1e3
    decode_tok_s = 1e3 / decode_ms

    gemm_flops = model_ir["prefill_gemm_flops_per_token"]
    extra_expert_bytes = 0
    if "top_k" in model_ir:
        blk_for_union = max(1, prefill_block)
        k = model_ir["top_k"]
        upper = min(model_ir["expert_count"], blk_for_union * k)
        if union is None:
            union = upper
        if type(union) != int or not (k <= union <= upper):
            raise ValueError("expert union out of range")
        extra_expert_bytes = model_ir["extra_expert_bytes_all_layers"] * (union - k)
    elif union is not None:
        raise ValueError("expert union requires hybrid MoE")

    if prefill_block > 0:
        attn_flops_per_tok = full_layers * model_ir["q_heads"] * model_ir["head_dim"] * 2 * (prefill_block + 1)
        head_flops_per_tok = (2 * model_ir["lm_head_params"]) / prefill_block
        total_prefill_flops = gemm_flops + attn_flops_per_tok + head_flops_per_tok
        prefill_bytes = (
            model_ir["token_active_weight_bytes"]
            + extra_expert_bytes
            + state_rw
            + prefill_block * kv_slot_bytes
        )
        prefill_tok_s = min((compute_tflops * 1e12) / total_prefill_flops, (prefill_block * bw_gbs * 1e9) / prefill_bytes)
    else:
        total_prefill_flops = gemm_flops
        prefill_bytes = model_ir["token_active_weight_bytes"] + extra_expert_bytes + state_rw
        prefill_tok_s = (compute_tflops * 1e12) / total_prefill_flops

    return {
        "kind": "theoretical_roofline_upper_bound_not_measured_speed",
        "model": model_ir["name"],
        "bw_gbs": bw_gbs,
        "compute_tflops": compute_tflops,
        "decode_weight_bytes": model_ir["token_active_weight_bytes"],
        "decode_weight_only_ceiling_tok_s": round((bw_gbs * 1e9) / model_ir["token_active_weight_bytes"], 2),
        "decode_kv_read_bytes": kv_read_bytes,
        "decode_kv_write_bytes": kv_write_bytes,
        "state_read_write_bytes": state_rw,
        "decode_total_bytes": decode_bytes,
        "decode_min_ms_per_tok": round(decode_ms, 3),
        "decode_ceiling_tok_s": round(decode_tok_s, 2),
        "prefill_block": prefill_block,
        "expert_union_per_layer": union,
        "prefill_counted_bytes": prefill_bytes,
        "prefill_gemm_only_gflops_per_tok": round(gemm_flops / 1e9, 3),
        "prefill_total_gflops_per_tok": round(total_prefill_flops / 1e9, 3),
        "prefill_ceiling_tok_s": round(prefill_tok_s, 1),
    }


def verify_ocm_layout(x_bytes: int, double_buf: bool, residual_bytes: int = 0, out_bytes: int = 4096) -> dict:
    """Verify strict non-overlap and 32B alignment of all private OCM regions within 0x70000..0xc2000."""
    regions = [("weight_slot0", 0x70000, 0x70000 + FP4_TILE_BYTES)]
    if double_buf:
        regions.append(("weight_slot1", 0x7A000, 0x7A000 + FP4_TILE_BYTES))
        x_base = 0x88000
    else:
        x_base = 0x80000
    regions.append(("activation_x", x_base, x_base + x_bytes))
    if residual_bytes > 0:
        regions.append(("residual_in", 0xB8000, 0xB8000 + residual_bytes))
        regions.append(("residual_out", 0xB9000, 0xB9000 + residual_bytes))
    regions.append(("scratch", 0xC0000, 0xC1000))
    regions.append(("result", 0xC1000, 0xC1000 + out_bytes))

    ordered = sorted(regions, key=lambda r: r[1])
    for name, start, end in ordered:
        if start % 32 != 0 or end % 32 != 0:
            raise ValueError(f"unaligned OCM region {name}: [{hex(start)}, {hex(end)})")
        if start < OCM_START or end > OCM_END:
            raise ValueError(f"out-of-bounds OCM region {name}: [{hex(start)}, {hex(end)})")
    for (n1, s1, e1), (n2, s2, e2) in zip(ordered, ordered[1:]):
        if e1 > s2:
            raise ValueError(f"OCM overlap between {n1} [{hex(s1)},{hex(e1)}) and {n2} [{hex(s2)},{hex(e2)})")
    used = sum(e - s for _, s, e in ordered)
    return {
        "valid": True,
        "ocm_window": [hex(OCM_START), hex(OCM_END)],
        "used_bytes": used,
        "regions": [{"name": n, "start": hex(s), "end": hex(e), "bytes": e - s} for n, s, e in ordered],
    }


CANDIDATE_SCHEDULES: list[dict] = [
    {
        "id": "S0_single_27",
        "description": "Current 27-call/layer single-X packed schedule (4B shape only; single-slot serialized SDMA/CONV)",
        "input_binding": "single_packed",
        "double_buf": False,
        "fusion_level": "per_op_27",
        "max_tile_rows": 4096,
        "status": "measured_on_legacy_qwen3_4b",
    },
    {
        "id": "S1_double_buf_27",
        "description": "2-slot SDMA/CONV double buffering + post-run guard bench mode (4B shape; drop-in compatible)",
        "input_binding": "single_packed",
        "double_buf": True,
        "fusion_level": "per_op_27",
        "max_tile_rows": 4096,
        "status": "local_sim_verified",
    },
    {
        "id": "S2_multi_input_27",
        "description": "Multi-input zero-copy (X, W, R) + 2-slot double buffering (4B shape; eliminates X-into-W repacking)",
        "input_binding": "multi_zero_copy",
        "double_buf": True,
        "fusion_level": "per_op_27",
        "max_tile_rows": 4096,
        "status": "local_sim_verified",
    },
    {
        "id": "S3_fused_blocks_4",
        "description": "Target: multi-input + hardware-loop full projections + block fusion (QKV+RoPE / Attn+O / FFN)",
        "input_binding": "multi_zero_copy",
        "double_buf": True,
        "fusion_level": "fused_blocks_4",
        "max_tile_rows": 19456,
        "status": "planned_structural_target",
    },
    {
        "id": "S4_fused_layer_1",
        "description": "Target: reusable 1-layer fused body + 1-call lm_head (L+1 calls/token)",
        "input_binding": "multi_zero_copy",
        "double_buf": True,
        "fusion_level": "fused_layer_1",
        "max_tile_rows": 151936,
        "status": "planned_structural_target",
    },
    {
        "id": "S5_full_decode_loop",
        "description": "Target: full-model decode hardware loop + 1-call lm_head (1-2 calls/token)",
        "input_binding": "multi_zero_copy",
        "double_buf": True,
        "fusion_level": "full_decode_1",
        "max_tile_rows": 151936,
        "status": "planned_structural_target",
    },
]


def supports_4b_schedules(model_ir: dict) -> bool:
    return (
        model_ir.get("arch") == "dense_gqa"
        and model_ir["layers"] == 36
        and model_ir["hidden_size"] == 2560
        and model_ir["intermediate_size"] == 9728
        and model_ir["q_heads"] == 32
        and model_ir["kv_heads"] == 8
        and model_ir["head_dim"] == 128
    )


def analyze_schedule(model_ir: dict, sched: dict) -> dict:
    """Compute exact structural call/traffic counts and verify OCM safety (4B FP4 shapes only)."""
    if not supports_4b_schedules(model_ir):
        raise ValueError(
            f"schedule {sched['id']} only applies to 36-layer 2560/9728 Dense 4B models, "
            f"not {model_ir['name']}"
        )
    layers = model_ir["layers"]
    h = model_ir["hidden_size"]
    inter = model_ir["intermediate_size"]
    vocab = model_ir["vocab_size"]
    level = sched["fusion_level"]
    double_buf = bool(sched["double_buf"])
    zero_copy = sched["input_binding"] == "multi_zero_copy"

    if level == "per_op_27":
        calls_per_layer = 27
        head_calls = math.ceil(vocab / 4096) + 1
        # Exact 27-call decode output token X repack: 36 * 112,640 B (layer proj) + 38 * 5,120 B (lm_head) = 4,249,600 B
        host_pack_per_layer = 0 if zero_copy else 112640
        host_pack_head = 0 if zero_copy else 38 * 5120
    elif level == "fused_blocks_4":
        calls_per_layer = 4
        head_calls = 1
        host_pack_per_layer = 0
        host_pack_head = 0
    elif level == "fused_layer_1":
        calls_per_layer = 1
        head_calls = 1
        host_pack_per_layer = 0
        host_pack_head = 0
    elif level == "full_decode_1":
        calls_per_layer = 0
        head_calls = 1
        host_pack_per_layer = 0
        host_pack_head = 0
    else:
        raise ValueError(f"unknown fusion_level: {level}")

    calls_per_token = 1 if level == "full_decode_1" else (layers * calls_per_layer + head_calls)
    host_pack_bytes = layers * host_pack_per_layer + host_pack_head
    max_x_bytes = max(h, inter, model_ir["q_heads"] * model_ir["head_dim"]) * 2
    ocm = verify_ocm_layout(max_x_bytes, double_buf=double_buf, residual_bytes=4096, out_bytes=4096)
    wide_rounds = 40
    barrier_phases_wide = (wide_rounds + 2) if double_buf else (2 * wide_rounds + 1)

    return {
        "kind": "structural_projection_not_measured_speed",
        "schedule_id": sched["id"],
        "status": sched["status"],
        "input_binding": sched["input_binding"],
        "double_buf": double_buf,
        "fusion_level": level,
        "calls_per_layer": calls_per_layer,
        "head_calls": head_calls,
        "calls_per_token_decode": calls_per_token,
        "host_x_repack_bytes_per_decode_token": host_pack_bytes,
        "barrier_phases_40_round_wide": barrier_phases_wide,
        "ocm_valid": ocm["valid"],
        "ocm_used_bytes": ocm["used_bytes"],
    }


def parse_device_log(path: Path) -> dict:
    """Parse an archived board log (data/qwen/{table,wide,both}_device.txt) directly from disk."""
    lines = path.read_text(encoding="utf-8").splitlines()
    init_us = 0.0
    pos_us = []
    linear_calls = 0
    linear_sync_us = 0.0
    other_calls = 0
    other_sync_us = 0.0
    parts_us = {}
    proj_flushes = 0
    proj_bytes = 0
    for ln in lines:
        toks = ln.split()
        if not toks:
            continue
        if toks[0] == "init_us":
            init_us = float(toks[1])
        elif toks[0] == "position":
            pos_us.append(float(toks[5]))
        elif toks[0] == "projection_flushes":
            proj_flushes, proj_bytes = int(toks[1]), int(toks[3])
        elif toks[0] == "parts_us":
            for i in range(1, len(toks), 2):
                parts_us[toks[i]] = float(toks[i + 1])
        elif len(toks) == 4 and toks[2] == "sync_us":
            c, s = int(toks[1]), float(toks[3])
            if toks[0].startswith("linear"):
                linear_calls += c
                linear_sync_us += s
            else:
                other_calls += c
                other_sync_us += s
    return {
        "source": str(path),
        "positions": len(pos_us),
        "init_ms": round(init_us / 1000.0, 3),
        "total_ms": round(sum(pos_us) / 1000.0, 3),
        "linear_calls": linear_calls,
        "linear_sync_ms": round(linear_sync_us / 1000.0, 3),
        "non_linear_calls": other_calls,
        "non_linear_sync_ms": round(other_sync_us / 1000.0, 3),
        "projection_flushes": proj_flushes,
        "projection_flush_bytes": proj_bytes,
        "parts_ms": {k: round(v / 1000.0, 3) for k, v in parts_us.items()},
    }


def measured_baselines(repo_root: Path) -> list[dict]:
    """Return strictly labeled measured board logs (separate from projections)."""
    entries = []
    for label, rel in (
        ("legacy_qwen3_4b_37call", "data/qwen/table_device.txt"),
        ("legacy_qwen3_4b_29call", "data/qwen/wide_device.txt"),
        ("legacy_qwen3_4b_27call", "data/qwen/both_device.txt"),
    ):
        p = repo_root / rel
        if p.is_file():
            row = parse_device_log(p)
            row["id"] = label
            row["origin"] = "archived_board_log_legacy_qwen3_4b_single_run"
            entries.append(row)
    return entries


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("inspect", "compare", "baselines", "roofline"):
        sp = sub.add_parser(name)
        if name in ("inspect", "compare", "roofline"):
            sp.add_argument("--model", choices=sorted(PRESETS), default="qwen3_vl_4b")
            sp.add_argument("--config", type=Path, help="Optional HF config.json path")
        if name == "roofline":
            sp.add_argument("--bw", type=float, default=240.0, help="Assumed memory bandwidth in GB/s (e.g. 136, 240, 273.056)")
            sp.add_argument("--tflops", type=float, default=18.7, help="Calibrated GEMM compute throughput in TFLOP/s")
            sp.add_argument("--prior-kv", type=int, default=14, help="Prior KV token count (adds prior reads + 1 new write unless --exclude-kv)")
            sp.add_argument("--exclude-kv", "--weights-only", dest="exclude_kv", action="store_true", help="Exclude KV read/write traffic (sets prior-kv=0 and include_kv_write=False; hybrid state RW still included)")
            sp.add_argument("--prefill-block", type=int, default=256, help="Causal prefill block length (0 = GEMM-only FLOPs)")
            sp.add_argument("--union", type=int, default=None, help="Distinct routed experts per layer for hybrid MoE prefill")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if a.cmd == "baselines":
            print(json.dumps(measured_baselines(root), indent=2, ensure_ascii=False))
            return
        cfg = json.loads(a.config.read_text(encoding="utf-8")) if a.config else PRESETS[a.model]
        ir = model_from_config(cfg)
        if a.cmd == "inspect":
            print(json.dumps(ir, indent=2, ensure_ascii=False))
        elif a.cmd == "roofline":
            pkv = 0 if a.exclude_kv else a.prior_kv
            print(json.dumps(roofline(ir, bw_gbs=a.bw, compute_tflops=a.tflops, prior_kv_tokens=pkv, prefill_block=a.prefill_block, union=a.union, include_kv_write=not a.exclude_kv), indent=2, ensure_ascii=False))
        else:
            if supports_4b_schedules(ir):
                schedules = [analyze_schedule(ir, s) for s in CANDIDATE_SCHEDULES]
                sched_note = None
            else:
                schedules = []
                sched_note = f"4B S0-S5 schedules apply only to 36-layer 2560/9728 Dense 4B models, not {ir['name']}"
            out = {
                "model_summary": {k: ir[k] for k in ("name", "layers", "hidden_size", "intermediate_size", "q_heads", "kv_heads", "head_dim", "vocab_size", "rope_theta", "quant", "token_active_weight_bytes")},
                "roofline_136gbs": roofline(ir, bw_gbs=136.0, compute_tflops=18.7, prior_kv_tokens=14, prefill_block=256),
                "roofline_240gbs": roofline(ir, bw_gbs=240.0, compute_tflops=18.7, prior_kv_tokens=14, prefill_block=256),
                "roofline_273gbs": roofline(ir, bw_gbs=273.056, compute_tflops=18.7, prior_kv_tokens=14, prefill_block=256),
                "schedules": schedules,
                "schedule_note": sched_note,
                "measured_baselines": measured_baselines(root),
            }
            print(json.dumps(out, indent=2, ensure_ascii=False))
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
