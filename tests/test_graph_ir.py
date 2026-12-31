"""Unit tests for declarative Model IR, Roofline bounds, Schedule IR OCM checks, and multi-input zero-copy graphs."""
import importlib.util
import unittest
from pathlib import Path
from tools.graph_ir import (
    CANDIDATE_SCHEDULES,
    PRESETS,
    analyze_schedule,
    measured_baselines,
    model_from_config,
    roofline,
    verify_ocm_layout,
)


class GraphIRTests(unittest.TestCase):
    def test_roofline_bounds_and_kv_read_write(self):
        vl = model_from_config(PRESETS["qwen3_vl_4b"])
        self.assertEqual(vl["token_active_weight_bytes"], 2262528000)
        r136 = roofline(vl, bw_gbs=136.0, compute_tflops=18.7, prior_kv_tokens=14, prefill_block=256)
        self.assertEqual(r136["decode_kv_read_bytes"], 2064384)
        self.assertEqual(r136["decode_kv_write_bytes"], 147456)
        self.assertEqual(r136["decode_total_bytes"], 2264739840)
        self.assertEqual(r136["decode_ceiling_tok_s"], 60.05)
        self.assertEqual(r136["prefill_gemm_only_gflops_per_tok"], 7.267)
        self.assertAlmostEqual(r136["prefill_total_gflops_per_tok"], 7.345, delta=0.002)

        r240 = roofline(vl, bw_gbs=240.0, compute_tflops=18.7, prior_kv_tokens=14, prefill_block=256)
        self.assertEqual(r240["decode_ceiling_tok_s"], 105.97)
        r273 = roofline(vl, bw_gbs=273.056, compute_tflops=18.7, prior_kv_tokens=14, prefill_block=256)
        self.assertEqual(r273["decode_ceiling_tok_s"], 120.57)

        # prior_kv_tokens=0 still writes 1 new KV slot by default; include_kv_write=False gives pure weights-only.
        r0 = roofline(vl, bw_gbs=240.0, prior_kv_tokens=0)
        self.assertEqual(r0["decode_kv_read_bytes"], 0)
        self.assertEqual(r0["decode_kv_write_bytes"], 147456)
        rw = roofline(vl, bw_gbs=240.0, prior_kv_tokens=0, include_kv_write=False)
        self.assertEqual(rw["decode_kv_write_bytes"], 0)
        self.assertEqual(rw["decode_total_bytes"], vl["token_active_weight_bytes"])

    def test_model_ir_presets_and_rejects_hybrid_or_moe(self):
        vl = model_from_config(PRESETS["qwen3_vl_4b"])
        self.assertEqual(vl["layers"], 36)
        self.assertEqual(vl["rope_theta"], 5000000.0)
        self.assertEqual(len(vl["layer_ops"]), 14)

        nested = model_from_config({
            "text_config": {**PRESETS["qwen3_vl_4b"], "rope_parameters": {"rope_theta": 10000000}},
            "quant": "fp4",
        })
        self.assertEqual(nested["rope_theta"], 10000000.0)

        # Must explicitly reject hybrid linear-attention / MoE configs instead of miscounting as uniform GQA.
        with self.assertRaises(ValueError):
            model_from_config({
                "text_config": {
                    **PRESETS["qwen3_vl_4b"],
                    "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
                }
            })
        with self.assertRaises(ValueError):
            model_from_config({**PRESETS["qwen3_vl_4b"], "num_experts": 256})

    def test_ocm_verifier_catches_overlap(self):
        ok = verify_ocm_layout(19456, double_buf=True, residual_bytes=4096, out_bytes=4096)
        self.assertTrue(ok["valid"])
        with self.assertRaises(ValueError):
            verify_ocm_layout(0x35000, double_buf=True, residual_bytes=4096, out_bytes=4096)
        with self.assertRaises(ValueError):
            verify_ocm_layout(100, double_buf=True)

    def test_schedule_progression_scope_and_measured_baselines(self):
        vl = model_from_config(PRESETS["qwen3_vl_4b"])
        rows = [analyze_schedule(vl, s) for s in CANDIDATE_SCHEDULES]
        self.assertEqual(rows[0]["calls_per_token_decode"], 1011)
        self.assertEqual(rows[1]["barrier_phases_40_round_wide"], 42)
        self.assertEqual(rows[0]["barrier_phases_40_round_wide"], 81)
        self.assertEqual(rows[2]["host_x_repack_bytes_per_decode_token"], 0)
        self.assertEqual(rows[0]["host_x_repack_bytes_per_decode_token"], 4249600)
        self.assertEqual(rows[-1]["calls_per_token_decode"], 1)

        s260k = model_from_config(PRESETS["stories260k"])
        with self.assertRaises(ValueError):
            analyze_schedule(s260k, CANDIDATE_SCHEDULES[0])

        root = Path(__file__).resolve().parents[1]
        base = {r["id"]: r for r in measured_baselines(root)}
        self.assertEqual(base["legacy_qwen3_4b_37call"]["linear_calls"], 24036)
        self.assertEqual(base["legacy_qwen3_4b_29call"]["linear_calls"], 14812)
        self.assertEqual(base["legacy_qwen3_4b_27call"]["non_linear_calls"], 15632)

    @unittest.skipUnless(
        importlib.util.find_spec("numpy")
        and importlib.util.find_spec("onnx")
        and importlib.util.find_spec("flatbuffers"),
        "requires numpy, onnx, flatbuffers",
    )
    def test_multi_input_zero_copy_matches_single_packed(self):
        from optional.check_multi_input import check
        rows = check(shapes=((5, 1, False), (5, 8, False), (8, 5, True), (19, 2, True)))
        self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
