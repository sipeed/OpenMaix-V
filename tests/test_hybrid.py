"""Unit tests for Qwen3.5-35B-A3B hybrid MoE projection & Roofline accounting."""
import unittest
from tools.graph_ir import PRESETS, model_from_config, roofline, supports_4b_schedules


class HybridIRTests(unittest.TestCase):
    def test_mixed_a3b(self):
        m = model_from_config({"text_config": PRESETS["qwen35_35b_a3b"]})
        self.assertEqual(m["token_active_params"], 2945269760)
        self.assertEqual(m["token_active_weight_bytes"], 1656714240)
        self.assertEqual(m["rope_theta"], 1e7)
        self.assertEqual(m["full_attention_layers"], 10)
        self.assertFalse(supports_4b_schedules(m))

        r = roofline(m, bw_gbs=273.0, compute_tflops=18.7, prior_kv_tokens=256, prefill_block=256, union=256)
        self.assertEqual(r["decode_total_bytes"], 1787806720)
        self.assertEqual(r["prefill_counted_bytes"], 19340948480)
        self.assertEqual(r["prefill_ceiling_tok_s"], 3613.5)
        self.assertAlmostEqual(r["decode_ceiling_tok_s"], 152.7, delta=0.05)

        for ops in m["layer_ops_by_type"].values():
            seen = {"h_in", "kv_in", "state_in", "conv_in"}
            for op in ops:
                self.assertTrue(set(op["in"]) <= seen)
                self.assertFalse(set(op["out"]) & seen)
                seen.update(op["out"])
            self.assertIn("h_out", seen)

    def test_limits_and_non_4b_rejection(self):
        m = model_from_config(PRESETS["qwen35_35b_a3b"])
        for kwargs in (
            dict(prefill_block=1, union=9),
            dict(union=7),
            dict(bw_gbs=0),
            dict(compute_tflops=float("nan")),
        ):
            with self.assertRaises(ValueError):
                roofline(m, **kwargs)
        self.assertFalse(supports_4b_schedules(model_from_config(PRESETS["stories260k"])))
        self.assertTrue(supports_4b_schedules(model_from_config(PRESETS["qwen3_vl_4b"])))
        with self.assertRaises(ValueError):
            model_from_config(dict(PRESETS["qwen35_35b_a3b"], layer_types=[]))


if __name__ == "__main__":
    unittest.main()
