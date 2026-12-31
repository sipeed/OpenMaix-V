"""Unit tests for Stage 3 hardware-loop full-matrix multi-input zero-copy graphs (optional/loop_proj.py)."""
import importlib.util
import unittest

HAS_DEPS = bool(
    importlib.util.find_spec("numpy")
    and importlib.util.find_spec("onnx")
    and importlib.util.find_spec("flatbuffers")
)


@unittest.skipUnless(HAS_DEPS, "requires numpy, onnx, flatbuffers")
class LoopProjTests(unittest.TestCase):
    def test_loop_matches_flat_on_standard_shapes(self):
        from optional.loop_proj import build, simulate_loop
        from optional.shared_x import build as build_flat
        from optional.device_sim import plan, evaluate
        from optional.check_double_buf import sample_input
        from optional.check_multi_input import split_inputs

        for idx, (passes, tiles, res) in enumerate(((5, 1, False), (5, 2, False), (5, 8, False), (8, 5, True))):
            flat_img = build_flat(passes, tiles, res, double_buf=False)
            loop_img = build(passes, tiles, res)
            raw = sample_input(passes, tiles, res, 410000 + idx)
            tensors = split_inputs(raw, passes, tiles, res)
            self.assertEqual(simulate_loop(loop_img, tensors), evaluate(plan(flat_img), raw))

    def test_qkv_full_matrix_all_12_tiles_exact(self):
        from optional.loop_proj import build, simulate_loop, UNIT_W, TILE_OUT
        from optional.shared_x import build as build_flat
        from optional.device_sim import plan, evaluate
        from optional.check_double_buf import sample_input
        from optional.check_multi_input import split_inputs

        passes, tiles = 5, 12
        loop_img = build(passes, tiles, False)
        self.assertLess(len(loop_img), 32768)
        raw = sample_input(passes, tiles, False, 420000)
        tensors = split_inputs(raw, passes, tiles, False)
        y_loop = simulate_loop(loop_img, tensors)
        flat1 = plan(build_flat(passes, 1, False, double_buf=False))
        for t in range(tiles):
            w_slice = bytearray()
            for c in range(4):
                c_base = (c * tiles + t) * passes * UNIT_W
                w_slice.extend(tensors["W"][c_base : c_base + passes * UNIT_W])
            y_ref = evaluate(flat1, tensors["X"] + bytes(w_slice))
            for c in range(4):
                got = y_loop[(c * tiles + t) * TILE_OUT : (c * tiles + t + 1) * TILE_OUT]
                self.assertEqual(got, y_ref[c * TILE_OUT : (c + 1) * TILE_OUT])

    def test_shared_gpr_collision_detected(self):
        """Ensure simulate_loop rejects programs where Lane 0 and Lane 1 write the same GPR."""
        from optional import loop_proj
        from optional.check_double_buf import sample_input
        from optional.check_multi_input import split_inputs

        # Temporarily force lane 1 counter onto r13 (same as lane 0) and confirm collision check triggers.
        orig = loop_proj._LANE1_CNT_REG
        try:
            loop_proj._LANE1_CNT_REG = 13
            bad_img = loop_proj.build(5, 2, False)
        finally:
            loop_proj._LANE1_CNT_REG = orig
        tensors = split_inputs(sample_input(5, 2, False, 430000), 5, 2, False)
        with self.assertRaisesRegex(ValueError, "cross-lane GPR write collision"):
            loop_proj.simulate_loop(bad_img, tensors)


if __name__ == "__main__":
    unittest.main()
