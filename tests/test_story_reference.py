"""Self-contained tests for optional.story_reference (skipped cleanly if numpy/onnx unavailable)."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAS_DEPS = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("onnx") is not None


@unittest.skipUnless(HAS_DEPS, "optional numpy/onnx dependencies not installed")
class StoryReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import numpy as np
        from optional.export_story import build
        from optional import story_reference as sr

        cls.np = np
        cls.sr = sr
        rng = np.random.default_rng(2026)
        table = (rng.standard_normal((512, 64)) * 0.05).astype("<f4").tolist()
        blocks = []
        for _ in range(5):
            blocks.append(
                {
                    "a": [np.ones(64, dtype="<f4").tolist()],
                    "q": (rng.standard_normal((64, 64)) * 0.05).astype("<f4").tolist(),
                    "k": (rng.standard_normal((32, 64)) * 0.05).astype("<f4").tolist(),
                    "v": (rng.standard_normal((32, 64)) * 0.05).astype("<f4").tolist(),
                    "o": (rng.standard_normal((64, 64)) * 0.05).astype("<f4").tolist(),
                    "f": [np.ones(64, dtype="<f4").tolist()],
                    "gate": (rng.standard_normal((172, 64)) * 0.05).astype("<f4").tolist(),
                    "up": (rng.standard_normal((172, 64)) * 0.05).astype("<f4").tolist(),
                    "down": (rng.standard_normal((64, 172)) * 0.05).astype("<f4").tolist(),
                }
            )
        final = np.ones(64, dtype="<f4").tolist()
        cls.net = build((table, blocks, final), decode=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.onnx_path = Path(cls.tmp.name) / "decode8.onnx"
        cls.onnx_path.write_bytes(cls.net.SerializeToString())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_extract_and_match_onnx_reference(self) -> None:
        from onnx.reference import ReferenceEvaluator

        sr, np = self.sr, self.np
        model = sr.extract_model(self.onnx_path)
        ev = ReferenceEvaluator(self.net)
        cache = {f"past_{k}": np.zeros((7, 32), dtype="<f4") for k in sr.KV_NAMES}
        token = 1
        for pos in range(4):
            theta = np.repeat(pos / (10000.0 ** (np.arange(0, 8, 2) / 8)), 2)[None, None, :]
            mask = np.full((1, 8), -10000.0, dtype="<f4")
            mask[0, :pos] = 0.0
            mask[0, 7] = 0.0
            feed = {
                "X": model["embedding"][token : token + 1],
                "cos": np.cos(theta).astype("<f4"),
                "sin": np.sin(theta).astype("<f4"),
                "mask": mask,
                **cache,
            }
            onnx_out = ev.run(["logits"] + sr.KV_NAMES, feed)
            got = sr.run_step(model, model["embedding"][token], pos, cache, sr.project_fp32)
            self.assertLess(float(np.max(np.abs(got["logits"] - onnx_out[0][0]))), 1e-5)
            for idx, name in enumerate(sr.KV_NAMES, 1):
                self.assertLess(float(np.max(np.abs(got[name] - onnx_out[idx][0]))), 1e-5)
                cache[f"past_{name}"][pos] = got[name]
            token = got["pred"]

    def test_callback_contract_and_fuse_qkv_identity(self) -> None:
        sr = self.sr
        model = sr.extract_model(self.onnx_path)
        seen_unfused: list[tuple[int, int]] = []
        seen_fused: list[tuple[int, int]] = []

        def spy_unfused(x, w):
            seen_unfused.append((x.shape[0], w.shape[0]))
            return sr.project_bf16(x, w)

        def spy_fused(x, w):
            seen_fused.append((x.shape[0], w.shape[0]))
            return sr.project_bf16(x, w)

        r1 = sr.run_decode(model, steps=3, project=spy_unfused, fuse_qkv=False)
        r2 = sr.run_decode(model, steps=3, project=spy_fused, fuse_qkv=True)
        self.assertEqual(r1["tokens"], r2["tokens"])
        self.assertEqual(len(seen_unfused), 3 * (5 * 7 + 1))
        self.assertEqual(len(seen_fused), 3 * (5 * 5 + 1))
        # Layer 0..4 fused QKV is (64 -> 128)
        self.assertIn((64, 128), seen_fused)

    def test_bf16_round_to_nearest_even_and_shape_guards(self) -> None:
        sr, np = self.sr, self.np
        # Exact tie halfway between 1.0 (0x3f800000) and next BF16 (0x3f810000): 0x3f808000 -> rounds to even 0x3f800000
        # Halfway between odd 0x3f810000 and even 0x3f820000: 0x3f818000 -> rounds to even 0x3f820000
        vals = np.array([0x3F808000, 0x3F818000], dtype="<u4").view("<f4")
        got = sr.round_bf16_to_fp32(vals).view("<u4")
        self.assertEqual(got.tolist(), [0x3F800000, 0x3F820000])
        with self.assertRaises(ValueError):
            sr.project_fp32(np.zeros((1, 4), dtype="<f4"), np.zeros((2, 4), dtype="<f4"))
        with self.assertRaises(ValueError):
            sr.project_bf16(np.zeros((4,), dtype="<f4"), np.zeros((2, 5), dtype="<f4"))


if __name__ == "__main__":
    unittest.main()
