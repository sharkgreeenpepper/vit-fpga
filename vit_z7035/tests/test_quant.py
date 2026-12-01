import unittest
import numpy as np
from deit_tiny_quant import (
    forward_deit_tiny,
    init_deit_tiny_weights,
    quant_sym_int8,
    quant_twin_gelu_dequant,
    quant_twin_softmax_dequant,
    softmax_fp32,
    gelu_fp32,
    sqnr_db,
)


class QuantTests(unittest.TestCase):
    def test_twin_uniform_advantage_on_softmax_and_gelu(self):
        rng = np.random.default_rng(123)
        # Long-tail softmax distribution (typical ViT attention map)
        raw = rng.normal(0.0, 3.0, (197, 197)).astype(np.float32)
        probs = softmax_fp32(raw, axis=-1)
        qp, sp = quant_sym_int8(probs)
        uni_probs = qp.astype(np.float32) * float(sp)
        twin_probs, _ = quant_twin_softmax_dequant(probs)
        self.assertGreater(sqnr_db(probs, twin_probs), sqnr_db(probs, uni_probs))

        # Asymmetric GELU distribution (bounded negative tail [-0.17, 0] + large positive)
        x = rng.normal(0.2, 2.5, (197, 768)).astype(np.float32)
        g = gelu_fp32(x)
        qg, sg = quant_sym_int8(g)
        uni_g = qg.astype(np.float32) * float(sg)
        twin_g = quant_twin_gelu_dequant(g)
        self.assertGreater(sqnr_db(g, twin_g), sqnr_db(g, uni_g))

    def test_full_12_layer_deit_tiny_int8_equivalence(self):
        weights = init_deit_tiny_weights(2026)
        rng = np.random.default_rng(9)
        img = rng.normal(0.0, 1.0, (196, 768)).astype(np.float32)
        logits_fp, _ = forward_deit_tiny(img, weights, mode="fp32")
        logits_twin, st = forward_deit_tiny(img, weights, mode="twin_int8", capture_b0_qk=True)
        self.assertEqual(logits_fp.shape, (1, 1000))
        self.assertEqual(logits_twin.shape, (1, 1000))
        self.assertEqual(st["captured"]["qa"].shape, (197, 64))
        self.assertEqual(st["captured"]["qb"].shape, (64, 197))
        self.assertEqual(st["captured"]["qc"].shape, (197, 197))
        self.assertGreater(sqnr_db(logits_fp, logits_twin), 20.0)


if __name__ == "__main__":
    unittest.main()
