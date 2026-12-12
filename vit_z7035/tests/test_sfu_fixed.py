import unittest
import numpy as np

from deit_tiny_quant import (
    forward_deit_tiny,
    gelu_fp32,
    init_deit_tiny_weights,
    layernorm_fp32,
    softmax_fp32,
    sqnr_db,
)
from sfu_fixed import (
    float_to_q78,
    q78_to_float,
    sfu_gelu_q78,
    sfu_layernorm_q78,
    sfu_softmax_q78_to_uq015,
    uq015_to_float,
)


class SfuFixedTests(unittest.TestCase):
    def test_gelu_q78_accuracy_and_edges(self):
        rng = np.random.default_rng(101)
        x = rng.normal(0.0, 2.5, (197, 768)).astype(np.float32)
        ref = gelu_fp32(x)
        hw = q78_to_float(sfu_gelu_q78(float_to_q78(x)))
        self.assertGreater(sqnr_db(ref, hw), 45.0)

        # Edge cases: extreme negative, zero, extreme positive
        edges = np.array([[-32768, -1025, -1024, -1, 0, 1, 1024, 32767]], dtype=np.int16)
        out = sfu_gelu_q78(edges)
        self.assertEqual(int(out[0, 0]), 0)
        self.assertEqual(int(out[0, 4]), 0)
        self.assertEqual(int(out[0, 7]), 32767)

    def test_softmax_q78_prime_197_and_single(self):
        rng = np.random.default_rng(202)
        scores = rng.normal(-2.0, 4.0, (16, 197)).astype(np.float32)
        ref = softmax_fp32(scores, axis=-1)
        hw_u16 = sfu_softmax_q78_to_uq015(float_to_q78(scores))
        hw = uq015_to_float(hw_u16)
        self.assertGreater(sqnr_db(ref, hw), 50.0)
        self.assertTrue(np.all(hw_u16 <= 32768))
        # Row sum close to 1.0
        row_sums = np.sum(hw, axis=-1)
        self.assertTrue(np.all(np.abs(row_sums - 1.0) < 0.01))

        # L=1 edge case
        single = np.array([[-12345]], dtype=np.int16)
        self.assertEqual(int(sfu_softmax_q78_to_uq015(single)[0, 0]), 32768)

    def test_layernorm_q78_accuracy_and_constant_row(self):
        rng = np.random.default_rng(303)
        x = rng.normal(1.5, 3.0, (32, 192)).astype(np.float32)
        gamma = rng.uniform(0.5, 2.0, (192,)).astype(np.float32)
        beta = rng.uniform(-1.0, 1.0, (192,)).astype(np.float32)
        ref = layernorm_fp32(x, gamma, beta)
        hw = q78_to_float(sfu_layernorm_q78(float_to_q78(x), float_to_q78(gamma), float_to_q78(beta)))
        self.assertGreater(sqnr_db(ref, hw), 42.0)

        # Constant row (var=0) should safely produce beta without division-by-zero
        const_x = np.full((2, 192), 1234, dtype=np.int16)
        g_q = np.full((192,), 256, dtype=np.int16)
        b_q = np.full((192,), -321, dtype=np.int16)
        const_out = sfu_layernorm_q78(const_x, g_q, b_q)
        self.assertTrue(np.all(const_out == -321))

        # D=1 edge case with negative input
        d1_out = sfu_layernorm_q78(np.array([[-512]], dtype=np.int16), np.array([256], dtype=np.int16), np.array([100], dtype=np.int16))
        self.assertEqual(int(d1_out[0, 0]), 100)

    def test_full_12_layer_twin_int8_hw_sfu(self):
        weights = init_deit_tiny_weights(2026)
        rng = np.random.default_rng(9)
        img = rng.normal(0.0, 1.0, (196, 768)).astype(np.float32)
        logits_fp, _ = forward_deit_tiny(img, weights, mode="fp32")
        logits_hw, st = forward_deit_tiny(img, weights, mode="twin_int8_hw_sfu")
        self.assertGreater(sqnr_db(logits_fp, logits_hw), 20.0)
        self.assertGreater(st["layernorm_sqnr_mean"], 40.0)
        self.assertGreater(st["softmax_sqnr_mean"], 35.0)
        self.assertGreater(st["gelu_sqnr_mean"], 35.0)


if __name__ == "__main__":
    unittest.main()
