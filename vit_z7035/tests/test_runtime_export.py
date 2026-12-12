import os
import tempfile
import unittest
import numpy as np
from deit_tiny_quant import init_deit_tiny_weights
from export_vit_runtime import pack_deit_tiny_runtime


class RuntimeExportTests(unittest.TestCase):
    def test_pack_deit_tiny_layout(self):
        weights = init_deit_tiny_weights(2026)
        with tempfile.TemporaryDirectory() as tmp:
            bin_p = os.path.join(tmp, "weights.bin")
            hdr_p = os.path.join(tmp, "vit_model_layout.h")
            info = pack_deit_tiny_runtime(weights, bin_p, hdr_p)
            self.assertGreater(info["total_bytes"], 5_000_000)
            self.assertLess(info["total_bytes"], 7_000_000)
            self.assertTrue(os.path.exists(bin_p))
            self.assertTrue(os.path.exists(hdr_p))
            hdr_txt = open(hdr_p, encoding="utf-8").read()
            self.assertIn("VIT_BLOCK_OFFSETS[12]", hdr_txt)
            self.assertIn("VIT_OFF_HEAD_W_Q", hdr_txt)


if __name__ == "__main__":
    unittest.main()
