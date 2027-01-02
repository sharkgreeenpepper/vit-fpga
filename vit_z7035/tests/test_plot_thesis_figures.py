"""Unit tests for vit_z7035/plot_thesis_figures.py."""
import tempfile
import unittest
from pathlib import Path

import plot_thesis_figures as ptf


class TestPlotThesisFigures(unittest.TestCase):
    def test_load_repo_json_sources(self):
        d50k = ptf.load_imagenet_50k()
        self.assertEqual(d50k["num_images"], 50000)
        self.assertAlmostEqual(d50k["modes"]["p2twin_int8_hw_sfu"]["top1_pct"], 72.076, places=2)

        b7 = ptf.load_b7_mean_breakdown()
        self.assertAlmostEqual(b7["unfused"]["t_e2e"], 1715.327, places=2)
        self.assertAlmostEqual(b7["fused"]["t_e2e"], 1302.301, places=2)

    def test_generate_all_9_figures_pdf_and_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res = ptf.generate_all_figures(out_dir=out_dir, formats=("pdf", "png"))
            self.assertEqual(len(res), 9)
            for stem, paths in res.items():
                self.assertEqual(len(paths), 2, f"Expected pdf+png for {stem}")
                for p in paths:
                    self.assertTrue(p.exists(), f"Missing generated file: {p}")
                    self.assertGreater(p.stat().st_size, 5000, f"File unexpectedly small: {p}")


if __name__ == "__main__":
    unittest.main()
