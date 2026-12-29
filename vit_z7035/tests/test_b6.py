"""B6 的独立参考、计数器校验和板测回读。"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from gen_b6_vectors import online_softmax
from sfu_fixed import sfu_softmax_row_q78_to_uq015

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mypaper"))
import board_bench_vit_soc_v5 as bench


class B6Tests(unittest.TestCase):
    def test_online_is_a_separate_ablation(self):
        flat = np.full(256, -32768, dtype=np.int16)
        np.testing.assert_array_equal(online_softmax(flat), np.full(256, 128))
        row = np.arange(197) * 5 - 700
        self.assertTrue(np.any(online_softmax(row) != sfu_softmax_row_q78_to_uq015(row)))

    def test_stages(self):
        valid = dict(fmode="2", chi="0", clo="80", service="50", blocked="3", overlap="40", wall="95")
        bench.validate_stages(valid)
        for key, value in [("service", "0"), ("blocked", "-1"), ("blocked", "50"),
                           ("overlap", "51"), ("overlap", "10"), ("wall", "79"),
                           ("fmode", "1"), ("chi", "1"), ("wall", "NA")]:
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                bench.validate_stages({**valid, key: value})
        for key in bench.STAGES:
            with self.assertRaises(RuntimeError):
                bench.validate_stages({k: v for k, v in valid.items() if k != key})

    def test_boot_and_per_repeat_capture(self):
        script = bench.boot_header("ps7_init.tcl")
        for offset in (0x50, 0x54, 0x58, 0x5c):
            self.assertIn(f"[mrd_u32 {0x43c00000+offset}]", script)
        self.assertEqual(script.count('set dst "$out_file.$rep"'), 2)
        self.assertIn("0xF8000240 0xF", script)
        self.assertIn("0xF800800C 0xF800900C 0xF800A00C", script)
        self.assertIn("if {$level != 0} {error", script)

    def test_isolation_must_finish_before_programming(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "BUILD", Path(tmp)), \
                patch.object(bench.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "APU not available"
            run.return_value.stderr = ""
            with self.assertRaises(RuntimeError):
                bench.isolate_before_programming()
            run.return_value.stdout = "B6_ISOLATED"
            bench.isolate_before_programming()
            script = (Path(tmp) / "isolate.tcl").read_text()
            self.assertLess(script.index("rst -system"), script.index("0xF8000240 0xF"))
            self.assertLess(script.index("0xF8000900 0x0"), script.index("B6_ISOLATED"))

    def test_odd_length_and_bad_earlier_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "out.bin"
            first = Path(str(dst) + ".0")
            gold = np.array([0, 32768, 65535], dtype=np.uint16)
            job = dict(tag="odd", out_file=str(dst), gold=gold, repeats=2, out_bytes=6)
            dst.write_bytes(gold.tobytes() + b"xx")
            first.write_bytes(gold.tobytes() + b"yy")
            bench.check_snapshots(job)
            for bad in (bytes(8), gold.tobytes(), bytes(12)):
                first.write_bytes(bad)
                with self.assertRaises(RuntimeError):
                    bench.check_snapshots(job)

    def test_mixed_build_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fabric_mhz.txt").write_text("175")
            (root / "vit_soc_v5.bit").write_bytes(b"test")
            (root / "ps7_init.tcl").write_bytes(b"init")
            with zipfile.ZipFile(root / "vit_soc_v5.xsa", "w") as zf:
                zf.writestr("wrapper.bit", b"test")
                zf.writestr("ps7_init.tcl", b"init")
            self.assertEqual(bench.identify_build(root)[0], 175)
            (root / "vit_soc_v5.bit").write_bytes(b"different")
            with self.assertRaises(RuntimeError):
                bench.identify_build(root)

    def test_smoke_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs, sfus, calls = bench.build_jobs(False, 3, Path(tmp), False)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(sfus, [])
            self.assertIn("17 33 131 64 32 128", calls[0])
            self.assertEqual(jobs[0]["gold"].shape, (17, 131))
            self.assertEqual(jobs[0]["repeats"], 1)
