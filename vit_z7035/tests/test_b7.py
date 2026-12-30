"""B7 主机回归，不调用 XSDB。"""
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from arm_reference import activation, q78, requant
from train_calibration import independent_subset, UnlabeledImages

VIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIT.parent / "mypaper"))
import board_e2e_arm_bench as bench


class B7Tests(unittest.TestCase):
    def test_independent_images(self):
        with TemporaryDirectory() as tmp:
            train = Path(tmp) / "train"
            train.mkdir()
            val = Path(tmp) / "1.png"
            Image.new("RGB", (3, 3), "red").save(val)
            a = train / "a.png"
            Image.new("RGB", (3, 3), "blue").save(a)
            chosen, info = independent_subset(train, 1, [val])
            self.assertEqual(info["validation_count"], 1)
            self.assertEqual(info["entries"][0]["relpath"], "a.png")
            self.assertEqual(UnlabeledImages(chosen, lambda im: im.size)[0], ((3, 3), -1))
            with self.assertRaises(ValueError):
                independent_subset(train, 2, [val])
            b = train / "b.png"
            b.write_bytes(a.read_bytes())
            with self.assertRaisesRegex(ValueError, "重复"):
                independent_subset(train, 2, [val])
            Image.new("RGB", (3, 3), "red").save(b, compress_level=0)
            self.assertNotEqual(b.read_bytes(), val.read_bytes())
            with self.assertRaisesRegex(ValueError, "重叠"):
                independent_subset(train, 2, [val])
            b.write_bytes(val.read_bytes())
            with self.assertRaisesRegex(ValueError, "重叠"):
                independent_subset(train, 2, [val])

    def test_manifest(self):
        train = json.loads((VIT / "p2_calib_train128_manifest.json").read_text())
        val = json.loads((VIT / "p2_calib_128_manifest.json").read_text())
        self.assertEqual(train["p2_shifts"], val["p2_shifts"])
        self.assertEqual([int(min(scores, key=scores.get)) for scores in train["mse_by_k"]],
                         train["p2_shifts"])
        self.assertEqual(train["validation_count"], 50000)
        self.assertEqual(train["overlap_sha256"], 0)
        self.assertEqual(train["overlap_rgb_sha256"], 0)
        self.assertEqual(len(train["entries"]), 128)
        for field in ("sha256", "rgb_sha256", "relpath"):
            self.assertEqual(len({e[field] for e in train["entries"]}), 128)
        for e in train["entries"]:
            self.assertRegex(e["relpath"], r"^n[0-9]{8}_[0-9]+\.JPEG$")

    def test_requant_rounding(self):
        x = np.array([-100000, -1, 1, 100000], np.float32)
        np.testing.assert_array_equal(q78(x/512), [-32768, -1, 1, 32767])
        np.testing.assert_array_equal(requant(x, 1/512), [-32768, 0, 1, 32767])
        np.testing.assert_array_equal(activation(np.array([-127, -0.5, 0.5, 127], np.float32))[0],
                                      [-127, -1, 1, 127])
        with self.assertRaises(ValueError):
            requant(x, 0)

    def test_xsdb_sequence(self):
        tcl = bench.session(Path("ps7_init.tcl"), 3, *map(Path, ["w", "p", "elf", "out"]))
        self.assertLess(tcl.index("HP FIFO not empty"), tcl.index("dow -data {w} 0x02000000"))
        for addr in bench.b6.AFI_ADDRS:
            self.assertIn(addr, tcl)
        self.assertIn("0x08001000 6144", tcl)
        self.assertIn("$count != 6", tcl)

    def test_mailbox(self):
        raw = bytearray(4 * bench.SLOT)
        ref = np.arange(1000, dtype="<f4")
        for i in range(4):
            pos = i*bench.SLOT
            # 两份 B7 实板归档中的固定工作量，周期允许逐轮变化。
            nbytes, elems = (39_419_268, 945_600) if i % 2 else (37_785_732, 4_158_276)
            bench.STATS.pack_into(raw, pos, 1+i, nbytes, 3+i, elems, 10+i, 1, 2, 3+i, 4,
                                  122, 25 if i % 2 else 73, 999, 999)
            raw[pos+88:pos+4088] = ref.tobytes()
            struct.pack_into("<II", raw, pos+4088, i, i%2)

        def parse(data):
            return bench.evaluate(data, 2, 1000, ref, (ref, ref))

        result = parse(raw)
        self.assertEqual(result["mean_ms"]["fused"]["t_e2e"], 12)
        self.assertEqual(result["runs"][0]["vs_fp32"]["sqnr_db"], "inf")
        with self.assertRaises(ValueError):
            parse(raw[:-4])
        for i in range(4):
            for offset, field in ((8, "gemm_bytes"), (24, "sfu_elems")):
                broken = raw.copy()
                struct.pack_into("<Q", broken, i*bench.SLOT + offset, 1)
                with self.subTest(slot=i, offset=offset), self.assertRaisesRegex(ValueError, field):
                    parse(broken)
        for offset in (32, 72, 76, 80, 84, 88, 4088, 4092):
            broken = raw.copy()
            broken[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                parse(broken)
        with self.assertRaises(ValueError):
            bench.compare(ref, ref * np.nan)
