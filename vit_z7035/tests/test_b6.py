"""B6 的独立参考、计数器校验和板测回读。"""
import json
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


def _make_hwh(gemm_hz=175_000_000, sfu_hz=175_000_000):
    return (
        "<EDKSYSTEM><MODULES>"
        f'<MODULE INSTANCE="gemm_0"><PORTS><PORT NAME="aclk" CLKFREQUENCY="{gemm_hz}"/></PORTS></MODULE>'
        f'<MODULE INSTANCE="sfu_0"><PORTS><PORT NAME="aclk" CLKFREQUENCY="{sfu_hz}"/></PORTS></MODULE>'
        "</MODULES></EDKSYSTEM>"
    )


def _make_smoke_log(finished=True, afi_levels=(0, 0, 0), drop_afi=None, dup_afi=False):
    lines = [
        f"B6_AFI addr={addr} level={lvl}"
        for addr, lvl in zip(bench.AFI_ADDRS, afi_levels)
        if addr != drop_afi
    ]
    if dup_afi:
        lines.append(f"B6_AFI addr={bench.AFI_ADDRS[0]} level=0")
    lines += [
        "B6_BUILD mhz=175 sha256=deadbeef",
        "RES type=ddr addr=0x2000000 exp=2807697972 got=2807697972",
        "RES type=ddr addr=0x4000000 exp=2707034676 got=2707034676",
        "RES type=ddr addr=0x10000000 exp=3042578996 got=3042578996",
        "RES type=illegal tag=mode1_k0 st=6",
        "RES type=illegal tag=mode2_n257 st=6",
        "RES type=xadc tag=idle raw_temp=39000 raw_vccint=21800 raw_vccaux=39200 raw_vccbram=21800",
        "RES type=gemm tag=smoke_17x33x131 rep=0 fmode=0 m=17 k=33 n=131 st=2 polls=10 "
        "clo=5098 chi=0 load=1791 comp=3000 ovl=500 ba=561 bb=4323 fe=0 service=0 blocked=0 overlap=0 wall=5132",
        "RES type=xadc tag=load raw_temp=39100 raw_vccint=21810 raw_vccaux=39200 raw_vccbram=21800",
    ]
    if finished:
        lines.append("B6_FINISHED")
    return "\n".join(lines) + "\n"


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
                zf.writestr("vit_soc_v5.hwh", _make_hwh(175_000_000, 175_000_000))
            self.assertEqual(bench.identify_build(root)[0], 175)
            # Only fabric_mhz.txt mismatches XSA HWH clock
            (root / "fabric_mhz.txt").write_text("150")
            with self.assertRaises(RuntimeError):
                bench.identify_build(root)
            (root / "fabric_mhz.txt").write_text("175")
            # Port clock disagreement inside HWH
            with zipfile.ZipFile(root / "vit_soc_v5.xsa", "w") as zf:
                zf.writestr("wrapper.bit", b"test")
                zf.writestr("ps7_init.tcl", b"init")
                zf.writestr("vit_soc_v5.hwh", _make_hwh(175_000_000, 150_000_000))
            with self.assertRaises(RuntimeError):
                bench.identify_build(root)
            # Bitstream mismatch
            with zipfile.ZipFile(root / "vit_soc_v5.xsa", "w") as zf:
                zf.writestr("wrapper.bit", b"test")
                zf.writestr("ps7_init.tcl", b"init")
                zf.writestr("vit_soc_v5.hwh", _make_hwh(175_000_000, 175_000_000))
            (root / "vit_soc_v5.bit").write_bytes(b"different")
            with self.assertRaises(RuntimeError):
                bench.identify_build(root)

    def test_session_log_validation(self):
        bench.validate_session_log(_make_smoke_log())
        for label, bad_log in [
            ("missing_finished", _make_smoke_log(finished=False)),
            ("missing_afi", _make_smoke_log(drop_afi=bench.AFI_ADDRS[1])),
            ("dup_afi", _make_smoke_log(dup_afi=True)),
            ("nonzero_afi", _make_smoke_log(afi_levels=(0, 2, 0))),
        ]:
            with self.subTest(label=label), self.assertRaises(RuntimeError):
                bench.validate_session_log(bad_log)
            with self.subTest(label=label + "_eval"), self.assertRaises(RuntimeError):
                bench.evaluate(bad_log, [], [], 175, 0, False)

    def test_replay_isolated_from_build_and_rejects_bad_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "archive_a"
            dir_b = Path(tmp) / "build_b"
            dir_a.mkdir()
            data_b = dir_b / "board_smoke_data"
            data_b.mkdir(parents=True)
            jobs_b, _, _ = bench.build_jobs(False, 1, data_b, False)
            gold_bytes = jobs_b[0]["gold"].tobytes()
            padded = gold_bytes + bytes((-len(gold_bytes)) % 4)
            (data_b / "smoke_17x33x131_out.bin").write_bytes(padded)

            log_a = dir_a / "board_smoke.log"
            log_a.write_text(_make_smoke_log(), encoding="utf8")

            with patch.object(bench, "BUILD", dir_b):
                # 1) Missing snapshot dir under archive_a must NOT borrow build_b's snapshot
                with patch.object(sys, "argv", ["bench", "--smoke-only", "--replay-log", str(log_a)]):
                    with self.assertRaises(FileNotFoundError):
                        bench.main()

                # 2) Corrupted snapshot under archive_a must NOT borrow build_b's valid file
                data_a = dir_a / "board_smoke_data"
                data_a.mkdir()
                (data_a / "smoke_17x33x131_out.bin").write_bytes(bytes(len(padded)))
                with patch.object(sys, "argv", ["bench", "--smoke-only", "--replay-log", str(log_a)]):
                    with self.assertRaises(RuntimeError):
                        bench.main()

                # 3) Truncated log and nonzero AFI queue rejected with no output JSON
                (data_a / "smoke_17x33x131_out.bin").write_bytes(padded)
                for bad_log in (_make_smoke_log(finished=False), _make_smoke_log(afi_levels=(0, 2, 0))):
                    log_a.write_text(bad_log, encoding="utf8")
                    with patch.object(sys, "argv", ["bench", "--smoke-only", "--replay-log", str(log_a)]):
                        with self.assertRaises(RuntimeError):
                            bench.main()
                    self.assertFalse((dir_a / "board_smoke_replay_results.json").exists())

                # 4) Valid archive_a log + snapshot succeeds and writes into archive_a only
                log_a.write_text(_make_smoke_log(), encoding="utf8")
                with patch.object(sys, "argv", ["bench", "--smoke-only", "--replay-log", str(log_a)]):
                    bench.main()
                out_a = dir_a / "board_smoke_replay_results.json"
                self.assertTrue(out_a.is_file())
                self.assertFalse((dir_b / "board_smoke_replay_results.json").exists())
                res = json.loads(out_a.read_text(encoding="utf8"))
                self.assertTrue(res["replay"])
                self.assertEqual(res["bit_sha256"], "deadbeef")

    def test_smoke_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs, sfus, calls = bench.build_jobs(False, 3, Path(tmp), False)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(sfus, [])
            self.assertIn("17 33 131 64 32 128", calls[0])
            self.assertEqual(jobs[0]["gold"].shape, (17, 131))
            self.assertEqual(jobs[0]["repeats"], 1)
