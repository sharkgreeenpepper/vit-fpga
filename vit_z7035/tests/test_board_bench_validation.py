"""Offline fault-injection and prerequisite regression tests for board_bench_vit_soc_v3.py."""
import os
import sys
import tempfile
import unittest
import zipfile
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MYPAPER_DIR = os.path.normpath(os.path.join(THIS_DIR, "..", "..", "mypaper"))
if MYPAPER_DIR not in sys.path:
    sys.path.insert(0, MYPAPER_DIR)

import board_bench_vit_soc_v3 as bb  # noqa: E402
import board_bench_vit_soc_v4 as bb4  # noqa: E402


def _make_sys_checks() -> str:
    return "\n".join([
        "RES type=ddr addr=0x2000000 exp=2807697972 got=2807697972",
        "RES type=ddr addr=0x4000000 exp=2707034676 got=2707034676",
        "RES type=ddr addr=0x10000000 exp=3042578996 got=3042578996",
        "RES type=illegal tag=mode1_k0 st=6",
        "RES type=illegal tag=mode2_n257 st=6",
    ])


def _gemm_line(tag: str, rep: int, fmode: int, m: int, k: int, n: int,
               st: int = 2, polls: int = 50, clo: int = 1000, chi: int = 0,
               load: int = 400, comp: int = 300, ovl: int = 200,
               ba: int = 100, bb_: int = 200, fe: int = 0) -> str:
    return (
        f"RES type=gemm tag={tag} rep={rep} fmode={fmode} m={m} k={k} n={n} "
        f"st={st} polls={polls} clo={clo} chi={chi} load={load} comp={comp} "
        f"ovl={ovl} ba={ba} bb={bb_} fe={fe}"
    )


def _sfu_line(tag: str, rep: int, smode: int, vec_len: int, num_rows: int,
              st: int = 2, polls: int = 40, tlo: int = 2000, thi: int = 0,
              els: int = -1, ccl: int = 1800) -> str:
    if els < 0:
        els = vec_len * num_rows
    return (
        f"RES type=sfu tag={tag} rep={rep} smode={smode} vec_len={vec_len} "
        f"num_rows={num_rows} st={st} polls={polls} tlo={tlo} thi={thi} "
        f"els={els} ccl={ccl}"
    )


class TestBoardBenchValidation(unittest.TestCase):
    def _build_jobs(self, tmpdir: str, repeats: int = 3):
        g0_gold = np.arange(16, dtype=np.int32).reshape(4, 4)
        g0_out = os.path.join(tmpdir, "g0.bin")
        g0_gold.tofile(g0_out)

        g1_gold = np.arange(16, dtype=np.uint16).reshape(4, 4)
        g1_out = os.path.join(tmpdir, "g1.bin")
        g1_gold.tofile(g1_out)

        g2_gold = np.arange(16, dtype=np.uint16).reshape(4, 4)
        g2_out = os.path.join(tmpdir, "g2.bin")
        g2_gold.tofile(g2_out)

        s0_gold = np.arange(12, dtype=np.uint16).reshape(3, 4)
        s0_out = os.path.join(tmpdir, "s0.bin")
        s0_gold.tofile(s0_out)

        gemm_jobs = [
            {"tag": "g_m0", "fmode": 0, "M": 4, "K": 4, "N": 4,
             "out_file": g0_out, "gold": g0_gold, "out_bytes": g0_gold.nbytes,
             "op_count": 1, "repeats": repeats},
            {"tag": "g_m1", "fmode": 1, "M": 4, "K": 4, "N": 4,
             "out_file": g1_out, "gold": g1_gold, "out_bytes": g1_gold.nbytes,
             "op_count": 1, "repeats": repeats},
            {"tag": "g_m2", "fmode": 2, "M": 4, "K": 4, "N": 4,
             "out_file": g2_out, "gold": g2_gold, "out_bytes": g2_gold.nbytes,
             "op_count": 1, "repeats": repeats},
        ]
        sfu_jobs = [
            {"tag": "s_m0", "smode": 0, "num_rows": 3, "vec_len": 4,
             "out_file": s0_out, "gold": s0_gold, "out_bytes": s0_gold.nbytes,
             "op_count": 1, "repeats": repeats},
        ]
        return gemm_jobs, sfu_jobs

    def test_valid_gemm_and_sfu_passes_and_preserves_raw_res(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemm_jobs, sfu_jobs = self._build_jobs(tmp, repeats=3)
            lines = [_make_sys_checks()]
            for rep in range(3):
                lines.append(_gemm_line("g_m0", rep, 0, 4, 4, 4, clo=1000 + rep * 10, fe=0))
                lines.append(_gemm_line("g_m1", rep, 1, 4, 4, 4, clo=1100 + rep * 10, fe=16))
                lines.append(_gemm_line("g_m2", rep, 2, 4, 4, 4, clo=1200 + rep * 10, fe=16))
                lines.append(_sfu_line("s_m0", rep, 0, 4, 3, tlo=2000 + rep * 20, els=12))
            res = bb.evaluate_bench_results(
                "\n".join(lines), gemm_jobs, sfu_jobs, freq_mhz=150.0, mode_all=False
            )
            self.assertEqual(len(res["gemm"]), 3)
            self.assertEqual(len(res["sfu"]), 1)
            self.assertAlmostEqual(res["gemm"][0]["cycles_mean"], 1010.0)
            self.assertAlmostEqual(res["sfu"][0]["total_cycles_mean"], 2020.0)
            self.assertIn("raw_res_rows", res)
            self.assertEqual(len(res["raw_res_rows"]), 5 + 12)

    def test_sfu_error_status_rejected_even_with_matching_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, sfu_jobs = self._build_jobs(tmp, repeats=1)
            out = _sfu_line("s_m0", 0, 0, 4, 3, st=6, els=12)
            with self.assertRaisesRegex(RuntimeError, "bad STATUS=0x6"):
                bb.evaluate_bench_results(
                    out, [], sfu_jobs, freq_mhz=150.0, mode_all=False, require_system_checks=False
                )

    def test_sfu_elem_count_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, sfu_jobs = self._build_jobs(tmp, repeats=1)
            out = _sfu_line("s_m0", 0, 0, 4, 3, st=2, els=0)
            with self.assertRaisesRegex(RuntimeError, "elems mismatch"):
                bb.evaluate_bench_results(
                    out, [], sfu_jobs, freq_mhz=150.0, mode_all=False, require_system_checks=False
                )

    def test_sfu_and_gemm_timeout_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemm_jobs, sfu_jobs = self._build_jobs(tmp, repeats=1)
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                bb.evaluate_bench_results(
                    _sfu_line("s_m0", 0, 0, 4, 3, st=1, polls=20000, els=12),
                    [], sfu_jobs, freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )
            with self.assertRaisesRegex(RuntimeError, "bad STATUS=0x1"):
                bb.evaluate_bench_results(
                    _sfu_line("s_m0", 0, 0, 4, 3, st=1, polls=50, els=12),
                    [], sfu_jobs, freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                bb.evaluate_bench_results(
                    _gemm_line("g_m0", 0, 0, 4, 4, 4, st=2, polls=20000, fe=0),
                    gemm_jobs[:1], [], freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )

    def test_early_repeat_failure_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemm_jobs, sfu_jobs = self._build_jobs(tmp, repeats=2)
            # Early SFU repeat fails with st=6 while last repeat succeeds
            sfu_out = "\n".join([
                _sfu_line("s_m0", 0, 0, 4, 3, st=6, els=12),
                _sfu_line("s_m0", 1, 0, 4, 3, st=2, els=12),
            ])
            with self.assertRaisesRegex(RuntimeError, "rep=0 bad STATUS=0x6"):
                bb.evaluate_bench_results(
                    sfu_out, [], sfu_jobs, freq_mhz=150.0, mode_all=False, require_system_checks=False
                )
            # Early GEMM repeat fails with st=6 while last repeat succeeds
            gemm_out = "\n".join([
                _gemm_line("g_m0", 0, 0, 4, 4, 4, st=6, fe=0),
                _gemm_line("g_m0", 1, 0, 4, 4, 4, st=2, fe=0),
            ])
            with self.assertRaisesRegex(RuntimeError, "rep=0 bad STATUS=0x6"):
                bb.evaluate_bench_results(
                    gemm_out, gemm_jobs[:1], [], freq_mhz=150.0, mode_all=False, require_system_checks=False
                )

    def test_repeat_count_missing_or_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemm_jobs, sfu_jobs = self._build_jobs(tmp, repeats=3)
            # Missing repeat
            with self.assertRaisesRegex(RuntimeError, "repeat count mismatch"):
                bb.evaluate_bench_results(
                    "\n".join([
                        _gemm_line("g_m0", 0, 0, 4, 4, 4),
                        _gemm_line("g_m0", 2, 0, 4, 4, 4),
                    ]),
                    gemm_jobs[:1], [], freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )
            # Duplicate repeat index
            with self.assertRaisesRegex(RuntimeError, "repeat index mismatch"):
                bb.evaluate_bench_results(
                    "\n".join([
                        _sfu_line("s_m0", 0, 0, 4, 3),
                        _sfu_line("s_m0", 0, 0, 4, 3),
                        _sfu_line("s_m0", 1, 0, 4, 3),
                    ]),
                    [], sfu_jobs, freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )

    def test_gemm_busy_bit_and_fused_elems_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemm_jobs, _ = self._build_jobs(tmp, repeats=1)
            # busy=1 alongside done=1 (st=0x3)
            with self.assertRaisesRegex(RuntimeError, "bad STATUS=0x3"):
                bb.evaluate_bench_results(
                    _gemm_line("g_m0", 0, 0, 4, 4, 4, st=3, fe=0),
                    gemm_jobs[:1], [], freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )
            # Mode 1 fused element mismatch
            with self.assertRaisesRegex(RuntimeError, "fuse_elems mismatch"):
                bb.evaluate_bench_results(
                    _gemm_line("g_m1", 0, 1, 4, 4, 4, st=2, fe=8),
                    [gemm_jobs[1]], [], freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )
            # Mode 2 fused element mismatch
            with self.assertRaisesRegex(RuntimeError, "fuse_elems mismatch"):
                bb.evaluate_bench_results(
                    _gemm_line("g_m2", 0, 2, 4, 4, 4, st=2, fe=0),
                    [gemm_jobs[2]], [], freq_mhz=150.0, mode_all=False, require_system_checks=False,
                )

    def test_tcl_boot_header_contains_fail_fast_guards(self):
        hdr = bb.tcl_boot_header("C:/fake/ps7_init.tcl", poll_limit=20000)
        self.assertIn("if {$poll >= 20000 || (($st & 0x7) != 0x2)}", hdr)
        self.assertIn("if {$fmode != 0 && $fe != ($m * $n)}", hdr)
        self.assertIn("if {$els != ($vec_len * $num_rows)}", hdr)
        self.assertIn('error "GEMM $tag rep=$rep failed:', hdr)
        self.assertIn('error "SFU $tag rep=$rep failed:', hdr)

    def test_prerequisites_missing_files_and_xsa_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = os.path.join(tmp, "build")
            sdir = os.path.join(tmp, "sim")
            os.makedirs(bdir)
            os.makedirs(sdir)

            # 1) Missing bitstream when skip_program=False
            with self.assertRaisesRegex(FileNotFoundError, "build_vit_soc_v3.tcl"):
                bb.check_prerequisites(mode_all=False, skip_program=False, build_dir=bdir, sim_dir=sdir)

            # 2) Missing ps7_init.tcl when skip_program=True
            with self.assertRaisesRegex(FileNotFoundError, "build_vit_soc_v3.tcl"):
                bb.check_prerequisites(mode_all=False, skip_program=True, build_dir=bdir, sim_dir=sdir)

            # 3) Auto-extraction from synthetic XSA
            xsa_path = os.path.join(bdir, "vit_soc_v3.xsa")
            with zipfile.ZipFile(xsa_path, "w") as zf:
                zf.writestr("ps7_init.tcl", "proc ps7_init {} {}\n")
            _, ps7_path = bb.check_prerequisites(
                mode_all=False, skip_program=True, build_dir=bdir, sim_dir=sdir
            )
            self.assertTrue(os.path.isfile(ps7_path))
            with open(ps7_path, "r", encoding="utf-8") as f:
                self.assertIn("proc ps7_init", f.read())

            # 4) Fallback copy from Vivado .gen directory when XSA and dst are absent
            os.remove(xsa_path)
            os.remove(ps7_path)
            gen_ps7 = os.path.join(bdir, bb.PS7_GEN_REL)
            os.makedirs(os.path.dirname(gen_ps7), exist_ok=True)
            with open(gen_ps7, "w", encoding="utf-8") as f:
                f.write("proc ps7_post_config {} {}\n")
            _, ps7_path = bb.check_prerequisites(
                mode_all=False, skip_program=True, build_dir=bdir, sim_dir=sdir
            )
            self.assertTrue(os.path.isfile(ps7_path))
            with open(ps7_path, "r", encoding="utf-8") as f:
                self.assertIn("proc ps7_post_config", f.read())

            # 5) Missing SFU hex files in mode_all=True
            with self.assertRaisesRegex(FileNotFoundError, r"sfu_fixed\.py --export-sfu-hex"):
                bb.check_prerequisites(
                    mode_all=True, skip_program=True, build_dir=bdir, sim_dir=sdir
                )

    def test_v4_boot_header_and_prerequisites(self):
        hdr = bb4.tcl_boot_header_v4("C:/fake/ps7_init.tcl", poll_limit=20000)
        # Holds PL in reset across ps7_init and issues post-config FPGA_RST_CTRL pulse
        self.assertIn("mwr -force 0xF8000240 0xF", hdr)
        self.assertIn("mwr -force 0xF8000900 0x0", hdr)
        self.assertIn("ps7_post_config", hdr)
        post_idx = hdr.index("ps7_post_config")
        self.assertIn("mwr -force 0xF8000240 0xF", hdr[post_idx:])
        self.assertIn("mwr -force 0xF8000240 0x0", hdr[post_idx:])
        self.assertIn('error "GEMM $tag rep=$rep failed:', hdr)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = os.path.join(tmp, "build_v4")
            os.makedirs(bdir)
            with self.assertRaisesRegex(FileNotFoundError, "build_vit_soc_v4.tcl"):
                bb4.check_prerequisites_v4(mode_all=False, skip_program=False, build_dir=bdir)
            xsa_path = os.path.join(bdir, "vit_soc_v4.xsa")
            with zipfile.ZipFile(xsa_path, "w") as zf:
                zf.writestr("ps7_init.tcl", "proc ps7_init {} {}\n")
            _, ps7_path = bb4.check_prerequisites_v4(
                mode_all=False, skip_program=True, build_dir=bdir
            )
            self.assertTrue(os.path.isfile(ps7_path))

    def test_v4_omits_v3_cost_model_fields_and_separates_replay_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            gold = np.arange(16, dtype=np.int32).reshape(4, 4)
            out_f = os.path.join(tmp, "deit_attn_qk_out.bin")
            gold.tofile(out_f)
            gemm_jobs = [{
                "tag": "deit_attn_qk", "fmode": 0, "M": 4, "K": 4, "N": 4,
                "out_file": out_f, "gold": gold, "out_bytes": gold.nbytes,
                "op_count": 1, "repeats": 1,
            }]
            out_txt = _gemm_line("deit_attn_qk", 0, 0, 4, 4, 4, clo=1234, fe=0)

            res_v3 = bb.evaluate_bench_results(
                out_txt, gemm_jobs, [], freq_mhz=150.0, mode_all=False, require_system_checks=False
            )
            for k in ("model_pred_cycles", "model_err_pct", "model_ar_tx", "model_aw_tx"):
                self.assertIn(k, res_v3["gemm"][0])

            res_v4 = bb4.evaluate_bench_results_v4(
                out_txt, gemm_jobs, [], freq_mhz=150.0, mode_all=False, require_system_checks=False,
                tm=64, tk=32, tn=128,
            )
            self.assertEqual(res_v4["design"], "vit_soc_v4")
            self.assertEqual(res_v4["tile_cfg"], {"tm": 64, "tk": 32, "tn": 128, "p": 128})
            self.assertIn("cost_model_note", res_v4)
            self.assertAlmostEqual(res_v4["gemm"][0]["cycles_mean"], 1234.0)
            for k in ("model_pred_cycles", "model_err_pct", "model_ar_tx", "model_aw_tx"):
                self.assertNotIn(k, res_v4["gemm"][0])

            # Replay log defaults to *_replay.json instead of overwriting original silicon results
            self.assertTrue(
                bb4.resolve_out_json_v4(True, "some.log", build_dir=tmp).endswith("board_bench_results_replay.json")
            )
            self.assertTrue(
                bb4.resolve_out_json_v4(False, "some.log", build_dir=tmp).endswith("board_smoke_results_replay.json")
            )
            self.assertTrue(
                bb4.resolve_out_json_v4(True, None, build_dir=tmp).endswith("board_bench_results.json")
            )
            custom = os.path.join(tmp, "custom.json")
            self.assertEqual(bb4.resolve_out_json_v4(True, "some.log", out_json=custom, build_dir=tmp), custom)


if __name__ == "__main__":
    unittest.main()
