import os
import re
import shutil
import subprocess
import tempfile
import unittest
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

    def test_c_runtime_dispatch_and_stack_usage(self):
        gcc = shutil.which("gcc")
        if not gcc:
            fallback = r"C:\AMDDesignTools\2025.2\tps\mingw\10.0.0\win64.o\nt\bin\gcc.exe"
            if os.path.exists(fallback):
                gcc = fallback
        if not gcc:
            self.skipTest("No host gcc found for C dispatch regression test")

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        sw_dir = os.path.join(repo_root, "mypaper", "sw")
        runtime_c = os.path.join(sw_dir, "vit_deit_runtime.c")
        test_c = os.path.join(sw_dir, "test_vit_deit_dispatch.c")

        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "test_vit_deit_dispatch.exe")
            obj = os.path.join(tmp, "vit_deit_runtime.o")
            su = os.path.join(tmp, "vit_deit_runtime.su")

            subprocess.run(
                [
                    gcc,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DVIT_SYNTAX_CHECK",
                    "-fstack-usage",
                    "-I",
                    sw_dir,
                    "-c",
                    runtime_c,
                    "-o",
                    obj,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    gcc,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DVIT_SYNTAX_CHECK",
                    "-I",
                    sw_dir,
                    obj,
                    test_c,
                    "-lm",
                    "-o",
                    exe,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            run_res = subprocess.run([exe], check=True, capture_output=True, text=True)
            self.assertIn("gemm_calls=122", run_res.stdout)
            self.assertIn("sfu_calls=73", run_res.stdout)

            with open(su, encoding="utf-8") as f:
                su_text = f.read()
            m = re.search(r"vit_deit_tiny_infer\s+(\d+)\s+", su_text)
            self.assertIsNotNone(m, f"vit_deit_tiny_infer missing from stack usage:\n{su_text}")
            stack_bytes = int(m.group(1))
            self.assertLess(stack_bytes, 4096, f"Stack usage too large: {stack_bytes} bytes")


if __name__ == "__main__":
    unittest.main()
