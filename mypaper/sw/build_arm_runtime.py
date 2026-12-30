"""独立编译 Cortex-A9 ELF，不依赖 Vitis BSP。"""
from pathlib import Path
import shutil
import subprocess

SW = Path(__file__).resolve().parent
BUILD = SW.parent / "build" / "b7"


def build():
    gcc = shutil.which("arm-none-eabi-gcc")
    if not gcc:
        root = Path("C:/Program Files (x86)/Arm GNU Toolchain arm-none-eabi")
        gcc = next(root.glob("*/bin/arm-none-eabi-gcc.exe"), None)
    if not gcc:
        raise FileNotFoundError("请安装 Arm GNU Toolchain 并将 bin 加入 PATH")
    BUILD.mkdir(parents=True, exist_ok=True)
    elf = BUILD / "vit_deit_e2e.elf"
    subprocess.run([gcc, "--version"], check=True)
    subprocess.run([gcc, "-mcpu=cortex-a9", "-mfpu=neon-vfpv3", "-mfloat-abi=hard",
                    "-O2", "-ftree-vectorize", "-fno-strict-aliasing", "-marm",
                    "-Wall", "-Wextra", "-Werror", "-nostartfiles", "-Tarm.ld",
                    "arm_start.S", "arm_main.c", "vit_deit_runtime.c", "-lm", "-lc",
                    "-o", elf], cwd=SW, check=True)
    print(elf)
    return elf


if __name__ == "__main__":
    build()
