"""为 B6 向量核生成边界和反压测试数据。在线消融使用独立的逐元素递推。"""
import argparse
from pathlib import Path

import numpy as np

from sfu_fixed import (EXP2_NEG_LUT, LN2_INV_Q18, sfu_layernorm_q78,
                       sfu_softmax_q78_to_uq015)


def online_softmax(row):
    def exp_q16(distance):
        z = (distance * LN2_INV_Q18) >> 18
        return EXP2_NEG_LUT[z & 255] >> (z >> 8)

    maximum, denominator = -32768, 0
    for x in map(int, row):
        if x > maximum:
            denominator = ((denominator * exp_q16(x - maximum) + 32768) >> 16) + 65535
            maximum = x
        else:
            denominator += exp_q16(maximum - x)
    reciprocal = (1 << 31) // denominator
    return [(exp_q16(maximum - int(x)) * reciprocal + 32768) >> 16 for x in row]


def generate(dest):
    rng = np.random.default_rng(7035)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", encoding="ascii") as out:
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 127, 128, 129, 192, 197, 255, 256):
            x = rng.integers(-32768, 32768, size=(6, n), dtype=np.int16)
            x[0] = -32768
            x[1] = 32767
            x[2, ::2] = -32768
            x[2, 1::2] = 32767
            x[3] = np.arange(n) * 5 - 700
            x[4] = rng.integers(-512, 513, size=n)
            gamma, beta = rng.integers(-32768, 32768, size=(2, n), dtype=np.int16)
            ln = sfu_layernorm_q78(x, gamma, beta)
            sm = sfu_softmax_q78_to_uq015(x)
            print(n, file=out)
            for g, b in zip(gamma, beta):
                print(g, b, file=out)
            for a, b, c in zip(x, ln, sm):
                for values in zip(a, b, c, online_softmax(a)):
                    print(*values, file=out)
        print(0, file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    generate(parser.parse_args().dest)
