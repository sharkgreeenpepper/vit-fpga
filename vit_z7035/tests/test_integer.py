import unittest
import numpy as np
from baseline import tiled_matmul

class IntegerTests(unittest.TestCase):
    def test_edges(self):
        rng = np.random.default_rng(2026)
        for m,k,n in [(1,1,1),(5,7,3),(17,33,19)]:
            for extreme in [False, True]:
                a = rng.integers(-128,128,(m,k),dtype=np.int8)
                b = rng.integers(-128,128,(k,n),dtype=np.int8)
                if extreme: a[:]=-128; b[:]=-128
                np.testing.assert_array_equal(tiled_matmul(a,b,4),a.astype(np.int64)@b.astype(np.int64))
    def test_zero(self):
        np.testing.assert_array_equal(tiled_matmul(np.zeros((2,3),dtype=np.int8),np.ones((3,4),dtype=np.int8)),np.zeros((2,4)))
    def test_overflow(self):
        with self.assertRaises(OverflowError):
            tiled_matmul(np.full((1,131072),-128,dtype=np.int8),np.full((131072,1),-128,dtype=np.int8),256)
