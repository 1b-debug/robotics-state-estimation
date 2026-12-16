"""C ABI for prevalidated contiguous float64 arrays."""

import ctypes as ct
import os
from functools import lru_cache
import numpy as np


@lru_cache
def library(path: str) -> ct.CDLL:
    lib = ct.CDLL(path)
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.predict_state.argtypes = [ct.c_int] + [arr] * 4
    lib.correct_state.argtypes = [ct.c_int, ct.c_int] + [arr] * 5 + [ct.c_double, arr]
    return lib


def native(
    x: np.ndarray, p: np.ndarray, *args: np.ndarray, gate: float | None = None
) -> tuple:
    path = os.environ.get("ROBOTICS_ESTIMATION_LIB")
    if not path:
        raise RuntimeError(
            "Set ROBOTICS_ESTIMATION_LIB to the compiled estimation library"
        )
    lib = library(path)
    x, p = x.copy(), p.copy()
    nis = np.zeros(1)
    if gate is None:
        result = lib.predict_state(len(x), x, p, *args)
    else:
        result = lib.correct_state(len(x), len(args[0]), x, p, *args, gate, nis)
    if result < 0:
        raise ValueError("Non-finite output or singular innovation covariance")
    return x, (p + p.T) / 2, float(nis[0]), bool(result)
