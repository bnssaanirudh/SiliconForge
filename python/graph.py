"""Versioned fixed-shape SFGRAPH1 serializer and independent NumPy oracle."""
from pathlib import Path
import numpy as np

C, T, H, D, K = 9, 128, 16, 32, 6
SHAPES = ((C,), (C,), (H, C, 3), (H,), (K, H), (K,),
          (D, H, 3), (D,), (K, D), (K,))


def export(path, arrays):
    if len(arrays) != len(SHAPES):
        raise ValueError("wrong number of tensors")
    lines = ["SFGRAPH1"]
    for array, shape in zip(arrays, SHAPES, strict=True):
        a = np.asarray(array, dtype=np.float32)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("bad tensor")
        lines.append(" ".join(format(float(x), ".9g") for x in a.ravel()))
    if np.any(np.asarray(arrays[1], dtype=np.float32) <= 0):
        raise ValueError("bad normalization scale")
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def oracle(x, arrays):
    mean, scale, w1, b1, ws, bs, w2, b2, wd, bd = arrays
    x = (x - mean[:, None]) / scale[:, None]

    def conv(x, w, b):
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((0, 0), (1, 1))), 3, axis=1)
        return np.maximum(np.einsum("itk,oik->ot", windows, w) + b[:, None], 0)

    a = conv(x, w1, b1)
    d = conv(a, w2, b2)
    return ws @ a.mean(axis=1) + bs, wd @ d.mean(axis=1) + bd


def fixture(seed):
    rng = np.random.default_rng(seed)
    arrays = [rng.normal(0, 0.15, shape).astype(np.float32) for shape in SHAPES]
    arrays[1] = np.abs(arrays[1]) + np.float32(0.5)
    return arrays, rng.normal(size=(C, T)).astype(np.float32)
