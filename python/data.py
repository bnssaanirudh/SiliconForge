"""Load the official UCI HAR inertial-signal layout without downloading data."""
import hashlib
from pathlib import Path
import numpy as np

SIGNALS = tuple(f"{kind}_{axis}" for kind in ("body_acc", "body_gyro", "total_acc")
                for axis in "xyz")


def load_split(root, split):
    if split not in {"train", "test"}:
        raise ValueError("unknown split")
    paths = [Path(root) / split / "Inertial Signals" / f"{name}_{split}.txt"
             for name in SIGNALS]
    paths += [Path(root) / split / f"y_{split}.txt",
              Path(root) / split / f"subject_{split}.txt"]
    channels = [np.loadtxt(p, dtype=np.float32, ndmin=2) for p in paths[:9]]
    x = np.stack(channels, axis=1)
    y = np.loadtxt(paths[9], dtype=np.int64, ndmin=1) - 1
    subjects = np.loadtxt(paths[10], dtype=np.int64, ndmin=1)
    if (x.shape != (len(y), 9, 128) or subjects.shape != y.shape or
            len(y) == 0 or not np.isfinite(x).all() or not np.isin(y, range(6)).all()
            or (subjects <= 0).any()):
        raise ValueError("invalid UCI HAR records")
    return x, y, subjects, {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in paths}


def group_validation(subjects, seed):
    groups = np.unique(subjects)
    if len(groups) < 3:
        raise ValueError("at least three training subjects required")
    valid = np.random.default_rng(seed).permutation(groups)[:max(1, len(groups)//5)]
    mask = np.isin(subjects, valid)
    return ~mask, mask


def macro_f1(expected, predicted):
    scores = []
    for c in range(6):
        tp = np.sum((expected == c) & (predicted == c))
        fp = np.sum((expected != c) & (predicted == c))
        fn = np.sum((expected == c) & (predicted != c))
        scores.append(float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0)
    return float(np.mean(scores))
