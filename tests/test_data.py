from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from data import load_split, group_validation, macro_f1, SIGNALS


class DataTests(unittest.TestCase):
    def test_loader_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "train" / "Inertial Signals"
            folder.mkdir(parents=True)
            for i, signal in enumerate(SIGNALS):
                np.savetxt(folder / f"{signal}_train.txt", np.full((2, 128), i))
            np.savetxt(root / "train/y_train.txt", [1, 6], fmt="%d")
            np.savetxt(root / "train/subject_train.txt", [7, 8], fmt="%d")
            x, y, s, hashes = load_split(root, "train")
            self.assertEqual(x.shape, (2, 9, 128))
            self.assertEqual(x[1, 8, 4], 8)
            self.assertEqual(y.tolist(), [0, 5])
            self.assertEqual(s.tolist(), [7, 8])
            self.assertEqual(len(hashes), 11)

    def test_subject_disjoint_split(self):
        subjects = np.repeat(np.arange(1, 22), 3)
        train, val = group_validation(subjects, 2026)
        self.assertTrue(train.any() and val.any())
        self.assertEqual(len(np.intersect1d(subjects[train], subjects[val])), 0)
        self.assertTrue(np.all(train ^ val))
        np.testing.assert_array_equal(val, group_validation(subjects, 2026)[1])

    def test_macro_f1(self):
        y = np.arange(6)
        self.assertEqual(macro_f1(y, y), 1.)
        self.assertEqual(macro_f1(y, (y+1)%6), 0.)
