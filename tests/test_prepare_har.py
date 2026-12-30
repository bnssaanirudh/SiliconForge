import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from prepare_har import extract, prepare
from data import SIGNALS


def archive(missing=False, duplicate=False):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for split in ("train", "test"):
            for s in SIGNALS:
                z.writestr(f"UCI HAR Dataset/{split}/Inertial Signals/{s}_{split}.txt", "0")
            z.writestr(f"UCI HAR Dataset/{split}/y_{split}.txt", "1")
            if not missing:
                z.writestr(f"UCI HAR Dataset/{split}/subject_{split}.txt", "1")
        z.writestr("../../escape.txt", "not extracted")
        if duplicate:
            z.writestr("duplicate/train/y_train.txt", "2")
    return zipfile.ZipFile(io.BytesIO(b.getvalue()))


class PreparationTests(unittest.TestCase):
    def test_allowlisted_extraction(self):
        with tempfile.TemporaryDirectory() as d, archive() as z:
            dest = Path(d) / "dataset"
            extract(z, dest)
            self.assertEqual(len(list(dest.rglob("*.txt"))), 22)
            self.assertFalse((Path(d) / "escape.txt").exists())

    def test_reject_missing_or_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            for opts in (dict(missing=True), dict(duplicate=True)):
                with archive(**opts) as z, self.assertRaises(ValueError):
                    extract(z, Path(d) / "dataset")
            self.assertFalse((Path(d) / "dataset").exists())

    def test_wrong_archive_digest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wrong.zip"
            path.write_bytes(b"not official")
            with self.assertRaisesRegex(ValueError, "digest"):
                prepare(path, Path(d) / "dataset")
