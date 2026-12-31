import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from siliconforge import Runtime, Policy, NativeError
from studio_evidence import outputs

BIN = ROOT / "build/siliconforge"
MODEL = ROOT / "web/assets/har.sf"

class StudioTest(unittest.TestCase):
    def test_assets_are_reproducible(self):
        for path, expected in outputs().items():
            self.assertEqual(path.read_bytes(), expected)

    def test_sdk(self):
        r = Runtime(BIN, MODEL)
        self.assertEqual(r.inspect()["channels"], 9)
        self.assertEqual(r.predict([0.0]*1152).route, "full")
        result = r.predict([0.0]*1152, "auto", Policy(budget_ms=0))
        self.assertEqual((result.route, result.label, result.logits), ("abstain", None, ()))
        self.assertEqual(len(r.batch([[0.0]*1152]*2, "shallow")), 2)
        with self.assertRaises(ValueError):
            r.predict([0.0])
        with self.assertRaises(ValueError):
            Policy(threshold=2)
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("test",1)):
            with self.assertRaises(NativeError):r.inspect()

    def test_cli_contract(self):
        self.assertIn("policy-inspect", subprocess.check_output([BIN,"--help"], text=True))
        version=json.loads(subprocess.check_output([BIN,"--version"], text=True))
        self.assertTrue(version["version"].startswith("0.9."))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"window";path.write_text("0 "*1152)
            r=Runtime(BIN,MODEL)
            self.assertTrue(r.validate(path))
            path.write_text("invalid")
            bad=subprocess.run([BIN,"validate",MODEL,path],capture_output=True)
            self.assertEqual(bad.returncode,2)
            self.assertEqual(bad.stdout,b"")
            self.assertTrue(bad.stderr)
            with self.assertRaises(NativeError):r.inspect_profile(path)

if __name__ == "__main__":
    unittest.main()
