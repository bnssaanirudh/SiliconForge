import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from graph import export, fixture, oracle


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "model.sf"
        self.window = Path(self.tmp.name) / "window.txt"
        self.prepare(12)

    def prepare(self, seed):
        self.arrays, self.x = fixture(seed)
        export(self.model, self.arrays)
        np.savetxt(self.window, self.x, fmt="%.9g")

    def invoke(self, *args, ok=True):
        p = subprocess.run([str(ROOT / "build/siliconforge"), str(self.model),
                            str(self.window), *map(str, args)], capture_output=True, text=True)
        if not ok:
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertFalse(p.stdout)
            return
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_fp32_reference_parity(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                self.prepare(seed)
                for mode, expected in zip(("shallow", "full"), oracle(self.x, self.arrays)):
                    result = self.invoke(mode)
                    np.testing.assert_allclose(result["logits"], expected, rtol=2e-5, atol=2e-6)
                    self.assertEqual(result["label"], int(np.argmax(expected)))

    def test_confidence_and_budget_routes(self):
        self.assertEqual(self.invoke("auto", 0, 1, 1, 2)["route"], "shallow")
        result = self.invoke("auto", 1, 2, 1, 2)
        self.assertEqual(result, self.invoke("full"))
        for budget in [0, 1]:
            result = self.invoke("auto", 1, budget, 1, 2)
            self.assertEqual(result, dict(route="abstain", label=None, confidence=None, logits=[]))

    def test_invalid_policy(self):
        for p in [(1.1, 2, 1, 2), (0.5, 2, 0, 2), (.5, 2, 2, 1),
                  (.5, "nan", 1, 2), (.5, "2ms", 1, 2)]:
            self.invoke("auto", *p, ok=False)

    def test_invalid_graph_version(self):
        self.model.write_text("SFGRAPH2\n")
        self.invoke("full", ok=False)

    def test_truncated_graph(self):
        self.model.write_text("SFGRAPH1\n0")
        self.invoke("full", ok=False)

    def test_invalid_scale(self):
        self.arrays[1][0] = 0
        with self.assertRaises(ValueError):
            export(self.model, self.arrays)
        lines = self.model.read_text().splitlines()
        lines[2] = "0 " + " ".join(lines[2].split()[1:])
        self.model.write_text("\n".join(lines))
        self.invoke("full", ok=False)

    def test_bad_window(self):
        for data in ["0", "nan " * 1152, "0 " * 1153]:
            self.window.write_text(data)
            self.invoke("full", ok=False)

    def test_nonfinite_activation(self):
        self.arrays[2].fill(np.float32(1e38))
        self.x.fill(np.float32(1e38))
        export(self.model, self.arrays)
        np.savetxt(self.window, self.x, fmt="%.9g")
        self.invoke("full", ok=False)

    def test_graph_trailing_data(self):
        with self.model.open("a") as f:
            f.write("0\n")
        self.invoke("full", ok=False)


if __name__ == "__main__":
    unittest.main()
