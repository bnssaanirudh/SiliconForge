import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from optimization import run
from verify_optimization import verify

class OptimizationTests(unittest.TestCase):
    def test_complete_synthetic_pipeline_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"result"
            run(None,out,ROOT/"web/assets/har.sf",3,1,1,
                (ROOT/"build/compiler.txt").read_text().strip(),(ROOT/"build/flags.txt").read_text().strip())
            report=json.loads((out/"report.json").read_text())
            self.assertFalse(report["official_data"])
            self.assertFalse(report["release_gate_pass"])
            self.assertEqual(report["test_windows"],9)
            self.assertIn("tuned",report["kernels"])
            for k in report["kernels"][1:]:
                self.assertEqual(report["diagnostics"][k]["full_allocation_calls"],0)
            self.assertEqual(verify(out)["status"],"passed")
            with open(out/"timings.jsonl","a") as stream:stream.write("{}\n")
            with self.assertRaises(ValueError):verify(out)

    def test_explicit_kernel_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            window=Path(tmp)/"window";np.savetxt(window,np.zeros((9,128)))
            command=[str(ROOT/"build/siliconforge"),"opt-run",str(ROOT/"web/assets/har.sf"),str(window)]
            p=subprocess.run(command+["tuned","full"],capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(p.stdout)["route"],"full")
            for kernel,mode in [("no-such-isa","full"),("tuned","no-such-mode")]:
                p=subprocess.run(command+[kernel,mode],capture_output=True,text=True)
                self.assertEqual(p.returncode,2);self.assertFalse(p.stdout)
