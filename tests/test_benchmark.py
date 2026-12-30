import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from benchmark import (workload,write_workload,stats,bootstrap_trial_medians,
                       summarize,validate_records,CASES,host_manifest)
from verify_benchmark import verify


class BenchmarkTests(unittest.TestCase):
    def test_workload_determinism_and_distinct_sources(self):
        a,m=workload(None);b,n=workload(None)
        np.testing.assert_array_equal(a,b);self.assertEqual(m,n)
        self.assertEqual(a.shape,(9,9,128))
        self.assertEqual(len({r["sha256"] for r in m["windows"]}),9)
        self.assertEqual(set(m["source_counts"]),{"synthetic_low_motion","synthetic_high_motion","synthetic_extreme"})

    def test_invalid_workload_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bad"
            with self.assertRaises(ValueError):write_workload(path,np.zeros((2,9,128)))
            with self.assertRaises(ValueError):write_workload(path,np.zeros((9,128)))
            with self.assertRaises(ValueError):write_workload(path,np.full((1,9,128),np.nan))

    def test_linear_statistics_reference(self):
        r=stats([10,20,30,40,50])
        self.assertEqual(r["p50"],30);self.assertEqual(r["mad"],10)
        self.assertAlmostEqual(r["p90"],46)
        self.assertAlmostEqual(r["p95"],48)
        self.assertAlmostEqual(r["p99"],49.6)
        self.assertEqual(r["count"],5); self.assertTrue(r["small_sample_warning"])
        self.assertIsNone(bootstrap_trial_medians([1,2]))
        self.assertEqual(bootstrap_trial_medians([1,2,3]),bootstrap_trial_medians([1,2,3]))
        for bad in ([],[0],[float("nan")],[-1]):
            with self.assertRaises(ValueError):stats(bad)

    def test_native_benchmark_contract_and_stage_allocations(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"work.sfw";x,m=workload(None);write_workload(path,x)
            cmd=[str(ROOT/"build/siliconforge"),"benchmark",str(ROOT/"web/assets/har.sf"),str(path),"1","2"]
            records=[]
            for t in range(2):
                out=subprocess.check_output([*cmd,str(t)],text=True)
                records.extend(json.loads(l) for l in out.splitlines())
            meta,samples,first,traces=validate_records(records,9,1,2,2)
            self.assertEqual(len(samples),216);self.assertEqual(len(traces),108)
            self.assertEqual(len(first),12)
            self.assertEqual({r["case"] for r in samples},set(CASES))
            for r in traces:
                if r["case"]=="auto_pre_reject":
                    self.assertEqual(r["route"],"abstain");self.assertEqual(r["encoder_ns"],0)
                    self.assertEqual(r["peak_live_bytes"],4608)
                if r["case"]=="forced_full":
                    self.assertEqual(r["allocation_calls"],4)
                    self.assertEqual(r["peak_live_bytes"],29312)
            report=summarize(records,m,dict(warmup=1,iterations=2,trials=2))
            self.assertTrue(report["groups"]);self.assertTrue(report["paired_ratios"])
            self.assertTrue(all(r["all_scratch_released"] for r in report["diagnostics"]))
            with self.assertRaises(ValueError):validate_records(records[:-1],9,1,2,2)
            for s in ("0","-1","1000","nan"):
                p=subprocess.run([str(ROOT/"build/siliconforge"),"benchmark",str(ROOT/"web/assets/har.sf"),str(path),s,"2","0"],capture_output=True)
                self.assertEqual(p.returncode,2);self.assertFalse(p.stdout)
            path.write_text("SFWORK1 2\n0\n")
            p=subprocess.run([*cmd,"0"],capture_output=True)
            self.assertEqual(p.returncode,2)

    def test_trained_graph_v02_scalar_reference(self):
        x,_=workload(None)
        golden=json.loads((ROOT/"tests/v02_reference.json").read_text())
        self.assertEqual(len(golden["cases"]),54)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"window.txt"
            for case in golden["cases"]:
                np.savetxt(f,x[case["window"]],fmt="%.9g")
                result=json.loads(subprocess.check_output([str(ROOT/"build/siliconforge"),str(ROOT/"web/assets/har.sf"),str(f),*case["options"]],text=True))
                ref=case["expected"]
                self.assertEqual((result["route"],result["label"]),(ref["route"],ref["label"]))
                np.testing.assert_allclose(result["logits"],ref["logits"],rtol=2e-5,atol=2e-6)
                if ref["confidence"] is not None:self.assertAlmostEqual(result["confidence"],ref["confidence"],places=5)

    def test_full_pipeline_independent_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run"
            compiler=(ROOT/"build/compiler.txt").read_text().strip()
            flags=(ROOT/"build/flags.txt").read_text().strip()
            subprocess.run([sys.executable,str(ROOT/"python/benchmark.py"),"--model",str(ROOT/"web/assets/har.sf"),
                            "--output",str(out),"--synthetic-only","--warmup","1","--iterations","1","--trials","2",
                            "--compiler",compiler,"--flags="+flags],check=True,capture_output=True,text=True)
            result=verify(out);self.assertEqual(result["samples"],108)
            with (out/"raw.jsonl").open("a") as f:f.write("{}\n")
            with self.assertRaises(AssertionError):verify(out)
            with self.assertRaises(ValueError):host_manifest(ROOT/"build/siliconforge",compiler,"wrong")

if __name__=="__main__":unittest.main()
