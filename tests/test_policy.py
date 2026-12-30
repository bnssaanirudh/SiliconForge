import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from graph import fixture,export
from policy_experiment import fit,reliability,partition,probe,work,select,replay,digest

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.model=self.root/"model.sf"
        self.window=self.root/"window.txt"
        self.profile=self.root/"profile"
        a,x=fixture(12)
        self.x=x
        export(self.model,a)
        np.savetxt(self.window,x,fmt="%.9g")
        self.id=self.call("profile-id",self.model)
        self.fields=["SFCOST1",self.id["model_sha256"],self.id["host_sha256"],self.id["binary_sha256"],"ns",str(int(time.time())), "3600","1000","2000","1000"]
        self.profile.write_text(" ".join(self.fields)+"\n")

    def call(self,*args,ok=True):
        p=subprocess.run([str(ROOT/"build/siliconforge"),*map(str,args)],capture_output=True,text=True)
        if not ok:
            self.assertEqual(p.returncode,2,p.stderr)
            self.assertFalse(p.stdout)
            return
        self.assertEqual(p.returncode,0,p.stderr)
        return json.loads(p.stdout)

    def route(self,t,b,profile=None,ok=True):
        return self.call("policy",self.model,self.window,profile or self.profile,t,b,1,ok=ok)

    def test_admission(self):
        r=self.route(0,0)
        self.assertEqual((r["route"],r["reason"]),("abstain","below_shallow_budget"))
        self.assertFalse(r["compute_attempted"])
        self.assertIsNone(r["label"])
        r=self.route(0,100)
        self.assertEqual(r["route"],"shallow")
        self.assertEqual(r["profile_sha256"],digest(self.profile))
        self.assertGreater(r["elapsed_ns"],0)
        self.assertGreaterEqual(r["remaining_ns"],0)
        r=self.route(1,100)
        self.assertEqual(r["route"],"full")
        self.assertFalse(r["deadline_miss"])
        self.assertEqual(self.route(0,100,"-")["reason"],"cost_profile_unavailable")

    def test_profile_rejects(self):
        for i,v in [(1,"0"*64),(2,"0"*64),(3,"0"*64),(4,"ms"),(5,"0"),(6,"0"),(7,"nan"),(8,"1"),(9,"9000")]:
            with self.subTest(i=i):
                fields=self.fields.copy();fields[i]=v
                self.profile.write_text(" ".join(fields))
                self.route(0,100,ok=False)
        self.profile.write_text(" ".join(self.fields)+" extra")
        self.route(0,100,ok=False)
        self.route(0,100,self.root/"missing",ok=False)

    def test_calibration_and_sweep(self):
        y=np.tile(np.arange(6),4)
        z=np.eye(6)[y]*3
        self.assertLessEqual(reliability(z,y,fit(z,y))["nll"],reliability(z,y,1)["nll"])
        self.assertEqual(sum(x["n"] for x in reliability(np.zeros_like(z),y,1)["bins"]),len(y))
        subjects=np.repeat([1,2,3,4,5],6)
        group,mask=partition(subjects,np.tile(np.arange(6),5),{"train":[1],"validation":[2,3,4,5],"test":[6]})
        self.assertFalse(set(group["calibration"])&set(group["selection"]))
        p={"shallow_logits":z,"full_logits":z,"shallow_ns":np.full((len(y),2),10),"conditional_full_ns":np.full((len(y),2),30)}
        q=select(p,y,1,{"shallow_ns":10,"full_ns":30,"increment_ns":20},[0,10,30,60])
        self.assertTrue(q["qualified"])
        self.assertEqual(q["chosen"]["route_counts"]["shallow"],len(y))

    def test_probe_and_replay(self):
        path=self.root/"work"
        work(path,np.stack([self.x,self.x]))
        p=probe(self.model,path,1,2)
        self.assertEqual(p["forced_full_ns"].shape,(2,2))
        r=self.route(0,100)
        self.assertEqual(replay(r,{"budget_ns":100e6,"threshold":0},{"shallow_ns":1000,"full_ns":2000,"increment_ns":1000}),(r["route"],r["reason"]))

if __name__=="__main__": unittest.main()
