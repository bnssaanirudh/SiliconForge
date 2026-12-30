import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"python"))
from graph import fixture,export
from hardening import run
class HardeningTests(unittest.TestCase):
    def test_strict_boundary_and_softmax(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);model=d/"model";window=d/"window"
            a,x=fixture(9)
            for i in [2,3,4,5,6,7,8,9]:a[i].fill(0)
            a[5][0]=1e30;a[9][1]=1e30;export(model,a);np.savetxt(window,x)
            def call(args):
                return json.loads(subprocess.check_output([str(ROOT/"build/siliconforge"),str(model),str(window),*map(str,args)],text=True))
            self.assertEqual(call(["shallow"])["confidence"],1)
            self.assertEqual(call(["auto",1,1,1,2])["route"],"shallow")
            self.assertIsNone(call(["auto",0,.999,1,2])["label"])
            a[5].fill(0);export(model,a)
            self.assertEqual(call(["auto",1,2,1,2])["route"],"full")
            self.assertIsNone(call(["auto",1,1,1,2])["label"])
            self.assertEqual(call(["full"])["label"],1)
    def test_seeded_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=run(ROOT/"build/siliconforge",Path(tmp)/"result.json")
            self.assertGreater(r["count"],100)
