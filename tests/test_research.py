import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from research import perturb,split_masks,metrics
from hhar import resample,windows,partition

class ResearchTests(unittest.TestCase):
    def test_group_and_perturbation(self):
        subjects=np.array([1,2,3,4,1,2]);tr,va=split_masks(subjects,[1,2])
        self.assertFalse(set(subjects[tr])&set(subjects[va]))
        x=np.arange(2*9*128,dtype=np.float32).reshape(2,9,128)
        for kind,level in [("noise",.1),("dropout",3),("bias",.05),("scale",.5),("jitter",2),("rotation",45)]:
            a=perturb(x,kind,level,2026);np.testing.assert_array_equal(a,perturb(x,kind,level,2026));self.assertEqual(a.shape,x.shape)
        self.assertEqual(metrics(np.arange(6),np.arange(6))["macro_f1"],1)
    def test_hhar_primitives(self):
        t=np.arange(512)*10;xyz=np.tile(np.array([1.,2.,3.]),(512,1))
        v=resample(t,xyz,timestamp_seconds=.001);self.assertEqual(windows(v).shape,(2,3,128))
        np.testing.assert_allclose(v,np.tile([1,2,3],(len(v),1)))
        for times in [t[::-1],np.r_[t[:256],t[256:]+2000]]:
            with self.assertRaises(ValueError):resample(times,xyz,timestamp_seconds=.001)
        records=[{"user":"a","device":"x"},{"user":"b","device":"y"},{"user":"a","device":"y"}]
        out=partition(records,{"train":{"users":["a"],"devices":["x"]},"test":{"users":["b"],"devices":["y"]}})
        self.assertEqual([len(out[k]) for k in ("train","test","excluded")],[1,1,1])
        with self.assertRaises(ValueError):partition(records,{"train":{"users":["a"],"devices":["x"]},"test":{"users":["a"],"devices":["y"]}})
