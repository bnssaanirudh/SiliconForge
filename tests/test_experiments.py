import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from experiments.graph_runtime import Node,compile_graph,execute,fixed_graph
from experiments.scheduler import Job,simulate,summary,workload
from graph import oracle,fixture
from experiments.gate import features,choose
from experiments.alternative_data import features as sensor_features

class Experiments(unittest.TestCase):
    def test_graph_parity(self):
        w,x=fixture(2026);plan,src=fixed_graph(w);src["input"]=x
        got=execute(plan,src)
        for k,v in zip(("shallow","full"),oracle(x,w)):np.testing.assert_allclose(got[k],v,atol=1e-5,rtol=1e-5)
        self.assertLess(sum(plan.capacities),sum(np.prod(plan.shapes[n.name]) for n in plan.nodes))
    def test_graph_rejects(self):
        for nodes in ([Node("y","relu",("y",))],[Node("y","relu",("missing",))],[Node("y","linear",("x",))],[Node("y","conv3",("x","x","x"))]):
            with self.assertRaises(ValueError):compile_graph(nodes,{"x":(2,3)},("y",))
        with self.assertRaises(ValueError):compile_graph([Node("y","relu",("x",))],{"x":(100000000,)},("y",))
    def test_scheduler(self):
        jobs=[Job(1,0,10,5),Job(2,0,4,3)]
        self.assertEqual(summary(simulate(jobs,"edf"))["accepted"],2)
        self.assertEqual(summary(simulate(jobs,"fifo"))["accepted"],1)
        for p in ("edf","fifo"):
            r=simulate(workload(),p,8);self.assertEqual(len(r),300);self.assertEqual(summary(r)["late"],0)
            times=[(a["start"],a["finish"]) for a in r if a["status"]=="accepted"]
            times.sort();self.assertTrue(all(a[1]<=b[0] for a,b in zip(times,times[1:])))
        with self.assertRaises(ValueError):simulate([Job(1,0,10,0)])
    def test_alternative_features(self):
        raw=("\n".join([",".join(["1"]*45)]*125)).encode();x=sensor_features(raw);self.assertEqual(x.shape,(30,));self.assertTrue(np.isfinite(x).all())
        with self.assertRaises(ValueError):sensor_features(b"1,2,3")
    def test_gate_features(self):
        z=np.zeros((3,6));self.assertEqual(features(z,1).shape,(3,9))
        self.assertTrue(np.isfinite(features(z,1)).all())
if __name__=="__main__":unittest.main()
