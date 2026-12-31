"""Local/CI optional experiments, deterministic workloads and clearly scoped measurements."""
import argparse,json,platform,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from binary_model import load_text
from graph import oracle
from experiments.graph_runtime import fixed_graph,execute
from experiments.scheduler import simulate,summary,workload
from experiments.gate import run as gate_run
ROOT=Path(__file__).resolve().parents[2]

def main(args):
    weights=load_text(ROOT/"web/assets/har.sf");plan,src=fixed_graph(weights)
    rng=np.random.default_rng(2026);windows=rng.normal(0,.5,(24,9,128)).astype(np.float32);error=0.;native_error=0.
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/"window.txt"
        for x in windows:
            src["input"]=x;g=execute(plan,src)
            for k,z in zip(("shallow","full"),oracle(x,weights)):
                np.testing.assert_allclose(g[k],z,rtol=3e-4,atol=3e-5);error=max(error,float(np.max(np.abs(g[k]-z))))
                np.savetxt(f,x.reshape(1,-1),fmt="%.9g")
                n=json.loads(subprocess.check_output([str(args.binary),str(ROOT/"web/assets/har.sf"),str(f),k],text=True))
                np.testing.assert_allclose(g[k],n["logits"],rtol=3e-4,atol=3e-5)
                native_error=max(native_error,float(np.max(np.abs(g[k]-n["logits"]))))
    timing={}
    for name,fn in [("fixed_numpy",lambda x:oracle(x,weights)),("generic_numpy",lambda x:execute(plan,{**src,"input":x}))]:
        for x in windows:fn(x)
        t=[]
        for _ in range(5):
            for x in windows:
                a=time.perf_counter_ns();fn(x);t.append(time.perf_counter_ns()-a)
        timing[name]={"p50_ns":float(np.median(t)),"p95_ns":float(np.percentile(t,95)),"calls":len(t)}
    jobs=workload();schedule={}
    for cap in [4,16,64]:
        for policy in ["fifo","edf"]:
            a=time.perf_counter_ns();r=simulate(jobs,policy,cap);elapsed=time.perf_counter_ns()-a
            schedule[f"{policy}/{cap}"]={**summary(r),"simulation_ns":elapsed}
    result={"scope":"Optional experiments only; synthetic graph/scheduler, frozen HAR selector replay","platform":platform.platform(),
            "graph":{"windows":len(windows),"oracle_max_abs":error,"native_max_abs":native_error,"planned_intermediate_bytes":4*sum(plan.capacities),"unreused_intermediate_bytes":4*sum(np.prod(plan.shapes[n.name]).item() for n in plan.nodes),"timing":timing,"note":"Arena covers graph output slots, not NumPy temporary allocations. Both exits evaluated; no production backend replacement."},
            "scheduler":schedule}
    if args.policy_artifact:
        result["selector"]=gate_run(args.policy_artifact,json.loads((ROOT/"docs/v0.4-qualification.json").read_text()))
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,default=ROOT/"build/siliconforge");p.add_argument("--policy-artifact",type=Path);p.add_argument("--output",type=Path,required=True);main(p.parse_args())
