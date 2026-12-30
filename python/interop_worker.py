"""One CPU comparator process; preprocessing and model/session loading are outside timing."""
import argparse
import json
import resource
import time
import numpy as np

def scores(z):
    z=z.astype(np.float64);p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    return p.argmax(1),p.max(1)

def main():
    p=argparse.ArgumentParser();p.add_argument("backend");p.add_argument("model");p.add_argument("data");p.add_argument("mode");p.add_argument("batch",type=int);p.add_argument("warm",type=int);p.add_argument("iters",type=int);a=p.parse_args()
    x=np.load(a.data,allow_pickle=False);b=a.batch
    if a.backend=="torch":
        import torch
        from train import TwoExit
        from exit_model import Exit
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        start=time.perf_counter_ns();model=TwoExit(np.zeros(9,np.float32),np.ones(9,np.float32));model.load_state_dict(torch.load(a.model,map_location="cpu",weights_only=True));model=Exit(model,a.mode).eval()
        load=time.perf_counter_ns()-start
        def infer(v):
            with torch.inference_mode():return model(torch.from_numpy(v)).numpy()
        version=torch.__version__
    elif a.backend=="onnx":
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1;opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL;opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        start=time.perf_counter_ns();session=ort.InferenceSession(a.model,sess_options=opts,providers=["CPUExecutionProvider"]);load=time.perf_counter_ns()-start
        if session.get_providers()!=["CPUExecutionProvider"]:raise ValueError("unexpected provider")
        def infer(v):return session.run(["logits"],{"window":v})[0]
        version=ort.__version__
    else:raise ValueError("backend")
    timings=[];checksum=0.
    for k in range(a.warm+a.iters):
        for i in range(0,len(x),b):
            start=time.perf_counter_ns();z=infer(x[i:i+b]);labels,conf=scores(z);elapsed=time.perf_counter_ns()-start
            if k>=a.warm:timings.append(elapsed)
            checksum+=float(np.sum(labels+conf))
    print(json.dumps(dict(load_ns=load,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checksum=checksum,samples_ns=timings,version=version)))

if __name__=="__main__":main()
