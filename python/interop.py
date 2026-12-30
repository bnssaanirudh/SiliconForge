"""Frozen checkpoint export, exact native binary parity and matched CPU comparator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort
from train import TwoExit
from graph import export
from binary_model import encode,decode,load_text
from data import load_split,macro_f1
from benchmark import ROOT,BASELINE_SHA,hash_file,hash_window,write_json,host_manifest
from quantization import fit,infer

RTOL,ATOL=3e-4,3e-5
BIN=ROOT/"build/siliconforge"
MODES=("shallow","full")
from exit_model import Exit
from interop_metrics import compare,stats

def write_work(path,x):
    with path.open("w") as f:
        f.write(f"SFWORK1 {len(x)}\n");np.savetxt(f,x.reshape(len(x),-1),fmt="%.9g")

def native(binary,model,work):
    rows=[json.loads(l) for l in subprocess.check_output([str(binary),"opt-parity",str(model),str(work)],text=True).splitlines()]
    out={}
    for r in rows:out.setdefault((r["kernel"],r["case"]),[]).append(r)
    for k,rs in out.items():
        if [r["window"] for r in rs]!=list(range(len(rs))):raise ValueError("native output ordering")
    return {k:np.asarray([r["logits"] for r in rs]) for k,rs in out.items()}

def main(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    evidence=json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
    if hash_file(a.checkpoint)!=a.checkpoint_sha:raise ValueError("checkpoint not pinned")
    model=TwoExit(np.zeros(9,np.float32),np.ones(9,np.float32));model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True));model.eval()
    text=out/"har.sf";export(text,model.arrays())
    if hash_file(text)!=BASELINE_SHA:raise ValueError("checkpoint differs from qualified graph")
    arrays=load_text(text);binary=out/"har.sfb";binary.write_bytes(encode(arrays))
    for x,y in zip(decode(binary.read_bytes()),arrays):np.testing.assert_array_equal(x,y)
    tx,ty,ts,th=load_split(a.data,"test")
    x,y,sub,h=load_split(a.data,"train")
    if {**h,**th}!=evidence["sha256"] or set(ts)!=set(evidence["subjects"]["test"]):raise ValueError("source mismatch")
    cal=np.isin(sub,[19,26]);sel=np.isin(sub,[1,25])
    if set(sub[cal])&set(sub[sel]) or set(sub)&set(ts):raise ValueError("subject leakage")
    # Quantizer ranges selected solely on the frozen calibration group; no test-based tuning.
    scales=fit(arrays,x[cal])
    rng=np.random.default_rng(2026);idx=np.concatenate([rng.choice(np.flatnonzero(ty==c),16,replace=False) for c in range(6)])
    idx=rng.permutation(idx);bench=tx[idx]
    write_json(out/"manifest.json",{"test_hashes":th,"train_hashes":h,"test_subjects":sorted(set(ts.tolist())),"test_windows":len(tx),
                "benchmark_indices":idx.tolist(),"benchmark_hashes":[hash_window(v) for v in bench],"calibration_subjects":[19,26],"selection_subjects":[1,25],"rtol":RTOL,"atol":ATOL,"seed":2026})
    host=host_manifest(BIN,"g++",(ROOT/"build/flags.txt").read_text().strip())
    host.update(torch_version=torch.__version__,onnx_version=onnx.__version__,onnxruntime_version=ort.__version__,torch_config=torch.__config__.show(),opset=17,ort_provider="CPUExecutionProvider",torch_threads=1,ort_intra_threads=1,ort_inter_threads=1)
    write_json(out/"host.json",host)
    options=ort.SessionOptions();options.intra_op_num_threads=options.inter_op_num_threads=1;options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL;options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    logits={};comparisons={}
    with torch.inference_mode():
        both=model(torch.from_numpy(tx))
        for i,mode in enumerate(MODES):
            exit=Exit(model,mode).eval();path=out/(mode+".onnx")
            torch.onnx.export(exit,torch.from_numpy(tx[:1]),path,input_names=["window"],output_names=["logits"],dynamic_axes={"window":{0:"batch"},"logits":{0:"batch"}},opset_version=17,dynamo=False)
            graph=onnx.load(path);onnx.checker.check_model(graph)
            if sum(n.op_type=="Conv" for n in graph.graph.node)!=i+1:raise ValueError("non-equivalent exit graph")
            session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
            if session.get_providers()!=["CPUExecutionProvider"]:raise ValueError("provider")
            ref=exit(torch.from_numpy(tx)).numpy();np.testing.assert_array_equal(ref,both[i].numpy())
            logits["torch",mode]=ref
            logits["onnx",mode]=session.run(["logits"],{"window":tx})[0]
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);full=d/"full";work=d/"bench";npy=d/"bench.npy"
        write_work(full,tx);write_work(work,bench);np.save(npy,bench)
        text_out=native(BIN,text,full);bin_out=native(BIN,binary,full)
        for k,v in text_out.items():
            np.testing.assert_array_equal(v,bin_out[k]);logits["gcc_"+k[0],k[1]]=v
        if a.clang:
            cl=native(a.clang,binary,full)
            for k,v in cl.items():logits["clang_"+k[0],k[1]]=v
        for (backend,mode),v in logits.items():
            comparisons[backend+"/"+mode]=compare(v,logits["torch",mode],ty)
        # Store per-window logits and labels, never raw sensor windows.
        np.savez_compressed(out/"parity.npz",labels=ty,**{k+"__"+m:v for (k,m),v in logits.items()})
        raw=[];ks=json.loads(subprocess.check_output([str(BIN),"opt-info"],text=True))["kernels"]
        chosen="avx2" if "avx2" in ks else "tuned"
        backends=["reference",chosen,"torch","onnx"];warm,iters=2,5
        for trial in range(3):
            order=backends[trial:]+backends[:trial]
            for mode in MODES:
                for batch in (1,16):
                    for backend in order:
                        if backend in ("torch","onnx"):
                            path=a.checkpoint if backend=="torch" else out/(mode+".onnx")
                            cmd=[sys.executable,str(ROOT/"python/interop_worker.py"),backend,str(path),str(npy),mode,str(batch),str(warm),str(iters)]
                        else:cmd=[str(BIN),"opt-interop",str(binary),str(work),backend,mode,str(batch),str(warm),str(iters)]
                        env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
                        row=json.loads(subprocess.check_output(cmd,text=True,env=env));row.update(backend=backend,mode=mode,batch=batch,trial=trial)
                        if len(row["samples_ns"])!=len(bench)//batch*iters:raise ValueError("timing count")
                        raw.append(row)
        write_json(out/"timings.json",raw)
    # Experimental quantization: fixed calibration scales, all variants evaluated without retuning.
    quant={};quant_logits={}
    for name,params,pc in (("numpy_fp32",None,True),("int8_tensor",scales,False),("int8_channel",scales,True),("fp16_storage",None,True)):
        weights=[v.astype(np.float16).astype(np.float32) if i>=2 else v for i,v in enumerate(arrays)] if name=="fp16_storage" else arrays
        if not all(np.isfinite(v).all() for v in weights):raise ValueError("FP16 storage overflow")
        val,vsat=infer(weights,x[sel],params,pc);z,sat=infer(weights,tx,params,pc)
        times=[]
        for _ in range(5):
            start=time.perf_counter_ns();infer(weights,bench,params,pc);times.append(time.perf_counter_ns()-start)
        quant[name]={"selection_saturation":vsat,"test_saturation":sat,"fp16_conversion_excluded_from_timing":name=="fp16_storage","batch96_both_exits_ns":times,
                    "modes":{m:compare(v,logits["torch",m],ty) for m,v in zip(MODES,z)}}
        for mode,v in zip(MODES,z):quant_logits[name+"__"+mode]=v
    np.savez_compressed(out/"quantization.npz",labels=ty,**quant_logits)
    write_json(out/"quantization.json",{"activation_scales":scales,"weight_zero_point":0,"activation_zero_point":0,"qrange":[-127,127],"accumulator":"int32","fp32_heads":True,"default":"fp32","results":quant})
    timing={}
    for b in backends:
        for m in MODES:
            for size in (1,16):
                rows=[r for r in raw if (r["backend"],r["mode"],r["batch"])==(b,m,size)]
                timing[f"{b}/{m}/{size}"]=dict(stats([t for r in rows for t in r["samples_ns"]],size),load_ns=[r["load_ns"] for r in rows],peak_rss_kib=[r["peak_rss_kib"] for r in rows])
    for key,v in timing.items():
        b,m,size=key.split("/");v["ratio_reference_p50"]=timing[f"reference/{m}/{size}"]["p50_ns"]/v["p50_ns"]
    gate=all(v["logits_within_tolerance"] and not v["label_mismatch_indices"] for v in comparisons.values()) and bool(a.clang)
    write_json(out/"report.json",{"gate_pass":gate,"test_n":len(tx),"timed_windows":len(bench),"timing":timing,"parity":comparisons,"native_binary_exact":True,"checkpoint_sha256":a.checkpoint_sha,"model_sizes":{p.name:p.stat().st_size for p in (text,binary,out/"shallow.onnx",out/"full.onnx",a.checkpoint)},"quantization_default":"fp32","limitations":"Matched single-thread CPU, single-exit paths, warm inference with logits/label/confidence, no IO. Batch native sequential, framework vectorized; Python dispatch/array conversion and runtime allocation included. Three rotated process trials, same host; RSS includes libraries. Quantization research NumPy both-exit batches, not native INT8 or FP16 compute."})
    write_json(out/"digests.json",{p.name:hash_file(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps({"gate_pass":gate,"test_n":len(tx),"native_kernel":chosen,"parity_comparisons":len(comparisons)}))
    if not gate:raise ValueError("interoperability gate failed; inspect report")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--checkpoint-sha",required=True);p.add_argument("--clang",type=Path);main(p.parse_args())
