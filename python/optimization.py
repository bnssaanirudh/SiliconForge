"""Matched reference/arena/kernel benchmarks and held-out prediction qualification."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from benchmark import ROOT, BASELINE_SHA, hash_file, hash_window, host_manifest, workload, write_workload, stats, bootstrap_trial_medians, write_json
from data import load_split, macro_f1

BIN=ROOT/"build/siliconforge"
CASES=("shallow","full","accept","deep","pre_reject","post_reject")
TARGET=1.25
QUALITY_GAP=.01


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def native(args,path):
    with open(path,"w") as f:
        subprocess.run([str(BIN),*map(str,args)],stdout=f,check=True)
    return read_rows(path)


def compare(a,b):
    if any(a[k]!=b[k] for k in ("route","reason","label")):
        raise ValueError("route/label mismatch")
    if a["label"] is None:
        if b["confidence"] is not None or b["logits"]!=[]: raise ValueError("abstention prediction leak")
    else:
        if abs(a["confidence"]-b["confidence"])>1e-7: raise ValueError("confidence mismatch")
        np.testing.assert_allclose(a["logits"],b["logits"],rtol=1e-6,atol=1e-6)


def report_from(out):
    manifest=json.loads((out/"workload.json").read_text())
    host=json.loads((out/"host.json").read_text())
    memory=json.loads((out/"memory.json").read_text())
    info=json.loads((out/"kernels.json").read_text())
    parity=read_rows(out/"parity.jsonl")
    labels=json.loads((out/"test_manifest.json").read_text())
    raw=read_rows(out/"timings.jsonl")
    variants=["reference",*info["kernels"]]
    trials=manifest["trials"];n=len(manifest["windows"]);iters=manifest["iterations"]
    test_n=len(labels["windows"])
    expected_keys={(i,c,k) for i in range(test_n) for c in ("shallow","full") for k in variants}
    pdata={(r["window"],r["case"],r["kernel"]):r for r in parity}
    if len(pdata)!=len(parity) or set(pdata)!=expected_keys: raise ValueError("incomplete parity matrix")
    if [r["window"] for r in labels["windows"]]!=list(range(test_n)): raise ValueError("invalid test record order")
    if labels["official"]:
        evidence=json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
        if test_n!=evidence["counts"]["test"] or labels["test_source_hashes"]!={k:v for k,v in evidence["sha256"].items() if k.startswith("test/")} or set(r["subject"] for r in labels["windows"])!=set(evidence["subjects"]["test"]): raise ValueError("official test manifest mismatch")
    y=np.asarray([r["label"] for r in labels["windows"]])
    quality={}
    for k in variants:
        quality[k]={}
        for c in ("shallow","full"):
            pred=[]
            for i in range(test_n):
                a,b=pdata[i,c,"reference"],pdata[i,c,k];compare(a,b);pred.append(b["label"])
            quality[k][c]=macro_f1(y,np.asarray(pred)) if labels["official"] else None
    meta=[r for r in raw if r["type"]=="meta"]
    if len(meta)!=trials or {r["trial"] for r in meta}!=set(range(trials)): raise ValueError("trial metadata mismatch")
    for r in meta:
        if r["kernels"]!=variants or r["windows"]!=n or r["iterations"]!=iters or r["warmup"]!=manifest["warmup"]: raise ValueError("configuration mismatch")
    real={w["window"] for w in manifest["windows"] if w["source"]=="uci_har_held_out"}
    group=real or set(range(n))
    sample=[r for r in raw if r["type"]=="sample"]
    keys={(r["trial"],r["window"],r["case"],r["kernel"],r["iteration"]) for r in sample}
    expected_count=trials*n*len(CASES)*len(variants)*iters
    if len(keys)!=len(sample) or len(keys)!=expected_count: raise ValueError("missing/duplicate timing matrix")
    for t,w,c,k,i in keys:
        if not (0<=t<trials and 0<=w<n and c in CASES and k in variants and 0<=i<iters): raise ValueError("out of range observation")
    if any(not np.isfinite(r["elapsed_ns"]) or r["elapsed_ns"]<=0 for r in raw if "elapsed_ns" in r): raise ValueError("invalid duration")
    buckets=defaultdict(list);trial_buckets=defaultdict(list);all_buckets=defaultdict(list)
    for r in sample:
        key=(r["kernel"],r["case"]);all_buckets[key].append(r["elapsed_ns"])
        if r["window"] in group:
            buckets[key].append(r["elapsed_ns"]);trial_buckets[(r["trial"],*key)].append(r["elapsed_ns"])
    traces=[r for r in raw if r["type"]=="trace"]
    trace_map={(r["trial"],r["window"],r["case"],r["kernel"]):r for r in traces}
    if len(trace_map)!=trials*min(n,12)*len(CASES)*len(variants) or len(trace_map)!=len(traces): raise ValueError("trace matrix mismatch")
    for (t,w,c,k),row in trace_map.items():
        compare(trace_map[t,w,c,"reference"],row)
        if k!="reference" and row["allocation_calls"]!=0: raise ValueError("optimized allocation trace")
    matches={};diagnostics={}
    for k in variants:
        matches[k]={}
        for c in CASES:
            a=stats(buckets[k,c]);ref=stats(buckets["reference",c])
            ratios=[float(np.median(trial_buckets[t,"reference",c])/np.median(trial_buckets[t,k,c])) for t in range(trials)]
            matches[k][c]={"heldout_or_synthetic":a,"all_windows":stats(all_buckets[k,c]),
                            "median_speedup":ref["p50"]/a["p50"],"paired_trial_speedups":ratios,
                            "trial_median_ratio_bootstrap_95":bootstrap_trial_medians(ratios),
                            "throughput_proxy_windows_s":1e9/a["p50"]}
        trace=[r for r in raw if r["type"]=="trace" and r["kernel"]==k and r["case"]=="full"]
        if not trace or (k!="reference" and any(r["allocation_calls"]!=0 or r["allocated_bytes"]!=0 for r in trace)):
            raise ValueError("arena trace allocation failure")
        stages={s:float(np.median([r[s] for r in trace])) for s in ("normalization_ns","encoder_ns","shallow_head_ns","deep_ns","full_head_ns","decision_ns")}
        diagnostics[k]={"full_stage_median_ns":stages,"bottleneck_order":sorted(stages,key=stages.get,reverse=True),
                        "full_allocation_calls":trace[0]["allocation_calls"],"full_allocated_bytes":trace[0]["allocated_bytes"],
                        "full_peak_live_bytes":trace[0]["peak_live_bytes"],"workspace_bytes":0 if k=="reference" else info["workspace_bytes"],
                        "first_call":stats([r["elapsed_ns"] for r in raw if r["type"]=="first" and r["kernel"]==k and r["case"]=="full"]),
                        "locality_proxy":{str(v):stats([r["elapsed_ns"] for r in raw if r["type"]=="locality" and r["kernel"]==k and r["varied"]==v]) for v in (False,True)}}
    for k in variants[1:]:
        diagnostics[k]["alignment_microkernel_proxy"]={str(offset):stats([r["elapsed_ns"] for r in raw if r["type"]=="alignment" and r["kernel"]==k and r["offset_floats"]==offset]) for offset in (0,1)}
    batches=defaultdict(list)
    for r in raw:
        if r["type"]=="batch":batches[r["kernel"],r["size"],r["workers"],r["mixed"]].append(r["elapsed_ns"])
    batch_report=[]
    for (k,size,workers,mixed),times in sorted(batches.items()):
        if len(times)!=trials*5: raise ValueError("missing batch samples")
        a=stats(times)
        batch_report.append({"kernel":k,"size":size,"workers":workers,"mixed":mixed,"latency":a,"throughput_windows_s":size*1e9/a["p50"]})
    if set(memory)!=set(variants): raise ValueError("missing independent memory processes")
    for k,m in memory.items():
        if m["kernel"]!=k or (k!="reference" and (m["workspace_bytes"]!=info["workspace_bytes"] or m["allocation_calls"]!=0)): raise ValueError("invalid memory comparison")
    selected=min(variants[1:],key=lambda k:matches[k]["full"]["heldout_or_synthetic"]["p50"])
    speed=matches[selected]["full"]["median_speedup"]
    interval=matches[selected]["full"]["trial_median_ratio_bootstrap_95"]
    quality_pass=labels["official"] and all(abs(quality[k][c]-quality["reference"][c])<=QUALITY_GAP for k in variants for c in ("shallow","full"))
    target_pass=speed>=TARGET and interval is not None and interval[0]>=TARGET
    return {"schema":1,"host_binary_sha256":host["binary_sha256"],"official_data":labels["official"],"test_windows":test_n,
            "timed_windows":n,"heldout_timed_windows":len(real),"samples":len(sample),"trials":trials,"kernels":variants,
            "quality":quality,"quality_pass":bool(quality_pass),"timing":matches,"diagnostics":diagnostics,"independent_process_memory":memory,
            "batch":batch_report,"selected_explicit_kernel":selected if speed>1 else "reference",
            "fastest_candidate":selected,"target_speedup":TARGET,"measured_speedup":speed,"speedup_interval":interval,
            "target_pass":bool(target_pass),"release_gate_pass":bool(quality_pass and target_pass),
            "slower_full_candidates":[k for k in variants[1:] if matches[k]["full"]["median_speedup"]<1],
            "limitations":"Same host and model, original reference and variants in one generic binary; full path target. Three process trials are limited uncertainty evidence. Warm latency excludes IO and initialization. Batch includes allocation/thread launch and join. Process RSS includes runtime/model/workload. No hardware counters, no hard deadline or physical-device claims. Legacy/profiled runtime remains reference; optimized kernel explicit opt-run API only."}


def run(data,out,model,trials,iters,warm,compiler,flags):
    out.mkdir(parents=True,exist_ok=False)
    if hash_file(model)!=BASELINE_SHA: raise ValueError("qualified model hash mismatch")
    host=host_manifest(BIN,compiler,flags);write_json(out/"host.json",host)
    info=json.loads(subprocess.check_output([str(BIN),"opt-info"],text=True));write_json(out/"kernels.json",info)
    x,manifest=workload(data,per_class=16)
    manifest.update(trials=trials,iterations=iters,warmup=warm,model_sha256=hash_file(model))
    write_json(out/"workload.json",manifest)
    if data:
        tx,ty,ts,hashes=load_split(data,"test")
        if hashes!=manifest["source_manifest"]["test_files_sha256"]: raise ValueError("test file hash mismatch")
        source={"official":True,"test_source_hashes":hashes,"windows":[{"window":i,"label":int(ty[i]),"subject":int(ts[i]),"sha256":hash_window(x)} for i,x in enumerate(tx)]}
    else:
        tx=x;source={"official":False,"windows":[{"window":i,"label":0,"sha256":hash_window(w)} for i,w in enumerate(tx)]}
    write_json(out/"test_manifest.json",source)
    with tempfile.TemporaryDirectory() as tmp:
        b=Path(tmp)/"benchmark";t=Path(tmp)/"test"
        write_workload(b,x)
        # official set may contain duplicates; all original ordered windows are retained for parity.
        with t.open("w") as f:
            f.write(f"SFWORK1 {len(tx)}\n");np.savetxt(f,tx.reshape(len(tx),1152),fmt="%.9g")
        with open(out/"timings.jsonl","w") as stream:
            for trial in range(trials):
                subprocess.run([str(BIN),"opt-benchmark",str(model),str(b),str(warm),str(iters),str(trial)],stdout=stream,check=True)
        native(["opt-parity",model,t],out/"parity.jsonl")
        memory={}
        for k in ["reference",*info["kernels"]]:
            memory[k]=json.loads(subprocess.check_output([str(BIN),"opt-memory",str(model),str(b),k],text=True))
        write_json(out/"memory.json",memory)
    report=report_from(out);write_json(out/"report.json",report)
    print(json.dumps({k:report[k] for k in ("fastest_candidate","measured_speedup","speedup_interval","quality_pass","target_pass","release_gate_pass")}))
    hash_names=("host.json","kernels.json","workload.json","test_manifest.json","timings.jsonl","parity.jsonl","memory.json","report.json")
    write_json(out/"digests.json",{n:hash_file(out/n) for n in hash_names})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--model",type=Path,default=ROOT/"web/assets/har.sf")
    p.add_argument("--trials",type=int,default=3);p.add_argument("--iterations",type=int,default=5);p.add_argument("--warmup",type=int,default=2);p.add_argument("--compiler",default="g++");p.add_argument("--flags",default="-std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off")
    a=p.parse_args()
    if not (3<=a.trials<=10 and 1<=a.iterations<=50 and 1<=a.warmup<=20): p.error("invalid trial configuration")
    run(a.data,a.output,a.model,a.trials,a.iterations,a.warmup,a.compiler,a.flags)
