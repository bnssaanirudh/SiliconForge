"""Reproducible native in-process benchmark, with independent process trials."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import shlex
import subprocess
import sys
import csv

import numpy as np
from data import load_split
from prepare_har import SHA256 as ARCHIVE_SHA

ROOT = Path(__file__).resolve().parents[1]
CASES = ("forced_shallow", "forced_full", "auto_accept", "auto_deep_candidate",
         "auto_pre_reject", "auto_post_candidate")
BASELINE_SHA = "03668711bca42e1b3a479683fab767b052746a2ef408f5a1e88887ed381983a8"
REGRESSION_WARNING_RATIO = 1.10
TIMER_WARNING_MULTIPLE = 20
SCHEMA = 1


def hash_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def hash_window(window):
    return sha256(np.ascontiguousarray(window, dtype="<f4").tobytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True)+"\n")


def workload(data_root, seed=2026, per_class=8):
    """Distinct, fixed stimulus families and optional verified held-out UCI HAR rows."""
    rng = np.random.default_rng(seed)
    rows, metadata, seen = [], [], set()

    def add(x, source, **meta):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (9, 128) or not np.isfinite(x).all():
            raise ValueError("malformed workload window")
        checksum = hash_window(x)
        if checksum in seen:
            raise ValueError("duplicate workload content")
        seen.add(checksum)
        rows.append(x)
        metadata.append(dict(source=source, sha256=checksum, **meta))

    t = np.arange(128)/128
    for i in range(3):
        add(rng.normal(0, .01*(i+1), (9, 128)), "synthetic_low_motion", stimulus=i)
    for i in range(3):
        add(np.sin(2*np.pi*(i+3)*t[None,:]+np.arange(9)[:,None]) +
            rng.normal(0, .03, (9,128)), "synthetic_high_motion", stimulus=i)
    for i in range(3):
        add(rng.uniform(-32*(i+1), 32*(i+1), (9,128)), "synthetic_extreme", stimulus=i)
    source_manifest = None
    if data_root is not None:
        x, y, subjects, checksums = load_split(data_root, "test")
        evidence = json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
        if checksums != {k:v for k,v in evidence["sha256"].items() if k.startswith("test/")}:
            raise ValueError("held-out files differ from qualified source manifest")
        if set(subjects) != set(evidence["subjects"]["test"]):
            raise ValueError("unexpected held-out subjects")
        for c in range(6):
            for j in rng.choice(np.flatnonzero(y==c), per_class, replace=False):
                add(x[j], "uci_har_held_out", original_test_index=int(j),
                    activity=int(y[j]), anonymous_subject=int(subjects[j]))
        source_manifest = {"dataset":"UCI HAR", "archive_sha256_expected":ARCHIVE_SHA,
                           "test_files_sha256":checksums, "partition":"official_test",
                           "split_fingerprint":sha256(np.asarray(subjects,dtype="<i8").tobytes()+np.asarray(y,dtype="<i8").tobytes()).hexdigest()}
    order = rng.permutation(len(rows))
    arr = np.stack([rows[i] for i in order])
    manifests = [dict(window=j, **metadata[i]) for j,i in enumerate(order)]
    return arr, {"schema":SCHEMA, "seed":seed, "per_class":per_class if data_root is not None else 0,
                 "source_manifest":source_manifest, "windows":manifests,
                 "source_counts":dict(Counter(m["source"] for m in manifests))}


def write_workload(path, windows):
    if windows.ndim != 3 or windows.shape[1:] != (9,128) or not np.isfinite(windows).all():
        raise ValueError("invalid workload array")
    if len({hash_window(x) for x in windows}) != len(windows):
        raise ValueError("duplicate workload")
    with path.open("w") as stream:
        stream.write(f"SFWORK1 {len(windows)}\n")
        np.savetxt(stream, windows.reshape(-1,1152), fmt="%.9g")


def optional_read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return None


def command(args):
    try:
        return subprocess.check_output(args, cwd=ROOT, stderr=subprocess.DEVNULL,
                                       text=True, timeout=10).strip()
    except (OSError,subprocess.SubprocessError):
        return None


def package(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def host_manifest(binary, compiler, flags):
    cpuinfo=optional_read("/proc/cpuinfo") or ""
    model=next((l.split(":",1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name") and ":" in l),None)
    meminfo=optional_read("/proc/meminfo") or ""
    available=next((l.split(":",1)[1].strip() for l in meminfo.splitlines() if l.startswith("MemAvailable:")),None)
    affinity=None
    if hasattr(os,"sched_getaffinity"):
        try:affinity=sorted(os.sched_getaffinity(0))
        except OSError:pass
    actual_compiler=optional_read(ROOT/"build/compiler.txt")
    actual_flags=optional_read(ROOT/"build/flags.txt")
    recorded_binary=optional_read(ROOT/"build/binary_sha256.txt")
    if actual_compiler != compiler or actual_flags != flags or recorded_binary != hash_file(binary):
        raise ValueError("compiler/flags/binary differ from recorded build; rebuild with make clean && make")
    boot=optional_read("/proc/sys/kernel/random/boot_id")
    session=sha256((platform.node()+":"+boot).encode()).hexdigest() if boot else None
    return {"schema":SCHEMA,"host_session_sha256":session,"os":platform.platform(),"kernel":platform.release(),
            "architecture":platform.machine(),"cpu_model":model,"logical_cpus":os.cpu_count(),
            "affinity":affinity,"cpu_frequency_khz":optional_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            "available_memory":available,"cgroup_cpu_max":optional_read("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_max":optional_read("/sys/fs/cgroup/memory.max"),
            "compiler":compiler,"compiler_version":command([compiler,"--version"]),
            "compiler_flags":flags,"target_triple":command([compiler,"-dumpmachine"]),
            "explicit_isa_flags":[f for f in shlex.split(flags) if f.startswith("-m")],
            "python":platform.python_version(),"numpy":np.__version__,
            "torch":package("torch"),"onnxruntime":package("onnxruntime"),
            "binary_sha256":hash_file(binary),"git_commit":command(["git","rev-parse","HEAD"]),
            "git_dirty":bool(command(["git","status","--porcelain"])),
            "ci_run":os.getenv("GITHUB_RUN_ID"),"ci_runner_os":os.getenv("RUNNER_OS"),
            "ci_runner_arch":os.getenv("RUNNER_ARCH"),
            "execution_model":"shared host; frequency and affinity are observations, not controls"}


def stats(values):
    """Linear-interpolation percentiles, MAD, no outlier removal."""
    a=np.asarray(values,dtype=np.float64)
    if not len(a) or not np.isfinite(a).all() or (a<=0).any():
        raise ValueError("invalid timing data")
    m=float(np.median(a))
    # CI computed over independent per-process medians elsewhere, not individual correlated timings.
    return {"count":len(a),"min":float(a.min()),"max":float(a.max()),
            **{f"p{p}":float(np.percentile(a,p,method="linear")) for p in (50,90,95,99)},
            "mad":float(np.median(np.abs(a-m))),"small_sample_warning":len(a)<30}


def bootstrap_trial_medians(values,seed=2026):
    a=np.asarray(values,dtype=np.float64)
    if len(a)<3:return None
    rng=np.random.default_rng(seed)
    samples=np.median(rng.choice(a,size=(2000,len(a)),replace=True),axis=1)
    return [float(x) for x in np.percentile(samples,[2.5,97.5],method="linear")]


def validate_records(records, windows, warmup, iterations, trials):
    meta=[r for r in records if r["type"]=="meta"]
    sample=[r for r in records if r["type"]=="sample"]
    first=[r for r in records if r["type"]=="first_path_call"]
    trace=[r for r in records if r["type"]=="trace"]
    if len(meta)!=trials or len(sample)!=trials*windows*iterations*len(CASES) or len(first)!=trials*len(CASES) or len(trace)!=trials*windows*len(CASES):
        raise ValueError("incorrect benchmark record count")
    if sorted(r["trial"] for r in meta)!=list(range(trials)):
        raise ValueError("incorrect trial identifiers")
    for r in meta:
        if (r["windows"],r["warmup"],r["iterations"],r["schema"])!=(windows,warmup,iterations,SCHEMA):
            raise ValueError("mismatched benchmark metadata")
        if r["clock_period_ns"]<=0 or r["weight_bytes"]<=0 or r["timer_pair_median_ns"]<0:
            raise ValueError("invalid clock or memory metadata")
    expected={(t,w,i,c) for t in range(trials) for w in range(windows) for i in range(iterations) for c in CASES}
    if {(r["trial"],r["window"],r["iteration"],r["case"]) for r in sample}!=expected:
        raise ValueError("missing or duplicated sample key")
    tracekeys={(t,w,c) for t in range(trials) for w in range(windows) for c in CASES}
    if {(r["trial"],r["window"],r["case"]) for r in trace}!=tracekeys:
        raise ValueError("missing or duplicated trace key")
    if {(r["trial"],r["case"]) for r in first}!={(t,c) for t in range(trials) for c in CASES}:
        raise ValueError("missing or duplicated first-path key")
    route_map={}
    expected_routes={"forced_shallow":{"shallow"},"forced_full":{"full"},"auto_accept":{"shallow"},
                     "auto_deep_candidate":{"full","shallow"},"auto_pre_reject":{"abstain"},
                     "auto_post_candidate":{"abstain","shallow"}}
    for r in sample+first:
        if not np.isfinite(r["elapsed_ns"]) or r["elapsed_ns"]<=0:
            raise ValueError("invalid elapsed time")
        if r["route"] not in expected_routes[r["case"]] or ((r["label"] is None)!=(r["route"]=="abstain")):
            raise ValueError("invalid route result")
        key=(r["trial"],r["window"],r["case"])
        rv=(r["route"],r["reason"])
        if key in route_map and route_map[key]!=rv:raise ValueError("nonrepeatable route")
        route_map[key]=rv
    for r in trace:
        if (r["route"],r["reason"])!=route_map[(r["trial"],r["window"],r["case"])]:
            raise ValueError("trace route mismatch")
        if r["allocation_calls"]!=r["deallocation_calls"] or r["live_bytes"]!=0 or not 0<=r["peak_live_bytes"]<=r["allocated_bytes"]:
            raise ValueError("scratch allocation imbalance")
        for k in ("normalization_ns","encoder_ns","shallow_head_ns","deep_ns","full_head_ns","decision_ns"):
            if not np.isfinite(r[k]) or r[k]<0: raise ValueError("invalid diagnostic timing")
    return meta,sample,first,trace


def summarize(records, manifest, config):
    n=len(manifest["windows"])
    meta,samples,first,traces=validate_records(records,n,config["warmup"],config["iterations"],config["trials"])
    groups=defaultdict(list); trialgroups=defaultdict(list); memory=defaultdict(list)
    indexed={}
    for r in samples:
        # Split reported samples by actual route and stimulus class.
        source=manifest["windows"][r["window"]]["source"]
        for subgroup in ("all",source):
            key=(r["case"],r["route"],subgroup);groups[key].append(r["elapsed_ns"])
            trialgroups[(*key,r["trial"])].append(r["elapsed_ns"])
        indexed[(r["trial"],r["window"],r["iteration"],r["case"])]=r
    for r in traces:
        memory[(r["case"],r["route"])].append(r)
    results=[]
    for key,val in sorted(groups.items()):
        case,route,source=key
        trialmedians=[statistics.median(trialgroups[(*key,t)]) for t in range(config["trials"]) if (*key,t) in trialgroups]
        d=stats(val)
        d.update({"case":case,"route":route,"source":source,"trial_medians_ns":trialmedians,
                  "bootstrap_trial_median_95pct_ns":bootstrap_trial_medians(trialmedians),
                  "timer_dominated_warning":d["p50"]<TIMER_WARNING_MULTIPLE*max(r["timer_pair_median_ns"] for r in meta),
                  "noisy_trial_warning":max(trialmedians)/min(trialmedians)>1.5})
        results.append(d)
    # Same window, same trial, same measured iteration. Do not pretend candidate cases always follow their requested branch.
    pairs=[]
    for a,b,routea,routeb in [
        ("forced_full","forced_shallow","full","shallow"),
        ("auto_accept","forced_shallow","shallow","shallow"),
        ("auto_deep_candidate","forced_full","full","full"),
        ("auto_post_candidate","auto_pre_reject","abstain","abstain")]:
        for source in ("all",*manifest["source_counts"]):
            by_trial=defaultdict(list)
            skipped=0
            for (t,w,i,k),r in indexed.items():
                if k!=a or (source!="all" and manifest["windows"][w]["source"]!=source):continue
                v=indexed[(t,w,i,b)]
                if (r["route"],v["route"])!=(routea,routeb):skipped+=1;continue
                by_trial[t].append(r["elapsed_ns"]/v["elapsed_ns"])
            vals=[v for values in by_trial.values() for v in values]
            med=[statistics.median(v) for v in by_trial.values()]
            pairs.append({"numerator":a,"denominator":b,"source":source,"paired_samples":len(vals),
                          "excluded_route_mismatches":skipped,"median_ratio":statistics.median(vals) if vals else None,
                          "bootstrap_trial_median_95pct_ratio":bootstrap_trial_medians(med)})
    diag=[]
    for (case,route),rs in sorted(memory.items()):
        stage={k:statistics.median([r[k] for r in rs]) for k in ("normalization_ns","encoder_ns","shallow_head_ns","deep_ns","full_head_ns","decision_ns")}
        diag.append({"case":case,"route":route,"diagnostic_samples":len(rs),"median_stage_ns":stage,
                     "max_scratch_peak_live_bytes":max(r["peak_live_bytes"] for r in rs),
                     "max_scratch_allocation_calls":max(r["allocation_calls"] for r in rs),
                     "max_scratch_allocated_bytes":max(r["allocated_bytes"] for r in rs),
                     "all_scratch_released":all(r["live_bytes"]==0 for r in rs)})
    return {"schema":SCHEMA,"status":"passed_schema_and_execution","config":config,
            "timing_unit":"nanoseconds","scope":"steady-clock executor call only; includes normalization and result confidence; excludes file parsing, model loading, output and diagnostic instrumentation",
            "percentile_method":"linear (n-1) interpolation","bootstrap":"2000 resamples of independent process trial medians; exploratory with few trials",
            "noise_policy":"retain every sample; flag noisy trials and timer-dominated groups; no post-hoc exclusion",
            "first_path_call_not_cold_start":first,"meta":meta,"groups":results,"paired_ratios":pairs,"diagnostics":diag,
            "warnings":["Policy costs are illustrative, not a measured admission profile.",
                        "First call per path shares process state; not a cold-start benchmark.",
                        "Scratch counts cover actual allocator calls for engine FP32 vectors only; fixed stack arrays and other process allocations excluded.",
                        "RSS includes benchmark buffers and process runtime; not inference-only memory.",
                        "Forced full/shallow ratio compares different amounts of computation, NOT optimized-versus-scalar speedup.",
                        "No same-host previous baseline supplied; do not infer performance regression or speedup."]}


def compare_baseline(current, current_host, baseline_dir):
    old=json.loads((baseline_dir/"report.json").read_text())
    oldhost=json.loads((baseline_dir/"host.json").read_text())
    if old["config"]["host_manifest_sha256"]!=hash_file(baseline_dir/"host.json"):
        raise ValueError("baseline host manifest digest mismatch")
    if old["raw_sha256"]!=hash_file(baseline_dir/"raw.jsonl"):
        raise ValueError("baseline raw artifact digest mismatch")
    if not current_host["host_session_sha256"] or current_host["host_session_sha256"]!=oldhost.get("host_session_sha256"):
        raise ValueError("baseline is not from the same observed host session")
    for key in ("architecture","cpu_model","affinity","cgroup_cpu_max","compiler_version","compiler_flags","target_triple","explicit_isa_flags"):
        if current_host[key]!=oldhost.get(key):raise ValueError(f"mismatched comparator host field: {key}")
    for key in ("warmup","iterations","trials","seed","model_sha256","workload_manifest_sha256"):
        if current["config"][key]!=old["config"][key]:raise ValueError(f"mismatched comparator config: {key}")
    oldrows={(r["case"],r["route"],r["source"]):r for r in old["groups"]}
    rows=[]
    for r in current["groups"]:
        key=(r["case"],r["route"],r["source"])
        if key not in oldrows:
            rows.append({"key":key,"status":"unmatched_route_group"});continue
        prev=oldrows[key]
        if r["count"]!=prev["count"]:
            rows.append({"key":key,"status":"unmatched_count"});continue
        ratio=r["p50"]/prev["p50"]
        rows.append({"key":key,"median_ratio_current_over_baseline":ratio,
                     "warning":ratio>REGRESSION_WARNING_RATIO,
                     "status":"noisy_comparison" if r["noisy_trial_warning"] or prev["noisy_trial_warning"] or r["timer_dominated_warning"] or prev["timer_dominated_warning"] else "exploratory_same_host"})
    return {"baseline_report_sha256":hash_file(baseline_dir/"report.json"),"baseline_commit":oldhost["git_commit"],"rows":rows}


def write_csv(path, rows, manifest):
    fields=["trial","window","source","iteration","case","route","reason","elapsed_ns","label"]
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            if r["type"]=="sample":writer.writerow(dict(r,source=manifest["windows"][r["window"]]["source"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--data",type=Path)
    choice.add_argument("--synthetic-only",action="store_true")
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--iterations",type=int,default=8)
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--per-class",type=int,default=8)
    p.add_argument("--baseline",type=Path,help="Optional verified same-host previous run")
    p.add_argument("--compiler",default="c++")
    p.add_argument("--flags",default="-std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off")
    a=p.parse_args()
    if not (1<=a.warmup<=100 and 1<=a.iterations<=100 and 2<=a.trials<=12 and 1<=a.per_class<=64):
        p.error("invalid bounded benchmark config")
    if hash_file(a.model)!=BASELINE_SHA:raise ValueError("benchmark requires pinned qualified graph")
    binary=ROOT/"build/siliconforge"
    host=host_manifest(binary,a.compiler,a.flags)
    windows,manifest=workload(a.data,a.seed,a.per_class)
    a.output.mkdir(parents=True,exist_ok=False)
    data=a.output/"workload.sfw";write_workload(data,windows)
    manifest["serialized_workload_sha256"]=hash_file(data)
    write_json(a.output/"workload_manifest.json",manifest)
    write_json(a.output/"host.json",host)
    config={"warmup":a.warmup,"iterations":a.iterations,"trials":a.trials,
            "seed":a.seed,"model_sha256":BASELINE_SHA,"host_manifest_sha256":hash_file(a.output/"host.json"),
            "workload_manifest_sha256":hash_file(a.output/"workload_manifest.json"),
            "regression_warning_ratio":REGRESSION_WARNING_RATIO}
    records=[]
    with (a.output/"raw.jsonl").open("w") as raw:
        for t in range(a.trials):
            # Separate processes with same CPU/OS; benchmark timing starts inside C++.
            r=subprocess.run([str(binary),"benchmark",str(a.model),str(data),str(a.warmup),str(a.iterations),str(t)],
                             check=True,capture_output=True,text=True,timeout=300)
            for line in r.stdout.splitlines():
                row=json.loads(line);records.append(row);raw.write(json.dumps(row,allow_nan=False)+"\n")
            print(f"completed benchmark trial {t+1}/{a.trials}",flush=True)
    report=summarize(records,manifest,config)
    write_csv(a.output/"raw_samples.csv",records,manifest)
    report["raw_sha256"]=hash_file(a.output/"raw.jsonl")
    report["raw_csv_sha256"]=hash_file(a.output/"raw_samples.csv")
    if a.baseline:
        report["regression_comparison"]=compare_baseline(report,host,a.baseline)
        report["warnings"].pop()
    else:
        report["regression_comparison"]=None
    write_json(a.output/"report.json",report)
    print(json.dumps({"status":report["status"],"windows":len(windows),"samples":sum(r["type"]=="sample" for r in records),"scope":report["scope"]},indent=2))


if __name__=="__main__":
    main()
