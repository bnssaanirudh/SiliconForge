"""Independent benchmark artifact verification using stdlib statistics and raw data."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

CASES={"forced_shallow","forced_full","auto_accept","auto_deep_candidate","auto_pre_reject","auto_post_candidate"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory):
    report=json.loads((directory/"report.json").read_text())
    host=json.loads((directory/"host.json").read_text())
    manifest=json.loads((directory/"workload_manifest.json").read_text())
    config=report["config"]
    assert report["status"]=="passed_schema_and_execution" and report["schema"]==1
    for name,key in [("host.json","host_manifest_sha256"),("workload_manifest.json","workload_manifest_sha256")]:
        assert digest(directory/name)==config[key]
    assert digest(directory/"raw.jsonl")==report["raw_sha256"]
    assert digest(directory/"raw_samples.csv")==report["raw_csv_sha256"]
    assert host["binary_sha256"] and host["compiler_version"] and host["architecture"]
    windows=manifest["windows"]
    assert [w["window"] for w in windows]==list(range(len(windows)))
    assert len({w["sha256"] for w in windows})==len(windows)
    rows=[json.loads(l) for l in (directory/"raw.jsonl").read_text().splitlines()]
    samples=[r for r in rows if r["type"]=="sample"]
    traces=[r for r in rows if r["type"]=="trace"]
    first=[r for r in rows if r["type"]=="first_path_call"]
    meta=[r for r in rows if r["type"]=="meta"]
    assert len(samples)==config["trials"]*len(windows)*config["iterations"]*len(CASES)
    assert len(traces)==config["trials"]*len(windows)*len(CASES)
    assert len(meta)==config["trials"]
    assert len(first)==config["trials"]*len(CASES)
    assert len({(r["trial"],r["window"],r["iteration"],r["case"]) for r in samples})==len(samples)
    group=defaultdict(list);route={}
    for r in samples:
        assert math.isfinite(r["elapsed_ns"]) and r["elapsed_ns"]>0
        assert r["case"] in CASES and 0<=r["window"]<len(windows)
        for src in ("all",windows[r["window"]]["source"]):
            group[(r["case"],r["route"],src)].append(r["elapsed_ns"])
        k=(r["trial"],r["window"],r["case"]);v=r["route"],r["reason"]
        assert route.setdefault(k,v)==v
        assert (r["label"] is None)==(r["route"]=="abstain")
    for r in traces:
        assert r["allocation_calls"]==r["deallocation_calls"] and r["live_bytes"]==0
        assert (r["route"],r["reason"])==route[(r["trial"],r["window"],r["case"])]
        # Real vector payload sizes: norm 9*128, shallow encoder 16*128, deep 32*128, avg 16/32.
        if r["reason"]=="below_shallow_budget":expected=(1,4608)
        elif r["reason"] in {"forced_shallow","confident_shallow","below_full_budget"}:expected=(3,12864)
        elif r["reason"]=="forced_full":expected=(4,29312)
        else:expected=(5,29312)
        assert r["allocation_calls"]==expected[0] and r["peak_live_bytes"]==expected[1],r
    assert len(report["groups"])==len(group)
    checks=0
    for r in report["groups"]:
        arr=group[(r["case"],r["route"],r["source"])]
        assert r["count"]==len(arr)
        assert r["min"]==min(arr) and r["max"]==max(arr)
        med=statistics.median(arr)
        assert math.isclose(med,r["p50"],rel_tol=1e-12)
        assert math.isclose(statistics.median(abs(x-med) for x in arr),r["mad"],rel_tol=1e-12)
        if len(arr)>1:
            # Exclusive endpoint behavior not used: inclusive matches NumPy linear interpolation.
            q=statistics.quantiles(arr,n=100,method="inclusive")
            for p in (90,95,99):
                assert math.isclose(q[p-1],r[f"p{p}"],rel_tol=1e-10,abs_tol=1e-8)
        checks+=1
    with (directory/"raw_samples.csv").open() as f:
        csvrows=list(csv.DictReader(f))
    assert len(csvrows)==len(samples)
    for r,s in zip(csvrows,samples):
        for k in ("trial","window","iteration"):assert int(r[k])==s[k]
        for k in ("case","route","reason"):assert r[k]==s[k]
        assert float(r["elapsed_ns"])==s["elapsed_ns"]
        assert r["source"]==windows[s["window"]]["source"]
    result={"status":"passed","samples":len(samples),"trace_records":len(traces),"statistics_groups_verified":checks,
            "data_sources":manifest["source_counts"],"artifact_report_sha256":digest(directory/"report.json")}
    (directory/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path)
    print(json.dumps(verify(p.parse_args().directory),indent=2))
