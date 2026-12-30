"""v0.4: fit on calibration subjects, select on different subjects, freeze, then test."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np
from data import load_split, macro_f1

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/siliconforge"
SEED = 2026
THRESHOLDS = np.linspace(0, 1, 21).tolist()
TEMPERATURES = sorted(set(np.geomspace(.1, 10, 81).tolist() + [1.]))
COVERAGE, GAP = .95, .01
ROUTES = ["abstain", "shallow", "full"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(*args):
    return [json.loads(line) for line in subprocess.check_output(
        [str(BIN), *map(str, args)], text=True).splitlines()]


def work(path, x):
    with open(path, "w") as f:
        f.write(f"SFWORK1 {len(x)}\n")
        np.savetxt(f, x.reshape(len(x), -1), fmt="%.9g")


def probe(model, path, temperature, repeats):
    rows = run("policy-probe", model, path, temperature, repeats)
    if [r["window"] for r in rows] != list(range(len(rows))):
        raise ValueError("probe order mismatch")
    p = {k: np.asarray([r[k] for r in rows]) for k in rows[0] if k != "window"}
    for k, v in p.items():
        if not np.isfinite(v).all() or ("_ns" in k and (v <= 0).any()):
            raise ValueError(f"invalid probe: {k}")
    return p


def probs(z, t):
    z = (z - z.max(axis=1, keepdims=True)) / t
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def reliability(z, y, t):
    p = probs(z, t)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    bins = []
    for i in range(10):
        m = (conf >= i/10) & ((conf < (i+1)/10) if i < 9 else (conf <= 1))
        bins.append({"lower": i/10, "upper": (i+1)/10, "n": int(m.sum()),
                     "accuracy": float(correct[m].mean()) if m.any() else None,
                     "confidence": float(conf[m].mean()) if m.any() else None})
    return {"nll": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()),
            "brier": float(np.square(p - np.eye(6)[y]).sum(axis=1).mean()),
            "ece": sum(b["n"]/len(y)*abs(b["accuracy"]-b["confidence"]) for b in bins if b["n"]),
            "bins": bins}


def fit(z, y):
    return min(TEMPERATURES, key=lambda t: (reliability(z, y, t)["nll"], abs(t-1), t))


def partition(subjects, labels, groups):
    train, val, test = (set(groups[k]) for k in ("train", "validation", "test"))
    if train & val or train & test or val & test or set(subjects) != train | val:
        raise ValueError("subject leakage")
    split = np.random.default_rng(SEED).permutation(sorted(val))
    group_sets = {"train": sorted(train), "calibration": sorted(split[:2].tolist()),
                  "selection": sorted(split[2:].tolist()), "test": sorted(test)}
    masks = {k: np.isin(subjects, v) for k, v in group_sets.items() if k != "test"}
    if any(set(labels[m]) != set(range(6)) for m in masks.values()):
        raise ValueError("missing activity in preregistered partition; no selection permitted")
    return group_sets, masks


def metrics(y, pred, route, cost, full):
    accepted = route != 0
    classes = []
    for c in range(6):
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        n = int((y == c).sum())
        classes.append({"class": c, "n": n, "precision": tp/max(1,tp+fp),
                        "recall": tp/max(1,tp+fn), "f1": 2*tp/max(1,2*tp+fp+fn),
                        "coverage": float(accepted[y == c].mean()) if n else None})
    return {"macro_f1": macro_f1(y,pred), "accepted_macro_f1": macro_f1(y[accepted],pred[accepted]) if accepted.any() else None,
            "coverage": float(accepted.mean()), "risk": float((pred[accepted]!=y[accepted]).mean()) if accepted.any() else None,
            "full_agreement": float((pred[accepted]==full[accepted]).mean()) if accepted.any() else None,
            "route_counts": {s:int((route==i).sum()) for i,s in enumerate(ROUTES)},
            "mean_ns": float(np.mean(cost)), "p95_ns": float(np.quantile(cost,.95)), "classes":classes}


def latency(p, key):
    return np.median(p[key],axis=1)


def confidence(p, t, margin=False):
    a = probs(p["shallow_logits"], t)
    if margin:
        a = np.sort(a,axis=1)
        return a[:,-1]-a[:,-2]
    return a.max(axis=1)


def sim(p,y,c,threshold,budget,profile):
    n=len(y)
    shallow,full = p["shallow_logits"].argmax(1),p["full_logits"].argmax(1)
    s,f = latency(p,"shallow_ns"),latency(p,"conditional_full_ns")
    route = np.where(c>=threshold,1,2)
    route = np.where(budget<profile["shallow_ns"],0,route)
    route = np.where((route==2)&((budget<profile["full_ns"])|(budget-s<profile["increment_ns"])),0,route)
    cost = np.where(budget<profile["shallow_ns"],0,np.where(route==2,f,s))
    miss = (cost>budget)
    route = np.where(miss,0,route)
    pred = np.where(route==1,shallow,np.where(route==2,full,-1))
    m=metrics(y,pred,route,cost,full)
    return dict(m,threshold=threshold,budget_ns=budget,simulated_misses=int(miss.sum()))


def select(p,y,t,profile,budgets,margin=False):
    c=confidence(p,t,margin)
    full=macro_f1(y,p["full_logits"].argmax(1))
    candidates=[sim(p,y,c,h,b,profile) for h in THRESHOLDS for b in budgets]
    for a in candidates:
        a["eligible"]=a["coverage"]>=COVERAGE and a["macro_f1"]>=full-GAP
        a["pareto"]=not any(b["mean_ns"]<=a["mean_ns"] and b["macro_f1"]>=a["macro_f1"] and b["coverage"]>=a["coverage"] and
                            (b["mean_ns"]<a["mean_ns"] or b["macro_f1"]>a["macro_f1"] or b["coverage"]>a["coverage"]) for b in candidates)
    good=[a for a in candidates if a["eligible"]]
    key=lambda a:(a["mean_ns"],-a["coverage"],-a["macro_f1"],a["threshold"],a["budget_ns"])
    # Keep the best diagnostic if no policy qualifies; release recommendation is fixed full.
    chosen=min(good,key=key) if good else min(candidates,key=lambda a:(-a["coverage"],-a["macro_f1"],a["mean_ns"],a["threshold"],a["budget_ns"]))
    return {"selection_full_f1":full,"qualified":bool(good),"chosen":chosen,"candidates":candidates}


def cost_profile(p):
    s=float(np.quantile(p["shallow_ns"],.95))
    f=float(np.quantile(p["conditional_full_ns"],.95))
    d=float(np.quantile(p["deep_increment_ns"],.95))
    # Full includes the shallow calculation; preserve both total and incremental checks.
    f=max(f,s+1,d)
    d=max(1,d,f-s)
    rng=np.random.default_rng(SEED)
    stages={}
    for k in ("shallow_ns","forced_full_ns","conditional_full_ns","shared_ns","shallow_head_ns","deep_increment_ns"):
        a=p[k]; a=np.median(a,axis=1) if a.ndim==2 else a
        samples=[float(np.median(rng.choice(a,len(a),replace=True))) for _ in range(200)]
        stages[k]={"p50_ns":float(np.median(a)),"p95_ns":float(np.quantile(a,.95)),
                   "window_bootstrap_median_95_ns":np.quantile(samples,[.025,.975]).tolist()}
    return {"shallow_ns":s,"full_ns":f,"increment_ns":d,"stages":stages}


def replay(row, frozen, profile):
    b=frozen["budget_ns"]
    s=row["shallow_confidence"]
    if b<profile["shallow_ns"]: reason,route="below_shallow_budget","abstain"
    elif row["post_shallow_ns"]>b: reason,route="deadline_exceeded","abstain"
    elif s is None: raise ValueError("missing shallow confidence")
    elif s>=frozen["threshold"]: reason,route="confident_shallow","shallow"
    elif b<profile["full_ns"]: reason,route="below_full_budget","abstain"
    elif row["remaining_ns"]<profile["increment_ns"]: reason,route="below_remaining_budget","abstain"
    else: reason,route="deep_fallback","full"
    if route!="abstain" and row["compute_attempted"] and row["elapsed_ns"]>b:
        reason,route="deadline_exceeded","abstain"
    return route,reason


def main(root,out,model):
    out.mkdir(parents=True,exist_ok=False)
    evidence=json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
    if digest(model)!=evidence["graph_sha256"]: raise ValueError("model digest mismatch")
    x,y,sub,hashes=load_split(root,"train")
    if hashes!={k:v for k,v in evidence["sha256"].items() if k.startswith("train/")}: raise ValueError("train hash mismatch")
    groups,masks=partition(sub,y,evidence["subjects"])
    tokens=model.read_text().split()
    stats=np.array(tokens[1:19],float)
    tr=x[masks["train"]]
    expect=np.r_[tr.mean(axis=(0,2),dtype=np.float64),np.maximum(tr.std(axis=(0,2),dtype=np.float64),1e-6)].astype(np.float32)
    np.testing.assert_allclose(stats,expect,rtol=1e-6,atol=1e-8)
    manifest={"model_sha256":digest(model),"groups":groups,"training_source_hashes":hashes,
              "test_expected_hashes":{k:v for k,v in evidence["sha256"].items() if k.startswith("test/")},
              "class_counts":{k:np.bincount(y[m],minlength=6).tolist() for k,m in masks.items()},
              "normalization_train_only":True,"seed":SEED,"thresholds":THRESHOLDS,
              "temperature_grid":TEMPERATURES,"budget_multipliers":[0,.75,1, "midpoint","full","1.5full","3full"],
              "coverage_floor":COVERAGE,"maximum_f1_gap":GAP,"minimum_each_route_fraction":.05}
    write(out/"protocol.json",manifest)
    with tempfile.TemporaryDirectory() as tmp:
        cal,sel,te=(Path(tmp)/k for k in ("cal","sel","test"))
        work(cal,x[masks["calibration"]]);work(sel,x[masks["selection"]])
        cy,sy=y[masks["calibration"]],y[masks["selection"]]
        cp=probe(model,cal,1,2)
        temp=fit(cp["shallow_logits"],cy); deep_temp=fit(cp["full_logits"],cy)
        cp_scaled=probe(model,cal,temp,3);sp=probe(model,sel,temp,3)
        for k in ("shallow_logits","full_logits"): np.testing.assert_array_equal(cp[k],cp_scaled[k])
        cp=cp_scaled
        for name,p,labels,subjects in (("calibration",cp,cy,sub[masks["calibration"]]),("selection",sp,sy,sub[masks["selection"]])):
            with open(out/(name+"_observations.jsonl"),"w") as stream:
                for i in range(len(labels)):
                    stream.write(json.dumps({"window":i,"label":int(labels[i]),"subject":int(subjects[i]),
                                             **{k:v[i].tolist() for k,v in p.items()}},allow_nan=False)+"\n")
        calibration={"shallow_temperature":temp,"deep_diagnostic_temperature":deep_temp}
        for name,p,labels in (("calibration",cp,cy),("selection",sp,sy)):
            calibration[name]={k:{"raw":reliability(p[k+"_logits"],labels,1),
                                 "scaled":reliability(p[k+"_logits"],labels,temp if k=="shallow" else deep_temp)}
                               for k in ("shallow","full")}
        write(out/"calibration.json",calibration)
        profile=cost_profile(cp);identity=run("profile-id",model)[0]
        profile.update(identity,created_epoch=int(time.time()),ttl_seconds=3600,units="ns")
        profile_path=out/"profile.sfcost"
        profile_path.write_text("SFCOST1 {model_sha256} {host_sha256} {binary_sha256} ns {created_epoch} {ttl_seconds} {shallow_ns:.17g} {full_ns:.17g} {increment_ns:.17g}\n".format(**profile))
        write(out/"profile.json",profile)
        s,f=profile["shallow_ns"],profile["full_ns"]
        budgets=sorted(set([0,.75*s,s*1.000001,(s+f)/2,f*1.000001,1.5*f,3*f]))
        # Convert to milliseconds and back once, matching native parsing.
        budgets=[float(str(b/1e6))*1e6 for b in budgets]
        sweep=select(sp,sy,temp,profile,budgets);margin=select(sp,sy,temp,profile,budgets,True)
        write(out/"sweep.json",{"confidence":sweep,"margin":margin,"budgets_ns":budgets})
        frozen={"threshold":sweep["chosen"]["threshold"],"budget_ns":sweep["chosen"]["budget_ns"],
                "temperature":temp,"selection_qualified":sweep["qualified"],
                "fallback_if_unqualified":"forced_full",
                "calibration_observations_sha256":digest(out/"calibration_observations.jsonl"),
                "selection_observations_sha256":digest(out/"selection_observations.jsonl"),"margin_threshold":margin["chosen"]["threshold"],
                "margin_budget_ns":margin["chosen"]["budget_ns"],"profile_sha256":digest(profile_path),
                **{k+"_json_sha256":digest(out/(k+".json")) for k in ("protocol","calibration","sweep","profile")}}
        write(out/"frozen.json",frozen)
        frozen_sha=digest(out/"frozen.json")
        print("Policy frozen before opening official test:",frozen_sha,flush=True)
        tx,ty,ts,th=load_split(root,"test")
        if th!=manifest["test_expected_hashes"] or set(ts)!=set(groups["test"]) or set(ty)!=set(range(6)):
            raise ValueError("test source/group mismatch")
        work(te,tx)
        tp=probe(model,te,temp,3)
        rows=run("policy-batch",model,te,profile_path,frozen["threshold"],frozen["budget_ns"]/1e6,temp)
        if len(rows)!=len(ty): raise ValueError("native row count mismatch")
        ysh,yf=tp["shallow_logits"].argmax(1),tp["full_logits"].argmax(1)
        st,ct,ft=(latency(tp,k) for k in ("shallow_ns","conditional_full_ns","forced_full_ns"))
        for i,r in enumerate(rows):
            if r["window"]!=i or r["profile_sha256"]!=frozen["profile_sha256"] or replay(r,frozen,profile)!=(r["route"],r["reason"]):
                raise ValueError(f"native replay mismatch at {i}: {r}")
            expected=None if r["route"]=="abstain" else int(ysh[i] if r["route"]=="shallow" else yf[i])
            if r["label"]!=expected: raise ValueError("native prediction mismatch")
            r.update(subject=int(ts[i]),expected=int(ty[i]),shallow_label=int(ysh[i]),full_label=int(yf[i]),
                     shallow_ns=float(st[i]),conditional_full_ns=float(ct[i]),
                     forced_full_ns=float(ft[i]))
        with open(out/"replay.jsonl","w") as stream:
            for row in rows: stream.write(json.dumps(row,allow_nan=False)+"\n")
        route=np.array([ROUTES.index(r["route"]) for r in rows])
        pred=np.array([-1 if r["label"] is None else r["label"] for r in rows])
        actual=metrics(ty,pred,route,np.array([r["elapsed_ns"] for r in rows]),yf)
        shallow=metrics(ty,ysh,np.ones(len(ty),int),latency(tp,"shallow_ns"),yf)
        full=metrics(ty,yf,np.full(len(ty),2),latency(tp,"forced_full_ns"),yf)
        random=np.random.default_rng(SEED).permutation(route)
        rnd=metrics(ty,np.where(random==1,ysh,np.where(random==2,yf,-1)),random,
                    np.where(random==1,latency(tp,"shallow_ns"),np.where(random==2,latency(tp,"conditional_full_ns"),0)),yf)
        stress=[]
        for b in (0,.75*s,s):
            rr=run("policy-batch",model,te,profile_path,frozen["threshold"],b/1e6,temp)
            stress.append({"budget_ns":b,"route_counts":{k:sum(r["route"]==k for r in rr) for k in ROUTES},
                           "deadline_misses":sum(r["deadline_miss"] for r in rr)})
        mix=min(actual["route_counts"][k]/len(ty) for k in ("shallow","full"))>=.05
        quality=actual["macro_f1"]>=full["macro_f1"]-GAP
        coverage=actual["coverage"]>=COVERAGE
        report={"frozen_sha256":frozen_sha,"test_source_hashes":th,"test_n":len(ty),"test_class_counts":np.bincount(ty,minlength=6).tolist(),
                "adaptive":actual,"fixed_shallow":shallow,"fixed_full":full,"random_matched_route_simulation":rnd,
                "margin_simulation":sim(tp,ty,confidence(tp,temp,True),frozen["margin_threshold"],frozen["margin_budget_ns"],profile),
                "deadline_misses":sum(r["deadline_miss"] for r in rows),"stress":stress,
                "coverage_floor_pass":coverage,"quality_pass":quality,"nontrivial_mix":mix,
                "f1_gap_percentage_points":100*(full["macro_f1"]-actual["macro_f1"]),
                "adaptive_advantage_demonstrated":bool(frozen["selection_qualified"] and coverage and quality and mix and actual["mean_ns"]<full["mean_ns"]),
                "recommendation":"adaptive_candidate" if frozen["selection_qualified"] and coverage and quality and mix and actual["mean_ns"]<full["mean_ns"] else "fixed_path_baseline",
                "limitations":"Warm in-process Linux host only; no hard real-time guarantee. Random comparator matches route counts, not exactly observed cost; simulations exclude overhead on pre-rejection. Deep temperature is diagnostic; runtime uses shallow temperature for both exits."}
        write(out/"report.json",report)
        print(json.dumps({k:report[k] for k in ("quality_pass","coverage_floor_pass","nontrivial_mix","recommendation","deadline_misses")}))
        if digest(out/"frozen.json")!=frozen_sha: raise ValueError("frozen policy changed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=ROOT/"web/assets/har.sf")
    a=parser.parse_args()
    main(a.data,a.output,a.model)
