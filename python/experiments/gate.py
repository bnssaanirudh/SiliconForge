"""Retrospective selector on frozen v0.4 artifacts; calibration and selection groups disjoint."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from data import macro_f1

def softmax(z):
    a=np.exp(z-z.max(axis=1,keepdims=True));return a/a.sum(axis=1,keepdims=True)

def features(z,temperature):
    p=softmax(z/temperature);s=np.sort(p,axis=1)
    return np.c_[s[:,-1],s[:,-1]-s[:,-2],-(p*np.log(np.maximum(p,1e-12))).sum(axis=1),np.eye(6)[z.argmax(1)]]

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))

def load(path,expected):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError("artifact digest mismatch: "+path.name)
    return [json.loads(x) for x in raw.splitlines()]

def data(rows,test=False):
    if test:
        if any(r["route"]!="shallow" or r["label"]!=r["shallow_label"] for r in rows):raise ValueError("test shallow logits unavailable")
        return (np.array([r["logits"] for r in rows]),np.array([r["expected"] for r in rows]),
                np.array([r["full_label"] for r in rows]),np.array([r["shallow_ns"] for r in rows]),
                np.array([r["conditional_full_ns"] for r in rows]))
    return (np.array([r["shallow_logits"] for r in rows]),np.array([r["label"] for r in rows]),
            np.array([r["full_logits"] for r in rows]).argmax(1),np.array([np.median(r["shallow_ns"]) for r in rows]),
            np.array([np.median(r["conditional_full_ns"]) for r in rows]))

def report(d,score,threshold):
    z,y,f,s,c=d;deep=score>=threshold;p=np.where(deep,f,z.argmax(1))
    return {"macro_f1":macro_f1(y,p),"accuracy":float(np.mean(y==p)),"coverage":1.0,
            "deep_fraction":float(deep.mean()),"estimated_mean_ns":float(np.where(deep,c,s).mean())}

def choose(d,score,grid):
    full=macro_f1(d[1],d[2]);items=[(t,report(d,score,t)) for t in grid]
    viable=[(t,r) for t,r in items if r["macro_f1"]>=full-.01]
    return min(viable,key=lambda v:(v[1]["estimated_mean_ns"],-v[1]["macro_f1"],v[0])) if viable else max(items,key=lambda v:v[1]["macro_f1"])

def run(root,manifest):
    hashes=manifest["file_sha256"];p=Path(root)
    tr=load(p/"calibration_observations.jsonl",hashes["calibration_observations.jsonl"])
    cal=load(p/"selection_observations.jsonl",hashes["selection_observations.jsonl"])
    groups=[set(r["subject"] for r in x) for x in (tr,cal)]
    if groups[0]&groups[1]:raise ValueError("group overlap")
    temp=manifest["frozen"]["temperature"];a,b=data(tr),data(cal)
    x=features(a[0],temp);mu=x.mean(0);sd=np.maximum(x.std(0),1e-6);x=(x-mu)/sd
    # Positive = the deep head corrects a shallow mistake; negative includes needless/worse deep paths.
    target=((a[0].argmax(1)!=a[1])&(a[2]==a[1])).astype(float)
    w=np.zeros(x.shape[1]+1);X=np.c_[np.ones(len(x)),x]
    for _ in range(500):
        w-=.15*(X.T@(sigmoid(X@w)-target)/len(x)+.002*np.r_[0,w[1:]])
    def learned(z):return sigmoid(np.c_[np.ones(len(z)),(features(z,temp)-mu)/sd]@w)
    def confidence(z):return 1-softmax(z/temp).max(1)
    # Frozen thresholds use selection subjects only; no test labels opened before selection.
    grid=np.r_[-1,np.linspace(0,1,101),2]
    lt,lv=choose(b,learned(b[0]),grid);ct,cv=choose(b,confidence(b[0]),grid)
    frozen={"weights":w.tolist(),"mean":mu.tolist(),"std":sd.tolist(),"temperature":temp,"learned_threshold":float(lt),"confidence_threshold":float(ct)}
    frozen_hash=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    te=load(p/"replay.jsonl",hashes["replay.jsonl"]);test_groups=set(r["subject"] for r in te)
    if test_groups&(groups[0]|groups[1]):raise ValueError("test leakage")
    t=data(te,True)
    before=time.perf_counter_ns()
    for _ in range(50):learned(t[0])
    overhead=(time.perf_counter_ns()-before)/50/len(te)
    l=report(t,learned(t[0]),lt);c=report(t,confidence(t[0]),ct)
    return {"frozen":frozen,"frozen_sha256":frozen_hash,"train_subjects":sorted(groups[0]),"selection_subjects":sorted(groups[1]),"test_subjects":sorted(test_groups),"train_rows":len(tr),"selection_rows":len(cal),"test_rows":len(te),"positive_fraction":float(target.mean()),"selection":{"learned":lv,"confidence":cv},"test":{"learned":l,"confidence":c,"shallow":report(t,np.zeros(len(te)),2),"full_conditional":report(t,np.zeros(len(te)),-1)},"learned_feature_batch_ns_per_window":overhead,"simulated_benefit_only":bool(l["macro_f1"]>=c["macro_f1"]-.01 and l["estimated_mean_ns"]<c["estimated_mean_ns"] and 0<l["deep_fraction"]<1),"limitations":"Retrospective on frozen logits and recorded costs; all accepted; not actual timed scheduler or independent prospective confirmation. Cost model excludes feature overhead except descriptive vectorized Python timing from current host; no cross-host timing comparison intended."}
