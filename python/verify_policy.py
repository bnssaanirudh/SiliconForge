"""Independently check frozen digests, disjoint groups, predictions and replay."""
import argparse
import json
from pathlib import Path
import numpy as np
from policy_experiment import digest, replay, ROUTES, COVERAGE, GAP, fit, select, cost_profile
from data import macro_f1


def verify(root):
    def load(n):
        return json.loads((root/(n+".json")).read_text())
    f,p,m,s,r,c=(load(k) for k in ("frozen","profile","protocol","sweep","report","calibration"))
    for k in ("profile","protocol","sweep","calibration"):
        assert f[k+"_json_sha256"]==digest(root/(k+".json")),k
    assert f["profile_sha256"]==digest(root/"profile.sfcost")
    assert r["frozen_sha256"]==digest(root/"frozen.json")
    groups=list(map(set,m["groups"].values()))
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    assert m["normalization_train_only"] and f["temperature"]==c["shallow_temperature"]
    def observations(name):
        path=root/(name+"_observations.jsonl")
        assert f[name+"_observations_sha256"]==digest(path)
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        assert set(x["subject"] for x in rows)==set(m["groups"][name])
        y=np.array([x["label"] for x in rows])
        assert np.bincount(y,minlength=6).tolist()==m["class_counts"][name]
        return {k:np.array([x[k] for x in rows]) for k in rows[0] if k not in ("window","label","subject")},y
    cp,cy=observations("calibration")
    sp,sy=observations("selection")
    assert fit(cp["shallow_logits"],cy)==f["temperature"]
    assert fit(cp["full_logits"],cy)==c["deep_diagnostic_temperature"]
    for k,v in cost_profile(cp).items():
        assert v==p[k]
    assert select(sp,sy,f["temperature"],p,s["budgets_ns"])==s["confidence"]
    assert select(sp,sy,f["temperature"],p,s["budgets_ns"],True)==s["margin"]
    a=s["confidence"]["chosen"]
    assert (f["threshold"],f["budget_ns"])==(a["threshold"],a["budget_ns"])
    eligible=[v for v in s["confidence"]["candidates"] if v["coverage"]>=COVERAGE and v["macro_f1"]>=s["confidence"]["selection_full_f1"]-GAP]
    assert bool(eligible)==f["selection_qualified"]
    if eligible:
        assert a==min(eligible,key=lambda v:(v["mean_ns"],-v["coverage"],-v["macro_f1"],v["threshold"],v["budget_ns"]))
    rows=[json.loads(l) for l in (root/"replay.jsonl").read_text().splitlines()]
    assert len(rows)==r["test_n"] and r["test_source_hashes"]==m["test_expected_hashes"]
    assert set(x["subject"] for x in rows)==set(m["groups"]["test"])
    for i,x in enumerate(rows):
        assert x["window"]==i and x["profile_sha256"]==f["profile_sha256"]
        assert replay(x,f,p)==(x["route"],x["reason"])
        assert x["elapsed_ns"]>=0 and x["remaining_ns"]>=0 and x["post_shallow_ns"]>=0
        assert x["deadline_miss"]==(x["compute_attempted"] and x["elapsed_ns"]>f["budget_ns"])
        if x["route"]=="abstain": assert x["label"] is None and x["logits"]==[]
        else:
            assert x["label"]==x[x["route"]+"_label"] and not x["deadline_miss"]
    y=np.array([x["expected"] for x in rows])
    pred=np.array([-1 if x["label"] is None else x["label"] for x in rows])
    full=np.array([x["full_label"] for x in rows])
    assert np.bincount(y,minlength=6).tolist()==r["test_class_counts"]
    assert abs(macro_f1(y,pred)-r["adaptive"]["macro_f1"])<1e-12
    assert abs(macro_f1(y,full)-r["fixed_full"]["macro_f1"])<1e-12
    assert abs(float((pred>=0).mean())-r["adaptive"]["coverage"])<1e-12
    assert sum(x["deadline_miss"] for x in rows)==r["deadline_misses"]
    assert {k:sum(x["route"]==k for x in rows) for k in ROUTES}==r["adaptive"]["route_counts"]
    assert r["quality_pass"]==(r["adaptive"]["macro_f1"]>=r["fixed_full"]["macro_f1"]-GAP)
    assert r["coverage_floor_pass"]==(r["adaptive"]["coverage"]>=COVERAGE)
    assert r["stress"][0]["route_counts"]["abstain"]==len(rows)
    assert r["stress"][1]["route_counts"]["abstain"]==len(rows)
    result={"status":"passed","rows":len(rows),"recommendation":r["recommendation"],"report_sha256":digest(root/"report.json"),"replay_sha256":digest(root/"replay.jsonl")}
    (root/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    verify(parser.parse_args().root)
