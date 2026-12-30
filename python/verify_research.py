"""Verify completed research artifacts and frozen validation selection."""
import argparse,json
from pathlib import Path
import numpy as np
from benchmark import hash_file,ROOT,write_json
def verify(root):
    def load(k):return json.loads((root/k).read_text())
    for name,d in load("digests.json").items():
        if hash_file(root/name)!=d:raise ValueError("artifact digest mismatch")
    r=load("report.json");f=load("frozen.json");p=load("protocol.json");e=json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
    assert r["frozen_sha256"]==hash_file(root/"frozen.json") and f["protocol_sha256"]==hash_file(root/"protocol.json")
    assert {**p["training_source_hashes"],**r["test_hashes"]}==e["sha256"]
    assert not set(p["train_subjects"])&set(p["validation_subjects"]) and not (set(p["train_subjects"])|set(p["validation_subjects"]))&set(r["test_subjects"])
    c=p["config"];rows=f["candidates"];assert len(rows)==len(c["seeds"])+len(c["architecture_candidates"])+len(c["loss_candidates"])-2
    key=lambda a:(-a["validation"]["full"]["macro_f1"],a["parameters"],a["name"])
    assert f["architecture_winner"]==min([a for a in rows if a["loss"]=="uniform" and a["seed"]==c["seeds"][0]],key=key)["name"]
    assert f["loss_winner"]==min([a for a in rows if a["arch"]=="baseline" and a["seed"]==c["seeds"][0]],key=key)["name"]
    for a in rows:
        assert hash_file(root/(a["name"]+".pt"))==a["checkpoint_sha256"]
        if "graph_sha256" in a:assert hash_file(root/(a["name"]+".sf"))==a["graph_sha256"]
    seeds=[r["test"][a["name"]]["full"]["macro_f1"] for a in rows if a["arch"]=="baseline" and a["loss"]=="uniform"]
    assert len(seeds)==3 and np.mean(seeds)==r["seed_full_mean"] and np.std(seeds,ddof=1)==r["seed_full_std"]
    assert len(r["robustness"])==13 and r["external"]["status"]=="blocked"
    assert hash_file(root/"frozen-original.sf")==e["graph_sha256"]
    result={"status":"passed_with_external_transfer_blocked","report_sha256":hash_file(root/"report.json"),"candidates":len(rows),"test_windows":r["test_windows"]}
    write_json(root/"verification.json",result);print(json.dumps(result))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);verify(p.parse_args().root)
