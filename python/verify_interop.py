"""Recompute report from frozen raw outputs and paired CPU timing records."""
import argparse
import json
from pathlib import Path
import numpy as np
from benchmark import hash_file,write_json,ROOT,BASELINE_SHA
from interop_metrics import compare,stats
from binary_model import load_text,decode

def verify(root):
    def load(n):return json.loads((root/n).read_text())
    for name,d in load("digests.json").items():
        if hash_file(root/name)!=d:raise ValueError("evidence digest mismatch "+name)
    r=load("report.json");m=load("manifest.json");raw=load("timings.json")
    e=json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
    assert {**m["test_hashes"],**m["train_hashes"]}==e["sha256"] and r["test_n"]==e["counts"]["test"]
    assert hash_file(root/"har.sf")==BASELINE_SHA
    for a,b in zip(load_text(root/"har.sf"),decode((root/"har.sfb").read_bytes())):np.testing.assert_array_equal(a,b)
    with np.load(root/"parity.npz",allow_pickle=False) as p:
        y=p["labels"]
        assert len(y)==r["test_n"]
        for k,v in r["parity"].items():
            b,mode=k.split("/")
            assert compare(p[b+"__"+mode],p["torch__"+mode],y)==v
        assert set(p.files)=={"labels",*(k.replace("/","__") for k in r["parity"])}
        gate=all(v["logits_within_tolerance"] and not v["label_mismatch_indices"] for v in r["parity"].values()) and any(k.startswith("clang_") for k in r["parity"])
        assert gate==r["gate_pass"]
        with np.load(root/"quantization.npz",allow_pickle=False) as q:
            np.testing.assert_array_equal(q["labels"],y)
            for name,v in load("quantization.json")["results"].items():
                for mode,metric in v["modes"].items():assert compare(q[name+"__"+mode],p["torch__"+mode],y)==metric
    for key,v in r["timing"].items():
        b,mode,size=key.split("/");size=int(size)
        rows=[a for a in raw if (a["backend"],a["mode"],a["batch"])==(b,mode,size)]
        assert sorted(a["trial"] for a in rows)==[0,1,2]
        for a in rows:assert len(a["samples_ns"])==96//size*5
        actual=stats([t for a in rows for t in a["samples_ns"]],size)
        for k,val in actual.items():assert v[k]==val
        assert v["ratio_reference_p50"]==r["timing"][f"reference/{mode}/{size}"]["p50_ns"]/v["p50_ns"]
    result={"status":"passed","gate_pass":gate,"test_n":len(y),"report_sha256":hash_file(root/"report.json"),"parity_sha256":hash_file(root/"parity.npz")}
    write_json(root/"verification.json",result);print(json.dumps(result))
    if not gate:raise ValueError("gate not passed")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);verify(p.parse_args().root)
