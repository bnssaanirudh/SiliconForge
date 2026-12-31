"""Independent retrospective evidence audit, no training or test-set tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from data import macro_f1
from policy_experiment import reliability, probs
from verify_policy import verify as policy_verify
from verify_optimization import verify as opt_verify
from verify_interop import verify as interop_verify

ROOT = Path(__file__).resolve().parents[1]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def check_files(root, manifest, key):
    files = manifest[key]
    for name, expected in files.items():
        path = root / name
        if digest(path) != expected:
            raise ValueError("Frozen artifact mismatch: " + name)

def subject_analysis(rows, protocol):
    y = np.array([r["expected"] for r in rows])
    pred = np.array([-1 if r["label"] is None else r["label"] for r in rows])
    full = np.array([r["full_label"] for r in rows])
    subjects = np.array([r["subject"] for r in rows])
    ids = np.unique(subjects)
    groups = [np.flatnonzero(subjects == i) for i in ids]
    def metrics(idx):
        return [macro_f1(y[idx], full[idx]), macro_f1(y[idx], pred[idx]), float((pred[idx] >= 0).mean())]
    per_group = [{"subject_group": int(i+1), "n": len(idx), "full_f1": m[0],
                  "adaptive_f1": m[1], "abstention": 1-m[2]}
                 for i,idx in enumerate(groups) for m in [metrics(idx)]]
    s = protocol["group_bootstrap"]
    rng = np.random.default_rng(s["seed"])
    boot = np.array([metrics(np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]))
                     for _ in range(s["replicates"])])
    return {"groups": per_group, "group_count":len(ids), "worst_full_f1":min(x["full_f1"] for x in per_group),
            "intervals": dict(zip(["full_f1","adaptive_f1","coverage"],np.quantile(boot,s["interval"],axis=0).T.tolist())),
            "limitations":"Six-class macro-F1, absent classes contribute zero. Group resampling preserves within-subject dependence; nine subjects and overlapping windows limit inference."}

def calibration_analysis(rows, temperature, protocol):
    if any(r["route"]!="shallow" for r in rows):
        raise ValueError("Shallow logits unavailable for some rows; refuse diagnostic")
    z=np.array([r["logits"] for r in rows])
    y=np.array([r["expected"] for r in rows])
    result={}
    for name,t in [("uncalibrated",1),("frozen_calibration",temperature)]:
        p=probs(z,t);conf=p.max(1);correct=p.argmax(1)==y
        sweep=[]
        for threshold in protocol["diagnostic_thresholds"]:
            accepted=conf>=threshold
            sweep.append({"threshold":threshold,"coverage":float(accepted.mean()),
                          "risk":float((~correct[accepted]).mean()) if accepted.any() else None,
                          "high_confidence_errors":int((accepted & ~correct).sum()),
                          "correct_abstentions":int((~accepted & correct).sum())})
        result[name]={"reliability":reliability(z,y,t),"threshold_diagnostics":sweep}
    return result

def main(policy,optimizer,interop,out):
    protocol_path=ROOT/"configs/v09-audit.json";protocol=load(protocol_path)
    manifest={v:load(ROOT/f"docs/v0.{v}-qualification.json") for v in range(4,9)}
    for version,path,key in [(4,policy,"file_sha256"),(5,optimizer,"files_sha256"),(6,interop,"files_sha256")]:
        check_files(path,manifest[version],key)
    checks={"policy":policy_verify(policy),"optimizer":opt_verify(optimizer),"interop":interop_verify(interop)}
    rows=[json.loads(x) for x in (policy/"replay.jsonl").read_text().splitlines()]
    report={"schema":1,"protocol_sha256":digest(protocol_path),"verified":checks,
            "source_manifests":{str(v):digest(ROOT/f"docs/v0.{v}-qualification.json") for v in range(4,9)},
            "participant_generalization":subject_analysis(rows,protocol),
            "confidence_diagnostic":calibration_analysis(rows,manifest[4]["frozen"]["temperature"],protocol),
            "resource_accounting":{"stored_fp32_bytes":manifest[5]["independent_process_memory"]["reference"]["allocated_bytes"],
                "stored_weight_bytes":2334*4,"serialized_model_bytes":manifest[6]["report"]["model_sizes"],
                "workspace_bytes":manifest[5]["kernel_metadata"]["workspace_bytes"],
                "approximate_dense_conv_macs":{"shallow":128*9*16*3+16*6,"full":128*9*16*3+128*16*32*3+32*6},
                "notes":"Stored weight bytes includes 18 normalizer values. Approximate convolution MACs include padded positions, exclude activation/normalization/pooling. Process RSS and allocation are different quantities. No energy measurement."},
            "open":["External HHAR transfer and device metrics","Pure one-factor optimizer isolation",
                    "Shift-induced calibration on corrupted inputs","Security review of training dependencies",
                    "Independent fresh-run comparison; this audit reuses previous artifact bytes"]}
    # Correctly distinguish allocated bytes (not serialized weights).
    report["resource_accounting"]["reference_warmed_allocated_bytes"]=report["resource_accounting"].pop("stored_fp32_bytes")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("Audit passed:",len(rows),"test windows,",report["participant_generalization"]["group_count"],"subject groups")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("policy","optimizer","interop","out"):p.add_argument("--"+name,type=Path,required=True)
    main(**vars(p.parse_args()))
