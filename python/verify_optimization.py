"""Recompute v0.5 metrics from the hash-checked raw artifact; no source windows required."""
import argparse
import json
from pathlib import Path
from benchmark import hash_file,write_json
from optimization import report_from

def verify(root):
    digests=json.loads((root/"digests.json").read_text())
    for name,digest in digests.items():
        if hash_file(root/name)!=digest: raise ValueError(f"artifact digest mismatch: {name}")
    expected=json.loads((root/"report.json").read_text())
    report=report_from(root)
    if expected!=report: raise ValueError("report differs from raw evidence")
    result={"status":"passed","samples":report["samples"],"windows":report["test_windows"],"release_gate_pass":report["release_gate_pass"],"report_sha256":hash_file(root/"report.json"),"raw_sha256":hash_file(root/"timings.jsonl")}
    write_json(root/"verification.json",result)
    print(json.dumps(result))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);verify(p.parse_args().root)
