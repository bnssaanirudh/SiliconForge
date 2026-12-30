"""Track secret-pattern and workflow checks without printing matched content."""
import argparse,json,re,subprocess
from pathlib import Path
from benchmark import ROOT,write_json
PATTERNS={
 "private_key":re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
 "github_token":re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"),
 "aws_key_id":re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}"),
 "openai_key":re.compile(rb"sk-(?:proj-)?[A-Za-z0-9_-]{32,}")
}
def scan():
    findings=[];count=0
    paths=subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).split(b"\0")
    for raw in paths:
        if not raw:continue
        p=ROOT/raw.decode()
        if not p.is_file() or p.stat().st_size>2*1024*1024:continue
        data=p.read_bytes();count+=1
        for name,pattern in PATTERNS.items():
            if pattern.search(data):findings.append({"path":str(p.relative_to(ROOT)),"pattern":name})
    workflows=[]
    for p in sorted((ROOT/".github/workflows").glob("*.yml")):
        s=p.read_text();workflows.append({"file":p.name,"explicit_permissions":"permissions:" in s,"third_party_action_refs":re.findall(r"uses:\s*([^\s]+)",s),"artifact_retention_explicit":"retention-days:" in s})
    return {"scanned_files":count,"findings":findings,"workflow_review":workflows,"limitations":"Pattern scan only, not proof no secret exists; files over 2 MiB excluded. Action tags are recorded, not verified SHA pins."}
def main(out):
    result=scan();write_json(out,result)
    print(json.dumps({"scanned_files":result["scanned_files"],"findings":len(result["findings"])}))
    if result["findings"]:raise ValueError("secret-pattern findings require review")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);main(p.parse_args().output)
