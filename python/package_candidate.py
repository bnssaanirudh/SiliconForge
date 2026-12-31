"""Produce a local-only, checksum-verified candidate zip. No release publishing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*args):
    return subprocess.check_output([str(x) for x in args],text=True)
def pack(binary,out):
    binary=binary.resolve();out=out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sf-release-") as tmp:
        root=Path(tmp)/"siliconforge-candidate";root.mkdir()
        def copy(source,dest):
            p=root/dest;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,p)
        copy(binary,"bin/siliconforge")
        (root/"bin/siliconforge").chmod(0o755)
        for file in ("README.md","CHANGELOG.md","docs/v0.9-studio-sdk.md","docs/v0.9-research-audit.md",
                     "docs/v0.8-hardening.md","docs/v0.9-task-ledger.md","docs/v1.0-extensions.md","SECURITY.md","python/siliconforge/__init__.py"):
            copy(ROOT/file,file)
        from importlib.util import spec_from_file_location, module_from_spec
        spec=spec_from_file_location("stage",ROOT/"release/stage.py");stage=module_from_spec(spec);spec.loader.exec_module(stage)
        for name in stage.FILES:copy(ROOT/"web"/name, "web/"+name)
        version=json.loads(run(binary,"--version"))
        (root/"build.json").write_text(json.dumps({"version":version,"platform":platform.platform(),
                "architecture":platform.machine(),"dynamic_dependencies":run("ldd",binary),
                "release_status":"native development candidate; research security gate independently reviewed; static demo qualified separately"},indent=2)+"\n")
        # Inventory, not a complete transitive OS SBOM.
        (root/"component-inventory.json").write_text(json.dumps({"schema":1,"components":[
             {"name":"SiliconForge native runtime","version":version["version"],"sha256":sha(binary)},
             {"name":"OpenSSL libcrypto","resolution":"system dynamic dependency; see build.json"},
             {"name":"browser studio","dependencies":"browser standard APIs; no third-party runtime JavaScript"},
             {"name":"Python SDK","dependencies":"Python standard library"},
             {"name":"UCI HAR model","sha256":sha(root/"web/assets/har.sf"),"source":"UCI DOI 10.24432/C54S4K, CC BY 4.0"}],
             "scope":"Candidate component inventory; not a complete dependency or vulnerability audit"},indent=2)+"\n")
        files=sorted(p for p in root.rglob("*") if p.is_file())
        manifest={str(p.relative_to(root)):sha(p) for p in files}
        (root/"SHA256SUMS.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
        archive=out/"SiliconForge-0.9.0-dev-linux-candidate.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    info=zipfile.ZipInfo(str(p.relative_to(root)),date_time=(2026,1,1,0,0,0))
                    info.external_attr=(0o100755 if p.name=="siliconforge" else 0o100644)<<16
                    z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        unpack=Path(tmp)/"unpacked";unpack.mkdir()
        with zipfile.ZipFile(archive) as z:z.extractall(unpack)
        for name,expected in manifest.items():
            if sha(unpack/name)!=expected:raise ValueError("Unpacked checksum mismatch: "+name)
        exe=unpack/"bin/siliconforge";exe.chmod(0o755)
        window=Path(tmp)/"synthetic.txt";window.write_text("0 "*1152)
        result=json.loads(run(exe,unpack/"web/assets/har.sf",window,"full"))
        if result["route"]!="full" or len(result["logits"])!=6:raise ValueError("Package inference smoke failed")
        (out/"SHA256SUMS").write_text(f"{sha(archive)}  {archive.name}\n")
        (out/"verification.json").write_text(json.dumps({"status":"passed","archive_sha256":sha(archive),
               "verified_files":len(manifest),"fresh_unpack_inference":result["route"],
               "release_gate":"blocked_pending_review"},indent=2)+"\n")
        print(archive,sha(archive))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--binary",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();pack(a.binary,a.out)
