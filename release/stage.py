"""Create an immutable, explicitly allowlisted browser-only demo."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import re

ROOT = Path(__file__).resolve().parents[1]
FILES = ("index.html", "style.css", "app.mjs", "engine.mjs", "pins.mjs",
         "session.mjs", "studies.mjs", "assets/har.sf", "assets/evidence.json",
         "assets/studies.json")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stage(out, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a full Git commit SHA")
    subprocess.run([sys.executable, str(ROOT/"python/studio_evidence.py"), "--check"], check=True)
    out.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        src = ROOT/"web"/name
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"Missing or unsafe asset: {name}")
        dest = out/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    (out/".nojekyll").touch()
    (out/"source-commit.txt").write_text(commit+"\n")
    manifest = {"schema":1, "source_commit":commit, "scope":"browser-only; no research runtimes, training inputs or server",
                "files":{name:sha(out/name) for name in (*FILES, ".nojekyll", "source-commit.txt")}}
    (out/"deployment-manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print(f"Staged {len(FILES)} runtime files; commit {commit}")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--commit",required=True)
    a=p.parse_args()
    stage(a.output,a.commit)
