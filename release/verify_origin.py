"""Verify all public files against a locally generated manifest (no redirects)."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
from urllib.parse import urljoin, urlsplit

def verify(origin, root):
    if urlsplit(origin).scheme != "https" or not origin.endswith("/"):
        raise ValueError("Expected canonical HTTPS origin with trailing slash")
    manifest=json.loads((root/"deployment-manifest.json").read_text())
    names=[*manifest["files"],"deployment-manifest.json"]
    for name in names:
        url=urljoin(origin,name)
        with urllib.request.urlopen(url,timeout=30) as response:
            if response.geturl()!=url or response.status!=200:
                raise ValueError(f"Unexpected redirect/response: {name}")
            digest=hashlib.sha256(response.read()).hexdigest()
        expected=hashlib.sha256((root/name).read_bytes()).hexdigest()
        if digest!=expected:
            raise ValueError(f"Origin digest mismatch: {name}")
    return {"status":"passed","origin":origin,"source_commit":manifest["source_commit"],"verified_files":len(names)}

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("origin")
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.origin,a.directory),indent=2))
