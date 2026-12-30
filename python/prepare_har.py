"""Extract only expected official UCI HAR files from a hash-pinned archive."""
import argparse
import hashlib
import io
from pathlib import Path
import zipfile
from data import SIGNALS

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def extract(source, dest):
    expected = [p for split in ("train", "test") for p in
                [*(f"{split}/Inertial Signals/{s}_{split}.txt" for s in SIGNALS),
                 f"{split}/y_{split}.txt", f"{split}/subject_{split}.txt"]]
    payloads = {}
    for suffix in expected:
        matches = [n for n in source.namelist() if n == suffix or n.endswith("/" + suffix)]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous {suffix}")
        info = source.getinfo(matches[0])
        if info.file_size > 32_000_000:
            raise ValueError(f"oversize archive member {suffix}")
        payloads[suffix] = source.read(info)
    dest.mkdir(parents=True, exist_ok=False)
    for suffix, data in payloads.items():
        p = dest / suffix
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def prepare(archive, dest):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"unexpected UCI archive digest: {digest}")
    with zipfile.ZipFile(archive) as outer:
        nested = [n for n in outer.namelist() if n.lower().endswith("uci har dataset.zip")]
        if len(nested) > 1:
            raise ValueError("ambiguous nested archive")
        if nested:
            with zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) as inner:
                extract(inner, dest)
        else:
            extract(outer, dest)
    print(f"UCI HAR archive SHA256 verified: {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.destination)
