"""Strict fixed-architecture SFBIN1 little-endian FP32 model and migration."""
import argparse
import hashlib
import math
import struct
from pathlib import Path
import numpy as np
from graph import SHAPES, export

MAGIC=b"SFBIN1\0\0"
NAMES=("mean","scale","conv1.weight","conv1.bias","shallow.weight","shallow.bias","conv2.weight","conv2.bias","deep.weight","deep.bias")
HEADER=96+40*len(SHAPES)
PAYLOAD=4*sum(math.prod(s) for s in SHAPES)

def validate(arrays):
    if len(arrays)!=len(SHAPES): raise ValueError("tensor count")
    a=[np.asarray(x,dtype="<f4") for x in arrays]
    if any(x.shape!=s or not np.isfinite(x).all() for x,s in zip(a,SHAPES)) or (a[1]<=0).any(): raise ValueError("invalid tensor")
    return a

def load_text(path):
    tokens=Path(path).read_text(encoding="ascii").split()
    if tokens[:1]!=["SFGRAPH1"] or len(tokens)!=PAYLOAD//4+1:raise ValueError("text graph")
    a=np.array(tokens[1:],dtype="<f4");offset=0;out=[]
    for shape in SHAPES:
        n=math.prod(shape);out.append(a[offset:offset+n].reshape(shape));offset+=n
    return validate(out)

def encode(arrays):
    arrays=validate(arrays)
    payload=b"".join(a.tobytes(order="C") for a in arrays)
    prefix=struct.pack("<8s6I32s32s",MAGIC,1,HEADER,10,1,1,len(payload),hashlib.sha256(payload).digest(),b"\0"*32)
    desc=[];offset=0
    for name,a in zip(NAMES,arrays):
        desc.append(struct.pack("<16s6I",name.encode(),a.ndim,*a.shape,*([0]*(3-a.ndim)),offset,a.size))
        offset+=a.nbytes
    header=prefix+b"".join(desc)
    return header[:64]+hashlib.sha256(header).digest()+header[96:]+payload

def decode(blob):
    if len(blob)!=HEADER+PAYLOAD:raise ValueError("binary size")
    a=[]
    for i,shape in enumerate(SHAPES):
        offset=sum(math.prod(s)*4 for s in SHAPES[:i])
        a.append(np.frombuffer(blob,dtype="<f4",offset=HEADER+offset,count=math.prod(shape)).reshape(shape).copy())
    # Canonical re-encoding verifies all header fields, digests, descriptor offsets and data constraints.
    if encode(a)!=blob:raise ValueError("binary contract")
    return a

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("destination",type=Path);p.add_argument("--to-text",action="store_true")
    a=p.parse_args()
    if a.to_text:export(a.destination,decode(a.source.read_bytes()))
    else:a.destination.write_bytes(encode(load_text(a.source)))
