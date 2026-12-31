"""Separate UCI Daily/Sports Activities six-class experiment (no SFGRAPH1 transfer)."""
import argparse,hashlib,io,json,re,zipfile
from pathlib import Path
import numpy as np
from data import macro_f1
# UCI DOI 10.24432/C5C59F, CC BY 4.0; columns 1–6 are torso accel/gyro.
LABELS={9:0,5:1,6:2,1:3,2:4,3:5}
TRAIN={1,2,3,4};VALID={5,6};TEST={7,8}

def features(raw):
    a=np.loadtxt(io.BytesIO(raw),delimiter=",",dtype=np.float64)
    if a.shape!=(125,45) or not np.isfinite(a).all():raise ValueError("Expected 125x45 finite values")
    a=a[:,:6]
    # Per-axis mean/std/RMS/range and average absolute increment. No signal units conversion.
    return np.stack([a.mean(0),a.std(0),np.sqrt(np.mean(a*a,axis=0)),np.ptp(a,axis=0),np.abs(np.diff(a,axis=0)).mean(0)],axis=1).ravel()

def read(archive):
    x=[];y=[];subjects=[];hashes={};seen=set()
    with zipfile.ZipFile(archive) as z:
        for info in sorted(z.infolist(),key=lambda v:v.filename):
            match=re.search(r"(?:^|/)a(\d{2})/p(\d)/s(\d{2})\.txt$",info.filename)
            if not match:continue
            a,p,s=map(int,match.groups())
            if a not in LABELS:continue
            key=(a,p,s)
            if key in seen or not 1<=p<=8 or not 1<=s<=60 or info.file_size>100000:raise ValueError("Archive structure")
            seen.add(key);raw=z.read(info);hashes[f"a{a:02}/p{p}/s{s:02}.txt"]=hashlib.sha256(raw).hexdigest()
            x.append(features(raw));y.append(LABELS[a]);subjects.append(p)
    if len(seen)!=6*8*60:raise ValueError(f"Expected 2880 selected segments, received {len(seen)}")
    return np.array(x),np.array(y),np.array(subjects),hashes

def fit(x,y):
    mean=x.mean(0);std=np.maximum(x.std(0),1e-9)
    centroids=np.array([((x[y==i]-mean)/std).mean(0) for i in range(6)])
    return mean,std,centroids

def logits(x,model):
    m,s,c=model;return -np.mean(((x[:,None,:]-m)/s-c[None,:,:])**2,axis=2)

def scores(z):
    p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)

def metrics(y,a,b,confidence,t):
    deep=confidence<t;pred=np.where(deep,b,a)
    return {"macro_f1":macro_f1(y,pred),"accuracy":float(np.mean(y==pred)),"deep_fraction":float(deep.mean()),"coverage":1.}

def evaluate(archive,expected=None):
    archive_hash=hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    if expected is not None and archive_hash!=expected:raise ValueError("Archive hash mismatch")
    x,y,s,hashes=read(archive);tr,va,te=(np.isin(s,list(g)) for g in (TRAIN,VALID,TEST))
    shallow=fit(x[tr,:15],y[tr]);deep=fit(x[tr],y[tr])
    def infer(mask):
        a=logits(x[mask,:15],shallow);b=logits(x[mask],deep)
        return y[mask],a.argmax(1),b.argmax(1),scores(a).max(1)
    v=infer(va);full=metrics(*v,2)["macro_f1"]
    grid=[(t,metrics(*v,t)) for t in np.linspace(0,1,101)]+[(2.,metrics(*v,2))]
    eligible=[(t,r) for t,r in grid if r["macro_f1"]>=full-.01]
    threshold=min(eligible,key=lambda v:(v[1]["deep_fraction"],-v[1]["macro_f1"],v[0]))[0]
    frozen={"threshold":float(threshold),"train_subjects":sorted(TRAIN),"validation_subjects":sorted(VALID),"test_subjects":sorted(TEST),"features":"Torso acceleration summary (15) vs acceleration + gyroscope summary (30)","models":"Nearest centroid, train-only scaling"}
    t=infer(te)
    return {"status":"pinned_archive" if expected else "first_acquisition_unpinned","archive_sha256":archive_hash,"source_file_sha256":hashes,"frozen":frozen,"counts":{"train":int(tr.sum()),"validation":int(va.sum()),"test":int(te.sum())},"validation_selected":metrics(*v,threshold),"test":{"selected":metrics(*t,threshold),"shallow":metrics(*t,0),"full":metrics(*t,2)},"limitations":"Separate within-dataset six-class experiment; no transfer to SFGRAPH1; 25 Hz five-second torso segments, not phone HAR. No native latency or hardware result; no cross-dataset pooling."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("output",type=Path);p.add_argument("--expected-sha256");a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(evaluate(a.archive,a.expected_sha256),indent=2,sort_keys=True,allow_nan=False)+"\n")
