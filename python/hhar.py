"""Explicit, conservative HHAR preprocessing primitives; not a verified UCI nine-channel adapter."""
import numpy as np

def resample(t,xyz,*,timestamp_seconds,rate=50,max_gap=.12):
    """Input single contiguous sensor/user/device/activity segment with audited units.
    Downsample with per-bin average; upsample interpolation only across bounded gaps.
    Duplicate timestamps averaged, backwards clock rejected, no extrapolation.
    """
    t=np.asarray(t);xyz=np.asarray(xyz,dtype=float)
    if t.ndim!=1 or xyz.shape!=(len(t),3) or len(t)<2 or not np.isfinite(xyz).all() or not np.isfinite(t).all() or timestamp_seconds not in (1.,1e-3,1e-6,1e-9):raise ValueError("sensor segment")
    if (np.diff(t)<0).any():raise ValueError("backward timestamp")
    t=(t-t[0]).astype(float)*timestamp_seconds
    unique,inv=np.unique(t,return_inverse=True);v=np.zeros((len(unique),3));np.add.at(v,inv,xyz);v/=np.bincount(inv)[:,None]
    if len(unique)<2 or np.max(np.diff(unique))>max_gap:raise ValueError("gap or duplicate-only segment")
    n=int(np.floor(unique[-1]*rate))+1
    if n>1000000:raise ValueError("segment duration")
    grid=np.arange(n)/rate
    if np.median(np.diff(unique))<1/rate:
        # Boxcar bin average is a conservative anti-alias proxy, not exact UCI filtering.
        bins=np.minimum((unique*rate).astype(int),n-1);acc=np.zeros((n,3));np.add.at(acc,bins,v);counts=np.bincount(bins,minlength=n);good=counts>0
        acc[good]/=counts[good,None]
        if not good[0] or not good[-1]:raise ValueError("unbracketed grid")
        return np.stack([np.interp(grid,grid[good],acc[good,j]) for j in range(3)],1)
    return np.stack([np.interp(grid,unique,v[:,j]) for j in range(3)],1)

def windows(x):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():raise ValueError("invalid axes")
    return np.stack([x[i:i+128].T for i in range(0,len(x)-127,128)]) if len(x)>=128 else np.empty((0,3,128))

def partition(records,groups):
    """Both subject and device must belong to same split; cross-group rows excluded."""
    for key in ("users","devices"):
        a=[set(g[key]) for g in groups.values()]
        if any(x&y for i,x in enumerate(a) for y in a[i+1:]):raise ValueError("group leakage")
    out={k:[] for k in groups};out["excluded"]=[]
    for r in records:
        matches=[k for k,g in groups.items() if r["user"] in g["users"] and r["device"] in g["devices"]]
        out[matches[0] if matches else "excluded"].append(r)
    return out
