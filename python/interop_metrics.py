import numpy as np
from data import macro_f1
RTOL,ATOL=3e-4,3e-5

def prob(z):
    z=np.asarray(z,dtype=np.float64);e=np.exp(z-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

def compare(a,b,y):
    a,b=np.asarray(a),np.asarray(b)
    d=np.abs(a-b);pa,pb=prob(a),prob(b);la,lb=a.argmax(1),b.argmax(1)
    margin=np.sort(b,axis=1)[:,-1]-np.sort(b,axis=1)[:,-2]
    return {"max_abs":float(d.max()),"max_relative_with_atol_floor":float((d/np.maximum(np.abs(b),ATOL)).max()),
            "probability_max_abs":float(np.abs(pa-pb).max()),"max_per_window":d.max(1).tolist(),
            "near_tie_count":int((margin<1e-3).sum()),"label_mismatch_indices":np.flatnonzero(la!=lb).tolist(),
            "logits_within_tolerance":bool(np.allclose(a,b,rtol=RTOL,atol=ATOL)),
            "macro_f1":macro_f1(y,la)}

def stats(v,b):
    v=np.asarray(v,dtype=float)
    if not np.isfinite(v).all() or (v<=0).any():raise ValueError("invalid timing")
    return {"samples":len(v),"p50_ns":float(np.median(v)),"p95_ns":float(np.quantile(v,.95)),"throughput_windows_s":float(b*1e9/np.median(v))}

