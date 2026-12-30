"""Research-only symmetric INT8 convolution, FP32 normalization and heads."""
import numpy as np

def conv(x,w,b):
    win=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(0,0),(1,1))),3,axis=2)
    return np.maximum(np.einsum("bitk,oik->bot",win,w,optimize=True)+b[None,:,None],0)

def quant(x,s):
    q=np.rint(x/s)
    saturation=int(np.count_nonzero(np.abs(q)>127))
    return np.clip(q,-127,127).astype(np.int8),saturation

def fit(a,x):
    z=(x-a[0][None,:,None])/a[1][None,:,None]
    h=conv(z,a[2],a[3])
    return [max(float(np.max(np.abs(v)))/127,1e-8) for v in (z,h)]

def qconv(x,w,b,s,per_channel):
    axes=(1,2) if per_channel else None
    scale=np.maximum(np.max(np.abs(w),axis=axes,keepdims=True)/127,1e-8)
    qx,sat=quant(x,s);qw,_=quant(w,scale)
    if w.shape[1]*w.shape[2]*127*127>=2**31:raise ValueError("accumulator bound")
    win=np.lib.stride_tricks.sliding_window_view(np.pad(qx.astype(np.int32),((0,0),(0,0),(1,1))),3,axis=2)
    out=np.einsum("bitk,oik->bot",win,qw.astype(np.int32),dtype=np.int32,optimize=False)
    return np.maximum(out.astype(np.float32)*(s*scale.reshape(1,-1,1))+b[None,:,None],0),sat

def infer(a,x,scales=None,per_channel=True):
    z=(x-a[0][None,:,None])/a[1][None,:,None]
    if scales is None:
        h=conv(z,a[2],a[3]);d=conv(h,a[6],a[7]);sat=[0,0]
    else:
        h,s1=qconv(z,a[2],a[3],scales[0],per_channel);d,s2=qconv(h,a[6],a[7],scales[1],per_channel);sat=[s1,s2]
    return [h.mean(2)@a[4].T+a[5],d.mean(2)@a[8].T+a[9]],sat
