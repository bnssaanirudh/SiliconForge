"""Bounded FP32 DAG reference experiment. Not a production model loader."""
from dataclasses import dataclass
from math import prod
import numpy as np

MAX_ELEMENTS = 1_048_576
MAX_NODES = 64

@dataclass(frozen=True)
class Node:
    name: str
    op: str
    inputs: tuple[str, ...]

@dataclass(frozen=True)
class Plan:
    nodes: tuple[Node, ...]
    shapes: dict
    outputs: tuple[str, ...]
    slots: dict
    capacities: tuple[int, ...]

def compile_graph(nodes, sources, outputs):
    nodes, outputs = tuple(nodes), tuple(outputs)
    if not 1 <= len(nodes) <= MAX_NODES or not 1 <= len(sources) <= 64 or not outputs:
        raise ValueError("graph bounds")
    def valid_shape(s):
        return isinstance(s, tuple) and 1 <= len(s) <= 3 and all(type(x) is int and x > 0 for x in s) and prod(s) <= MAX_ELEMENTS
    if any(not isinstance(k,str) or not k or not valid_shape(s) for k,s in sources.items()):
        raise ValueError("source shape")
    byname = {}
    arities = {"normalize":3,"conv3":3,"relu":1,"mean":1,"linear":3}
    for n in nodes:
        if not isinstance(n,Node) or not isinstance(n.name,str) or not n.name or n.name in sources or n.name in byname or n.op not in arities or len(n.inputs)!=arities[n.op]:
            raise ValueError("node identity/operator/arity")
        byname[n.name]=n
    if any(i not in byname and i not in sources for n in nodes for i in n.inputs) or any(o not in byname for o in outputs):
        raise ValueError("missing tensor")
    order=[]; shapes=dict(sources); remain=list(nodes)
    while remain:
        ready=[n for n in remain if all(i in shapes for i in n.inputs)]
        if not ready: raise ValueError("graph cycle")
        for n in ready:
            a=[shapes[i] for i in n.inputs]; x=a[0]
            if n.op=="normalize":
                if len(x)!=2 or a[1:]!=[(x[0],),(x[0],)]:raise ValueError("normalize shape")
                y=x
            elif n.op=="conv3":
                w,b=a[1:]
                if len(x)!=2 or len(w)!=3 or w[1:]!=(x[0],3) or b!=(w[0],):raise ValueError("conv shape")
                y=(w[0],x[1])
            elif n.op=="relu":y=x
            elif n.op=="mean":
                if len(x)!=2:raise ValueError("mean shape")
                y=(x[0],)
            else:
                w,b=a[1:]
                if len(x)!=1 or len(w)!=2 or w[1]!=x[0] or b!=(w[0],):raise ValueError("linear shape")
                y=(w[0],)
            if not valid_shape(y):raise ValueError("output size")
            shapes[n.name]=y;order.append(n);remain.remove(n)
    # Last-consumer allocation: never reuse a slot during the operation consuming it.
    last={n.name:i for i,n in enumerate(order)}
    for i,n in enumerate(order):
        for inp in n.inputs:
            if inp in last:last[inp]=max(last[inp],i)
    for o in outputs:last[o]=len(order)
    slots={};caps=[];occupied=[]
    for i,n in enumerate(order):
        size=prod(shapes[n.name])
        available=[j for j,end in enumerate(occupied) if end<i and caps[j]>=size]
        if available:j=min(available,key=lambda j:caps[j])
        else:j=len(caps);caps.append(size);occupied.append(-1)
        occupied[j]=last[n.name];slots[n.name]=j
    if sum(caps)>4*MAX_ELEMENTS:raise ValueError("arena bounds")
    return Plan(tuple(order),shapes,outputs,slots,tuple(caps))

def execute(plan, sources):
    required=set(plan.shapes)-set(plan.slots)
    if set(sources)!=required:raise ValueError("source identity")
    live={}
    for k,v in sources.items():
        a=np.asarray(v,dtype=np.float32)
        if a.shape!=plan.shapes[k] or not np.isfinite(a).all():raise ValueError("source values")
        live[k]=a
    arena=[np.empty(n,np.float32) for n in plan.capacities]
    for node in plan.nodes:
        a=[live[i] for i in node.inputs];x=a[0]
        out=arena[plan.slots[node.name]][:prod(plan.shapes[node.name])].reshape(plan.shapes[node.name])
        if node.op=="normalize":
            if np.any(a[2]<=0):raise ValueError("scale")
            np.subtract(x,a[1][:,None],out=out);np.divide(out,a[2][:,None],out=out)
        elif node.op=="conv3":
            win=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(1,1))),3,axis=1)
            np.einsum("itk,oik->ot",win,a[1],out=out);out+=a[2][:,None]
        elif node.op=="relu":np.maximum(x,0,out=out)
        elif node.op=="mean":np.mean(x,axis=1,out=out)
        else:np.matmul(a[1],x,out=out);out+=a[2]
        if not np.isfinite(out).all():raise ValueError("nonfinite activation")
        live[node.name]=out
    return {k:live[k].copy() for k in plan.outputs}

def fixed_graph(weights):
    from binary_model import NAMES
    src=dict(zip(NAMES,weights,strict=True));src["input"]=np.zeros((9,128),np.float32)
    nodes=[Node("norm","normalize",("input","mean","scale")),
           Node("c1","conv3",("norm","conv1.weight","conv1.bias")),
           Node("h1","relu",("c1",)),Node("p1","mean",("h1",)),
           Node("shallow","linear",("p1","shallow.weight","shallow.bias")),
           Node("c2","conv3",("h1","conv2.weight","conv2.bias")),
           Node("h2","relu",("c2",)),Node("p2","mean",("h2",)),
           Node("full","linear",("p2","deep.weight","deep.bias"))]
    return compile_graph(nodes,{k:v.shape for k,v in src.items()},("shallow","full")),src
