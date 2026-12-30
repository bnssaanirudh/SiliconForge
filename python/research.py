"""Preregistered grouped CPU model studies; no test-driven model selection."""
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
from data import load_split,macro_f1
from benchmark import ROOT, hash_file,write_json

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {"macro_f1":macro_f1(y,p),"accuracy":float(np.mean(y==p)),
            "class_f1":[float(2*np.sum((y==c)&(p==c))/max(1,np.sum(y==c)+np.sum(p==c))) for c in range(6)],
            "confusion":[[int(np.sum((y==c)&(p==j))) for j in range(6)] for c in range(6)]}

def split_masks(subjects,validation):
    train=~np.isin(subjects,validation);val=~train
    if not train.any() or set(subjects[val])!=set(validation):raise ValueError("invalid group split")
    return train,val

def perturb(x,kind,level,seed):
    x=x.copy();rng=np.random.default_rng(seed)
    if kind=="noise":x+=rng.normal(0,level,x.shape).astype(np.float32)
    elif kind=="dropout":
        for i in range(len(x)):
            axes=rng.choice(9,int(level),replace=False);x[i,axes]=0
    elif kind=="bias":x+=rng.choice([-1,1],(len(x),9,1)).astype(np.float32)*level
    elif kind=="scale":x*=level
    elif kind=="jitter":
        t=np.arange(128);shift=rng.uniform(-level,level,(len(x),128));grid=np.clip(np.maximum.accumulate(t+shift,axis=1),0,127)
        for i in range(len(x)):
            for c in range(9):x[i,c]=np.interp(grid[i],t,x[i,c])
    elif kind=="rotation":
        # One proper rotation common to all three vector triplets; synthetic orientation, not measured shift.
        angle=np.deg2rad(level);r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]],np.float32)
        x=np.einsum("ab,nkbt->nkat",r,x.reshape(-1,3,3,128)).reshape(x.shape)
    else:raise ValueError("unknown perturbation")
    if not np.isfinite(x).all():raise ValueError("nonfinite perturbation")
    return x

def config(path):
    c=json.loads(path.read_text())
    if not 1<=c["epochs"]<=100 or not 1<=c["batch_size"]<=1024 or not 0<c["learning_rate"]<=.1 or not 1<=c["patience"]<=c["epochs"]:raise ValueError("config bounds")
    if len(set(c["seeds"]))<3:raise ValueError("seed set")
    return c

def run(args):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from train import TwoExit
    from graph import export
    c=config(args.config);out=args.output;out.mkdir(parents=True,exist_ok=args.resume)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    evidence=json.loads((ROOT/"web/assets/evidence.json").read_text())["training"]
    x,y,s,h=load_split(args.data,"train")
    if h!={k:v for k,v in evidence["sha256"].items() if k.startswith("train/")}:raise ValueError("training source mismatch")
    tr,va=split_masks(s,c["validation_subjects"])
    if any(set(y[m])!=set(range(6)) for m in (tr,va)):raise ValueError("class coverage")
    mean=x[tr].mean((0,2),dtype=np.float64).astype(np.float32);scale=np.maximum(x[tr].std((0,2),dtype=np.float64),1e-6).astype(np.float32)
    class_count=np.bincount(y[tr],minlength=6)
    manifest={"config":c,"training_source_hashes":h,"train_subjects":sorted(set(s[tr].tolist())),"validation_subjects":sorted(set(s[va].tolist())),"training_counts":class_count.tolist(),"validation_counts":np.bincount(y[va],minlength=6).tolist(),"normalizer_mean":mean.tolist(),"normalizer_scale":scale.tolist(),"torch":torch.__version__,"python":platform.python_version(),"environment":platform.platform(),"config_sha256":hash_file(args.config)}
    mf=out/"protocol.json"
    if args.resume and mf.exists() and json.loads(mf.read_text())!=manifest:raise ValueError("resume protocol mismatch")
    write_json(mf,manifest)
    class Alternative(nn.Module):
        def __init__(self,name):
            super().__init__();width=24 if name=="wide" else 16;self.name=name
            self.register_buffer("mean",torch.tensor(mean).view(1,9,1));self.register_buffer("scale",torch.tensor(scale).view(1,9,1))
            self.c1=nn.Conv1d(9,width,3,padding=2 if name=="dilated" else 1,dilation=2 if name=="dilated" else 1)
            self.extra=nn.Conv1d(width,width,3,padding=1) if name=="shared_deep" else nn.Identity()
            self.s=nn.Linear(width,6);self.c2=nn.Conv1d(width,32,3,padding=1);self.d=nn.Linear(32,6)
        def forward(self,z):
            h=F.relu(self.c1((z-self.mean)/self.scale));h=F.relu(self.extra(h))
            if self.name=="pool":h=F.avg_pool1d(h,2)
            d=F.relu(self.c2(h));return self.s(h.mean(2)),self.d(d.mean(2))
    def make(arch):return TwoExit(mean,scale) if arch=="baseline" else Alternative(arch)
    def output(model,xx):
        model.eval()
        with torch.inference_mode():
            rows=[model(torch.from_numpy(xx[i:i+256])) for i in range(0,len(xx),256)]
        return [torch.cat([r[j] for r in rows]).numpy() for j in range(2)]
    def eval_model(model,xx,yy):
        z=output(model,xx)
        return {m:metrics(yy,v.argmax(1)) for m,v in zip(("shallow","full"),z)}
    def save(state,p):
        temp=p.with_suffix(".tmp");torch.save(state,temp);os.replace(temp,p)
    jobs=[("baseline","uniform",s) for s in c["seeds"]]
    jobs += [(a,"uniform",c["seeds"][0]) for a in c["architecture_candidates"] if a!="baseline"]
    jobs += [("baseline",l,c["seeds"][0]) for l in c["loss_candidates"] if l!="uniform"]
    results=[];start_all=time.monotonic()
    for arch,loss,seed in jobs:
        name=f"{arch}-{loss}-{seed}";torch.manual_seed(seed);model=make(arch)
        params=sum(p.numel() for p in model.parameters())
        if params>c["parameter_cap"]:raise ValueError("parameter cap")
        width=24 if arch=="wide" else 16;length=64 if arch=="pool" else 128
        macs=9*width*3*128+(width*width*3*128 if arch=="shared_deep" else 0)+width*32*3*length+32*6
        opt=torch.optim.Adam(model.parameters(),lr=c["learning_rate"])
        w=torch.tensor(class_count.sum()/(6*class_count),dtype=torch.float32) if loss=="weighted" else None
        history=[];best=-1.;best_epoch=-1;ck=out/(name+".resume.pt");frozen=out/(name+".pt")
        if args.resume and ck.exists():
            state=torch.load(ck,map_location="cpu",weights_only=True)
            if state["protocol_sha256"]!=hash_file(mf):raise ValueError("checkpoint identity")
            model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);history=state["history"];best=state["best"];best_epoch=state["best_epoch"]
        start=time.monotonic()
        for epoch in range(len(history),c["epochs"]):
            if epoch-best_epoch>c["patience"]:break
            model.train();order=np.random.default_rng(seed+10000*epoch).permutation(np.flatnonzero(tr));sums=np.zeros(2)
            for i in range(0,len(order),c["batch_size"]):
                idx=order[i:i+c["batch_size"]];a,d=model(torch.from_numpy(x[idx]));target=torch.from_numpy(y[idx])
                la=F.cross_entropy(a,target,weight=w,label_smoothing=.1 if loss=="smooth" else 0)
                ld=F.cross_entropy(d,target,weight=w,label_smoothing=.1 if loss=="smooth" else 0)
                combined=la+ld*(2 if loss=="deep_weight" else 1)
                if loss=="distill":combined=combined+.5*4*F.kl_div(F.log_softmax(a/2,1),F.softmax(d.detach()/2,1),reduction="batchmean")
                opt.zero_grad();combined.backward();opt.step();sums+=np.array([la.item(),ld.item()])*len(idx)
            z=output(model,x[va]);score=macro_f1(y[va],z[1].argmax(1));validation_losses=[float(F.cross_entropy(torch.from_numpy(v),torch.from_numpy(y[va]))) for v in z]
            history.append({"epoch":epoch,"train_loss":(sums/tr.sum()).tolist(),"validation_loss":validation_losses,"validation_shallow_f1":macro_f1(y[va],z[0].argmax(1)),"validation_full_f1":score})
            if score>best:best=score;best_epoch=epoch;save(model.state_dict(),frozen)
            save({"protocol_sha256":hash_file(mf),"model":model.state_dict(),"optimizer":opt.state_dict(),"history":history,"best":best,"best_epoch":best_epoch},ck)
        model.load_state_dict(torch.load(frozen,map_location="cpu",weights_only=True))
        result={"name":name,"arch":arch,"loss":loss,"seed":seed,"parameters":params,"full_macs_estimate":macs,"validation":eval_model(model,x[va],y[va]),"history":history,"best_epoch":best_epoch,"checkpoint_sha256":hash_file(frozen),"seconds_this_invocation":time.monotonic()-start}
        if arch=="baseline":
            graph=out/(name+".sf");export(graph,model.arrays());result["graph_sha256"]=hash_file(graph)
        results.append(result);print(name,best,flush=True)
    # Freeze architecture and loss winners before reading test files. Fixed baseline seeds all evaluated.
    key=lambda r:(-r["validation"]["full"]["macro_f1"],r["parameters"],r["name"])
    arch_win=min([r for r in results if r["loss"]=="uniform" and r["seed"]==c["seeds"][0]],key=key)
    loss_win=min([r for r in results if r["arch"]=="baseline" and r["seed"]==c["seeds"][0]],key=key)
    frozen={"architecture_winner":arch_win["name"],"loss_winner":loss_win["name"],"candidates":results,"protocol_sha256":hash_file(mf)}
    write_json(out/"frozen.json",frozen);frozen_sha=hash_file(out/"frozen.json")
    tx,ty,ts,th=load_split(args.data,"test")
    if th!={k:v for k,v in evidence["sha256"].items() if k.startswith("test/")} or set(s)&set(ts):raise ValueError("test provenance")
    test={}
    for r in results:
        if r["name"] not in (arch_win["name"],loss_win["name"]) and not(r["arch"]=="baseline" and r["loss"]=="uniform"):continue
        model=make(r["arch"]);path=out/(r["name"]+".pt")
        if hash_file(path)!=r["checkpoint_sha256"]:raise ValueError("checkpoint digest")
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True));test[r["name"]]=eval_model(model,tx,ty)
    seed_values=[test[r["name"]]["full"]["macro_f1"] for r in results if r["arch"]=="baseline" and r["loss"]=="uniform"]
    # Robustness uses original frozen v0.2 checkpoint, not selected candidate.
    if hash_file(args.checkpoint)!="2861dd15d3744571c152be99ab475cd67f7af57b2fd1fbf8245f68291621206a":raise ValueError("original checkpoint hash")
    ref=TwoExit(mean,scale);ref.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True));ref.eval()
    graph=out/"frozen-original.sf";export(graph,ref.arrays())
    if hash_file(graph)!=evidence["graph_sha256"]:raise ValueError("original graph hash")
    robust=[];clean=output(ref,tx);base=clean[1].argmax(1)
    for kind,levels in [("noise",[.01,.05,.1]),("dropout",[1,3]),("bias",[.05,.2]),("scale",[.5,1.5]),("jitter",[1,3]),("rotation",[15,45])]:
        for level in levels:
            z=output(ref,perturb(tx,kind,level,c["robustness_seed"]));p=z[0]-z[0].max(1,keepdims=True);conf=1/np.exp(p).sum(1);route=conf>=.9
            robust.append({"kind":kind,"severity":level,"shallow":metrics(ty,z[0].argmax(1)),"full":metrics(ty,z[1].argmax(1)),"diagnostic_confidence_route_fraction":float(route.mean()),"coverage":1.,"full_label_change_fraction":float((z[1].argmax(1)!=base).mean())})
    if hash_file(out/"frozen.json")!=frozen_sha:raise ValueError("frozen selection modified")
    report={"frozen_sha256":frozen_sha,"test_hashes":th,"test_subjects":sorted(set(ts.tolist())),"test_windows":len(ty),"test":test,"seed_full_mean":float(np.mean(seed_values)),"seed_full_std":float(np.std(seed_values,ddof=1)),"original_clean":{m:metrics(ty,z.argmax(1)) for m,z in zip(("shallow","full"),clean)},"robustness":robust,"external":{"status":"blocked","reason":"HHAR raw sensor units, clock alignment and exact UCI body/total acceleration reconstruction not verified; no fabricated nine-channel transfer."},"seconds":time.monotonic()-start_all}
    write_json(out/"report.json",report);write_json(out/"digests.json",{p.name:hash_file(p) for p in out.iterdir() if p.is_file() and not p.name.endswith(".resume.pt") and p.name!="digests.json"})
    print(json.dumps({"seed_full_mean":report["seed_full_mean"],"seed_full_std":report["seed_full_std"],"architecture":arch_win["name"],"loss":loss_win["name"],"external":report["external"]}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--config",type=Path,default=ROOT/"configs/v07.json");p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--resume",action="store_true");run(p.parse_args())
