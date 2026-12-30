"""Seeded malformed-input corpus, bounded subprocess and redacted diagnostics."""
import argparse,hashlib,json,os,random,subprocess,tempfile
from pathlib import Path
import numpy as np
from graph import fixture,export
from benchmark import ROOT,write_json
from binary_model import encode

def run(binary,out,seed=2026):
    rng=random.Random(seed);cases=[]
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);model=d/"model";window=d/"window";profile=d/"profile"
        arrays,x=fixture(seed);export(model,arrays);good=model.read_bytes();np.savetxt(window,x,fmt="%.9g");valid=window.read_bytes()
        def invoke(name,args,expected=2):
            p=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True,timeout=10)
            ok=p.returncode==expected and (bool(p.stdout) if expected==0 else not p.stdout) and "AddressSanitizer" not in p.stderr and "runtime error:" not in p.stderr
            cases.append({"name":name,"returncode":p.returncode,"expected":expected,"passed":ok,"diagnostic_sha256":hashlib.sha256(p.stderr.encode()).hexdigest()})
            if not ok:raise ValueError("hardening corpus failure: "+name)
        invoke("valid_control",[model,window,"full"],0)
        invalid=["nan","inf","-inf","0x1p0","1e9999","1e","1,2","1.2.3","--1","1e-9999","1"*130,"1\x00","1_2","3.5e38"]
        for i,s in enumerate(invalid):
            model.write_bytes(good);window.write_bytes(s.encode()+b" "+b"0 "*1151);invoke("window_decimal_"+str(i),[model,window,"full"])
            window.write_bytes(valid);a=good.split();a[1]=s.encode();model.write_bytes(b" ".join(a));invoke("model_decimal_"+str(i),[model,window,"full"])
            model.write_bytes(good)
            if "\x00" not in s:invoke("policy_decimal_"+str(i),[model,window,"auto",s,2,1,2])
        for i in range(32):
            model.write_bytes(good[:rng.randrange(len(good)//2)]);invoke("model_truncation_"+str(i),[model,window,"full"])
            model.write_bytes(good);window.write_bytes(valid[:rng.randrange(len(valid)//2)]);invoke("window_truncation_"+str(i),[model,window,"full"]);window.write_bytes(valid)
        blob=encode(arrays)
        for i in range(32):
            bad=bytearray(blob);bad[rng.randrange(len(bad))]^=1;model.write_bytes(bad);invoke("binary_mutation_"+str(i),[model,window,"full"])
        model.write_bytes(good);window.write_bytes(valid+b" 0");invoke("trailing_window",[model,window,"full"]);window.write_bytes(valid)
        model.write_bytes(good+b" 0");invoke("trailing_model",[model,window,"full"]);model.write_bytes(good)
        for p,lim,args in [(model,1048576,[model,window,"full"]),(window,131072,[model,window,"full"])]:
            old=p.read_bytes()
            with p.open("wb") as f:f.truncate(lim+1)
            invoke("oversized_"+p.name,args);p.write_bytes(old)
        invoke("missing_model",[d/"missing",window,"full"])
        invoke("invalid_budget",[model,window,"auto",0,10001,1,2])
        invoke("invalid_mode",[model,window,"invalid"])
        identity=json.loads(subprocess.check_output([str(binary),"profile-id",str(model)],text=True))
        import time
        fields=["SFCOST1",identity["model_sha256"],identity["host_sha256"],identity["binary_sha256"],"ns",str(int(time.time())),"3600","1000","2000","1000"]
        for i in range(12):
            f=fields.copy();f[5 if i==0 else 7]=("0" if i==0 else invalid[i]);profile.write_text(" ".join(f));invoke("profile_mutation_"+str(i),[ "policy",model,window,profile,0,100,1])
        profile.write_text(" ".join(fields));invoke("valid_profile",["policy",model,window,profile,0,100,1],0)
    result={"status":"passed","seed":seed,"cases":cases,"count":len(cases),"binary_sha256":hashlib.sha256(Path(binary).read_bytes()).hexdigest(),"raw_user_data":False}
    write_json(out,result);print(json.dumps({"status":"passed","cases":len(cases)}));return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,default=ROOT/"build/siliconforge");p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.binary,a.output)
