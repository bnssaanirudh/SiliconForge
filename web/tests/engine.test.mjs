import {readFileSync,writeFileSync,mkdtempSync,rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {execFileSync} from "node:child_process";
import {createHash} from "node:crypto";
import {test} from "node:test";
import assert from "node:assert/strict";
import {MODEL_SHA256,parseModel,parseWindow,run,sample} from "../engine.mjs";
const modelText=readFileSync(new URL("../assets/har.sf",import.meta.url));
const model=parseModel(modelText.toString());
const binary=new URL("../../build/siliconforge",import.meta.url).pathname;
test("qualified graph matches trusted digest",()=>assert.equal(createHash("sha256").update(modelText).digest("hex"),MODEL_SHA256));
test("browser FP32 matches native model for both forced paths and all demo samples",()=>{
 const dir=mkdtempSync(join(tmpdir(),"sfui-"));
 try {
 for(let k=0;k<3;k++){
  const x=sample(k),input=join(dir,"input.txt");writeFileSync(input,Array.from(x).join(" "));
  for(const mode of ["shallow","full"]){
   const native=JSON.parse(execFileSync(binary,[new URL("../assets/har.sf",import.meta.url).pathname,input,mode],{encoding:"utf8"}));
   const browser=run(model,x,mode);
   assert.equal(browser.label,native.label);
   for(let i=0;i<6;i++)assert.ok(Math.abs(browser.logits[i]-native.logits[i])<=3e-5+3e-4*Math.abs(native.logits[i]));
  }
 }
 }finally{rmSync(dir,{recursive:true,force:true})}
});
test("adaptive routing checks all three decisions",()=>{
 const x=sample(0);
 assert.equal(run(model,x,"auto",0,1).route,"shallow");
 assert.equal(run(model,x,"auto",1,3).route,"full");
 assert.equal(run(model,x,"auto",1,1).route,"abstain");
 assert.equal(run(model,x,"auto",0,0).route,"abstain");
});
test("malformed model or window fails closed",()=>{
 assert.throws(()=>parseModel("SFGRAPH2"));
 assert.throws(()=>parseWindow("0"));
 assert.throws(()=>parseWindow("NaN ".repeat(1152)));
 assert.equal(parseWindow("0 ".repeat(1152)).length,1152);
});

test("stages reflect real executed work",()=>{
 const x=sample(0);
 assert.deepEqual(run(model,x,"auto",1,0).stages,{encoder:false,shallow:false,deep:false});
 assert.deepEqual(run(model,x,"auto",1,1).stages,{encoder:true,shallow:true,deep:false});
 assert.deepEqual(run(model,x,"auto",1,3).stages,{encoder:true,shallow:true,deep:true});
 assert.deepEqual(run(model,x,"full").stages,{encoder:true,shallow:false,deep:true});
});
test("decimal grammar rejects hex, empty fields and overlong tokens",()=>{
 for(const v of ["0x1","NaN","1e999","1_2","0".repeat(129)])assert.throws(()=>parseWindow((v+" ").repeat(1152)));
 assert.throws(()=>parseWindow("0,, "+"0 ".repeat(1151)));
});
