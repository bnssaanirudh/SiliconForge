import {readFileSync,writeFileSync,mkdtempSync,rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {execFileSync} from "node:child_process";
import assert from "node:assert/strict";
import {sample} from "../engine.mjs";
import {verifiedModel,instantiate,benchmark} from "./wasm-harness.mjs";
const model=await verifiedModel(readFileSync("web/assets/har.sf")),bytes=readFileSync("build/experimental.wasm"),wasm=await instantiate(bytes,model);
const tmp=mkdtempSync(join(tmpdir(),"sfwasm-"));
try{
 for(let i=0;i<3;i++)for(const mode of ["shallow","full"]){
  const x=sample(i),f=join(tmp,"window.txt");writeFileSync(f,Array.from(x).join(" "));
  const native=JSON.parse(execFileSync("build/siliconforge",["web/assets/har.sf",f,mode],{encoding:"utf8"})),a=wasm(x,mode);
  a.forEach((v,j)=>assert.ok(Math.abs(v-native.logits[j])<=3e-5+3e-4*Math.abs(native.logits[j])));
 }
 assert.throws(()=>wasm(new Float32Array(1151),"full"));
 console.log(JSON.stringify(await benchmark(bytes,model),null,2));
}finally{rmSync(tmp,{recursive:true,force:true})}
