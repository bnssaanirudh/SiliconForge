import {parseModel,MODEL_SHA256,run,sample} from "../engine.mjs";
export async function verifiedModel(bytes){
 const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),b=>b.toString(16).padStart(2,"0")).join("");
 if(digest!==MODEL_SHA256)throw Error("Model hash mismatch");
 return parseModel(new TextDecoder().decode(bytes));
}
export async function instantiate(bytes,model){
 const {instance}=await WebAssembly.instantiate(bytes,{}),e=instance.exports;
 if(e.memory.buffer.byteLength!==131072)throw Error("Unexpected memory");
 const mem=e.memory.buffer,w=new Float32Array(mem,e.sf_weights(),2334),x=new Float32Array(mem,e.sf_input(),1152),out=new Float32Array(mem,e.sf_logits(),6);
 let i=0;for(const a of model){w.set(a,i);i+=a.length;}if(i!==2334)throw Error("Weights");
 return (v,mode)=>{
  if(v.length!==1152||v.some(x=>!Number.isFinite(x))||!["shallow","full"].includes(mode))throw Error("Invalid window/mode");
  x.set(v);if(e.sf_infer(mode==="shallow"?0:1)!==0)throw Error("WASM rejected input");return Array.from(out);
 };
}
export async function benchmark(bytes,model){
 const wasm=await instantiate(bytes,model),inputs=Array.from({length:3},(_,i)=>sample(i));
 let maxError=0;for(const x of inputs)for(const mode of ["shallow","full"]){
  const a=wasm(x,mode),b=run(model,x,mode).logits;
  for(let i=0;i<6;i++){maxError=Math.max(maxError,Math.abs(a[i]-b[i]));if(Math.abs(a[i]-b[i])>3e-5+3e-4*Math.abs(b[i]))throw Error("Parity mismatch");}
 }
 const times={};
 for(const mode of ["shallow","full"]){
  for(const [name,fn] of [["wasm_logits",wasm],["javascript_with_postprocessing",(x,m)=>run(model,x,m).logits]]){
   for(let t=0;t<12;t++)fn(inputs[t%3],mode);
   const durations=[];for(let trial=0;trial<5;trial++){const a=performance.now();for(let i=0;i<60;i++)fn(inputs[i%3],mode);durations.push((performance.now()-a)/60)}
   durations.sort((a,b)=>a-b);times[mode+"/"+name]={median_ms:durations[2],trials_ms:durations};
  }
 }
 return {max_absolute_error:maxError,scope:"Synthetic forced exits, WASM logits vs JS logits + prediction postprocessing; not equal timer scope",memory_bytes:131072,times,cross_origin_isolated:globalThis.crossOriginIsolated??false};
}
