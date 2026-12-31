export const CLASSES = ["Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Laying"];
const C=9,T=128,H=16,D=32,K=6;
const sizes=[C,C,H*C*3,H,K*H,K,D*H*3,D,K*D,K];
export const MODEL_SHA256="03668711bca42e1b3a479683fab767b052746a2ef408f5a1e88887ed381983a8";
export function parseModel(text){
  const tokens=text.trim().split(/\s+/);
  if(tokens.shift()!=="SFGRAPH1"||tokens.length!==sizes.reduce((a,b)=>a+b,0))throw Error("Invalid model format");
  if(tokens.some(t=>!Number.isFinite(Number(t))))throw Error("Nonfinite model");
  let i=0;const m=sizes.map(n=>Float32Array.from(tokens.slice(i,i+=n),Number));
  if(m.some(a=>a.some(v=>!Number.isFinite(v)))||m[1].some(v=>v<=0))throw Error("Invalid model weights");
  return m;
}
function conv(x,w,b,ci,co){
  const y=new Float32Array(co*T);
  for(let o=0;o<co;o++)for(let t=0;t<T;t++){
    let sum=b[o];
    for(let i=0;i<ci;i++)for(let k=0;k<3;k++){
      const p=t+k-1;if(p>=0&&p<T)sum=Math.fround(sum+Math.fround(x[i*T+p]*w[(o*ci+i)*3+k]));
    }
    if(!Number.isFinite(sum))throw Error("Activation overflow");
    y[o*T+t]=Math.max(0,sum);
  }
  return y;
}
function head(x,w,b,ci){
  const avg=new Float32Array(ci),v=Float32Array.from(b);
  for(let i=0;i<ci;i++){for(let t=0;t<T;t++)avg[i]=Math.fround(avg[i]+x[i*T+t]);avg[i]=Math.fround(avg[i]/T);}
  for(let o=0;o<K;o++)for(let i=0;i<ci;i++)v[o]=Math.fround(v[o]+Math.fround(w[o*ci+i]*avg[i]));
  if(v.some(z=>!Number.isFinite(z)))throw Error("Activation overflow");
  return v;
}
function prediction(logits){
  const label=logits.indexOf(Math.max(...logits));
  const exps=Array.from(logits,z=>Math.exp(z-logits[label])),sum=exps.reduce((a,b)=>a+b,0);
  const probabilities=exps.map(e=>e/sum);
  return {label,confidence:probabilities[label],probabilities,logits:Array.from(logits)};
}
export function parseWindow(text){
  if(text.length>250000)throw Error("Window file too large");
  const trimmed=text.trim();
  if(/^,|,$|,\s*,/.test(trimmed))throw Error("Missing numeric field");
  const tokens=trimmed.split(/[\s,]+/);
  if(tokens.some(v=>v.length>128||! /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(v)))throw Error("Invalid decimal field");
  const values=tokens.map(Number);
  if(values.length!==C*T||values.some(x=>!Number.isFinite(x)))throw Error("Expected 1,152 finite channel-major values");
  const a=Float32Array.from(values);
  if(a.some(v=>!Number.isFinite(v)))throw Error("Window outside FP32 range");
  return a;
}
export function run(model,window,mode="auto",threshold=.85,budget=3,shallow=1,full=3){
  if(!["auto","full","shallow"].includes(mode)||![threshold,budget,shallow,full].every(Number.isFinite)||threshold<0||threshold>1||budget<0||shallow<=0||full<shallow)throw Error("Invalid routing settings");
  if(window.length!==C*T||window.some(v=>!Number.isFinite(v)))throw Error("Invalid input window");
  const t=performance.now();const stages={encoder:false,shallow:false,deep:false};let shallow_confidence=null;const finish=(route,pred={},reason="")=>({route,...pred,reason,stages,shallow_confidence,browser_ms:performance.now()-t});
  if(mode==="auto"&&budget<shallow)return finish("abstain",{},"Budget below estimated shallow cost");
  const [mean,scale,w1,b1,ws,bs,w2,b2,wd,bd]=model;
  const x=Float32Array.from(window,(v,i)=>Math.fround(Math.fround(v-mean[Math.floor(i/T)])/scale[Math.floor(i/T)]));
  if(x.some(v=>!Number.isFinite(v)))throw Error("Normalization overflow");
  const a=conv(x,w1,b1,C,H);stages.encoder=true;
  if(mode!=="full"){
    const s=prediction(head(a,ws,bs,H));stages.shallow=true;shallow_confidence=s.confidence;
    if(mode==="shallow"||s.confidence>=threshold)return finish("shallow",s,"Shallow result accepted");
    if(budget<full)return finish("abstain",{},"Confidence below threshold; deeper path exceeds budget");
  }
  stages.deep=true;return finish("full",prediction(head(conv(a,w2,b2,H,D),wd,bd,D)),"Deep result computed");
}
export function sample(kind=0){
  // Synthetic visualization stimulus, not measured HAR samples.
  return Float32Array.from({length:C*T},(_,i)=>{
    const c=Math.floor(i/T),t=i%T,a=t/128*Math.PI*2,walk=kind===0||kind===1;
    return Math.fround((c>=6&&c===8?.75:0)+(walk?.55:.025)*Math.sin(a*(kind===1?6:3)+c*.85)+(kind===1?.19:.06)*Math.cos(a*7+c*2));
  });
}
