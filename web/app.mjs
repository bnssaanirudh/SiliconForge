import {PRESETS,encodeSession,decodeSession,readLocal,saveLocal,clearLocal,validatePolicy} from "./session.mjs";
import {ASSET_SHA256} from "./pins.mjs";
import {renderStudy} from "./studies.mjs";
import {CLASSES,MODEL_SHA256,parseModel,parseWindow,run,sample} from "./engine.mjs";
const $=id=>document.getElementById(id);
let model=null,windowData=sample(0),mode="auto",activeRoute="idle",lastStages={encoder:false,shallow:false,deep:false};
const pct=v=>(v*100).toFixed(1)+"%";
const safeText=(id,value)=>$(id).textContent=value;
function canvasSize(canvas){
  const box=canvas.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.max(1,Math.round(box.width*dpr)),h=Math.max(1,Math.round(box.height*dpr));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);return [ctx,box.width,box.height];
}
const channels=["Body acc X","Body acc Y","Body acc Z","Body gyro X","Body gyro Y","Body gyro Z","Total acc X","Total acc Y","Total acc Z"];
const colors=["#d5fa64","#72ccc8","#e4bb85","#b1a5ff","#f394a7","#9bd58b","#f5cf6b","#7ea7eb","#e1e9d5"];
const enabled=channels.map((_,i)=>i<3);let pending=null;
function element(tag,value,cls){const e=document.createElement(tag);if(value!==undefined)e.textContent=value;if(cls)e.className=cls;return e}
function rawTable(){
 const table=element("table");const head=element("thead");const row=element("tr");["Index",...channels].forEach(x=>row.append(element("th",x)));head.append(row);table.append(head);
 const body=element("tbody");for(let t=0;t<128;t++){const r=element("tr");r.append(element("th",t));for(let k=0;k<9;k++)r.append(element("td",windowData[k*128+t].toPrecision(5)));body.append(r)}table.append(body);$("raw-values").replaceChildren(table);
}
function wave(){
 const [c,w,h]=canvasSize($("wave"));c.clearRect(0,0,w,h);
 const count=Number($("zoom").value),start=Math.min(128-count,Number($("offset").value));$("offset").max=128-count;$("offset").value=start;safeText("zoomout",count);safeText("offsetout",start);
 c.strokeStyle="#34423a";c.lineWidth=.7;
 for(let i=0;i<=8;i++){c.beginPath();c.moveTo(i*w/8,0);c.lineTo(i*w/8,h);c.stroke();}
 const visible=enabled.map((v,i)=>v?i:-1).filter(i=>i>=0);
 if(!visible.length){c.fillStyle="#b7c3b8";c.font="12px Arial";c.fillText("Select a channel to plot",12,24);return}
 visible.forEach((k,j)=>{
  let max=0;for(let t=start;t<start+count;t++)max=Math.max(max,Math.abs(windowData[k*128+t]));
  c.strokeStyle="#34423a";c.beginPath();c.moveTo(0,(j+.5)*h/visible.length);c.lineTo(w,(j+.5)*h/visible.length);c.stroke();
  c.beginPath();c.strokeStyle=colors[k];c.lineWidth=1.5;
  for(let t=0;t<count;t++){const x=t*w/(count-1),y=(j+.5)*h/visible.length-windowData[k*128+start+t]/Math.max(max,.1)*h/visible.length*.38;t===0?c.moveTo(x,y):c.lineTo(x,y)}c.stroke();
 });
}
const reduced=matchMedia("(prefers-reduced-motion: reduce)");
channels.forEach((name,i)=>{const l=element("label");const b=element("input");b.type="checkbox";b.checked=enabled[i];b.addEventListener("change",()=>{enabled[i]=b.checked;wave()});l.append(b,element("span",name));$("channel-controls").append(l)});
for(const id of ["zoom","offset"])$(id).addEventListener("input",wave);
function drawChip(ts=0){
  const [c,w,h]=canvasSize($("chip"));c.clearRect(0,0,w,h);
  const scale=Math.min(w/630,h/550),cx=w*.53,cy=h*.55;
  const phase=0;
  function p(x,y,z=0){return [cx+(x-y)*.87*scale,cy+(x+y)*.42*scale-z*scale+phase];}
  function poly(points,fill,stroke="#82927a",lw=.8){c.beginPath();points.forEach((v,i)=>{let [x,y]=p(...v);i?c.lineTo(x,y):c.moveTo(x,y);});c.closePath();if(fill){c.fillStyle=fill;c.fill()}if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke()}}
  function line(points,color,width=1){c.beginPath();points.forEach((v,i)=>{let [x,y]=p(...v);i?c.lineTo(x,y):c.moveTo(x,y)});c.strokeStyle=color;c.lineWidth=width;c.stroke();}
  function prism(x,y,z,sx,sy,depth,top="#212925",edge="#74816e"){
    poly([[x+sx,y,z],[x+sx,y+sy,z],[x+sx,y+sy,z-depth],[x+sx,y,z-depth]],"#0b110d",edge);
    poly([[x,y+sy,z],[x+sx,y+sy,z],[x+sx,y+sy,z-depth],[x,y+sy,z-depth]],"#303b30",edge);
    poly([[x,y,z],[x+sx,y,z],[x+sx,y+sy,z],[x,y+sy,z]],top,edge);
  }
  let glow=c.createRadialGradient(cx,cy-40*scale,0,cx,cy-40*scale,Math.max(w,h)*.55);
  glow.addColorStop(0,"#394b2866");glow.addColorStop(.6,"#151e1550");glow.addColorStop(1,"#10131500");c.fillStyle=glow;c.fillRect(0,0,w,h);
  // Ground-plane traces, independently rendered as a conceptual architecture.
  for(let x=-260;x<=260;x+=23)line([[x,-260,-70],[x,260,-70]],"#6e846415",.6);
  for(let y=-260;y<=260;y+=23)line([[-260,y,-70],[260,y,-70]],"#6e846415",.6);
  const z=-20;prism(-169,-169,z,338,338,18,"#26332b","#768777");
  for(let k=0;k<12;k++){
    const t=-148+k*27;
    prism(t,-183,z+1,13,15,5,"#adb99b","#677954");
    prism(t,169,z+1,13,15,5,"#adb99b","#677954");
    prism(-183,t,z+1,15,13,5,"#adb99b","#677954");
    prism(169,t,z+1,15,13,5,"#adb99b","#677954");
    line([[t,-168,z+.8],[t,-137,z+.8],[t*.72,-102,z+.8]],k%3?"#82ad5080":"#d5fa64",.9);
    line([[-168,t,z+.8],[-137,t,z+.8],[-102,t*.72,z+.8]],"#91ad6870",.8);
    line([[t,168,z+.8],[t,137,z+.8],[t*.72,102,z+.8]],"#91ad6870",.8);
    line([[168,t,z+.8],[137,t,z+.8],[102,t*.72,z+.8]],"#91ad6870",.8);
  }
  prism(-105,-105,5,210,210,22,"#121c16","#a2ae8a");
  for(let x=-92;x<91;x+=14)for(let y=-92;y<91;y+=14){poly([[x,y,6],[x+8,y,6],[x+8,y+8,6],[x,y+8,6]],"#3f5541","#65794b",.35);}
  // Lifted computational layers with individually drawn processing cells.
  const depths=[44,97,150];
  for(let layer=0;layer<3;layer++){
    const zz=depths[layer],s=layer===2?125:176,lo=-s/2;
    const active=[lastStages.encoder,lastStages.shallow,lastStages.deep][layer];
    for(const [x,y] of [[lo,lo],[lo+s,lo],[lo,lo+s],[lo+s,lo+s]])line([[x,y,layer===0?5:depths[layer-1]],[x,y,zz]],active?"#bce85c88":"#7d907044",.8);
    prism(lo,lo,zz,s,s,8,active?"#3e5132":"#29342b",active?"#d5fa64cc":"#76866e");
    const count=layer===2?5:8,cell=(s-20)/count;
    for(let x=0;x<count;x++)for(let y=0;y<count;y++){
      const xx=lo+10+x*cell,yy=lo+10+y*cell;
      const light=(x+y+layer)%3===0;
      poly([[xx,yy,zz+.8],[xx+cell-3,yy,zz+.8],[xx+cell-3,yy+cell-3,zz+.8],[xx,yy+cell-3,zz+.8]],active?(light?"#a6c85b":"#586e3f"):"#354137",active?"#b7d97b90":"#586654",.4);
    }
  }
  const [ax,ay]=p(65,-65,150);
  c.font="10px ui-monospace, monospace";c.fillStyle="#c6d3c1";
  c.beginPath();c.moveTo(ax,ay);c.lineTo(ax+35*scale,ay-28*scale);c.lineTo(Math.min(w-20,ax+130*scale),ay-28*scale);c.strokeStyle="#95aa8c";c.stroke();
  c.fillText("CONDITIONAL",Math.min(w-87,ax+39*scale),ay-34*scale);
  const [bx,by]=p(-90,90,44);c.beginPath();c.moveTo(bx,by);c.lineTo(bx-25*scale,by-16*scale);c.lineTo(Math.max(12,bx-105*scale),by-16*scale);c.stroke();c.fillText("ENCODER",Math.max(12,bx-104*scale),by-22*scale);

}
function stat(container,label,value){
  const line=document.createElement("div");line.className="ev-stat";const s=document.createElement("span"),v=document.createElement("strong");s.textContent=label;v.textContent=value;line.append(s,v);container.append(line);
}
function displayEvidence(e){
  const t=e.training.test,p=e.parity;
  safeText("f1metric",pct(t.full_macro_f1));safeText("testmetric",e.training.counts.test.toLocaleString("en-US"));safeText("paritymetric",p.test_windows+" / "+p.test_windows);
  const q=$("quality"),err=$("errors");q.replaceChildren();err.replaceChildren();
  stat(q,"Shallow macro-F1",pct(t.shallow_macro_f1));stat(q,"Full macro-F1",pct(t.full_macro_f1));stat(q,"Validation-selected policy (test)",pct(t.routed_macro_f1));
  safeText("split",e.training.counts.train+" training / "+e.training.counts.validation+" validation / "+e.training.counts.test+" test windows. Frozen policy accepted "+pct(t.early_fraction)+" early exits on test.");
  stat(err,"C++ shallow",p.native_max_abs_error[0].toExponential(2));stat(err,"C++ deep",p.native_max_abs_error[1].toExponential(2));stat(err,"ONNX shallow",p.onnx_max_abs_error[0].toExponential(2));stat(err,"ONNX deep",p.onnx_max_abs_error[1].toExponential(2));stat(err,"Class agreement",p.native_and_onnx_class_agreement?"100%":"Not verified");
}
function updateControls(){safeText("confout",$("confidence").value+"%");safeText("budgetout",Number($("budget").value).toFixed(1)+" ms");$("confidence").disabled=mode!=="auto";$("budget").disabled=mode!=="auto"}
function execute(){
  if(!model)return;
  try{
    const result=run(model,windowData,mode,Number($("confidence").value)/100,Number($("budget").value));
    activeRoute=result.route;lastStages=result.stages;drawChip();$("node-in").classList.toggle("on",result.stages.encoder);$("node-shallow").classList.toggle("on",result.stages.shallow);
    $("node-full").classList.toggle("on",result.stages.deep);safeText("decision-confidence",result.shallow_confidence===null?"Shallow head not evaluated":("Shallow confidence "+pct(result.shallow_confidence)+(mode==="auto"?" / threshold "+$("confidence").value+"%":" / forced path")));
    safeText("route",result.route==="abstain"?"ABSTAIN / NO LABEL":result.route.toUpperCase()+" / ACCEPTED");
    safeText("prediction",result.label===undefined?"No prediction":CLASSES[result.label]);safeText("reason",result.reason);
    safeText("result-confidence",result.confidence===undefined?"—":pct(result.confidence));safeText("timing","Browser execution: "+result.browser_ms.toFixed(2)+" ms");
    const list=$("probabilities");list.replaceChildren();
    if(result.probabilities)result.probabilities.forEach((p,i)=>{
      const el=document.createElement("div");el.className="prob";const top=document.createElement("div");top.className="prob-top";const a=document.createElement("span"),b=document.createElement("span");a.textContent=CLASSES[i];b.textContent=pct(p);top.append(a,b);const bar=document.createElement("div"),fill=document.createElement("i");bar.className="bar";fill.style.width=(p*100)+"%";bar.append(fill);el.append(top,bar);list.append(el);
    });
  }catch(e){activeRoute="idle";lastStages={encoder:false,shallow:false,deep:false};drawChip();$("node-in").classList.remove("on");safeText("route","INPUT ERROR");safeText("prediction","No prediction");safeText("reason",e.message);safeText("result-confidence","—");safeText("timing","Browser execution: —");$("probabilities").replaceChildren();$("node-shallow").classList.remove("on");$("node-full").classList.remove("on")}
}
document.querySelectorAll(".sample").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll(".sample").forEach(x=>{x.classList.toggle("active",x===b);x.setAttribute("aria-pressed",String(x===b))});windowData=sample(Number(b.dataset.sample));$("comparison").replaceChildren();safeText("signal-kind","SYNTHETIC STIMULUS");safeText("signal-note","Generated input for exploration, not an actual activity recording or a model-quality test.");wave();rawTable();execute()}));
document.querySelectorAll(".mode button").forEach(b=>b.addEventListener("click",()=>{mode=b.dataset.mode;document.querySelectorAll(".mode button").forEach(x=>{x.classList.toggle("active",x===b);x.setAttribute("aria-pressed",String(x===b))});updateControls();execute()}));
for(const id of ["confidence","budget"]){$(id).addEventListener("input",updateControls);$(id).addEventListener("change",execute)}
$("run").addEventListener("click",execute);
$("upload").addEventListener("change",async e=>{
 const f=e.target.files[0];if(!f)return;pending=null;$("upload-preview").hidden=true;
 try{if(f.size>250000)throw Error("Window file too large");pending=parseWindow(await f.text());safeText("preview-info","Validated 9 × 128 values. First channel starts: "+Array.from(pending.slice(0,4),x=>x.toPrecision(4)).join(", ")+". Order: body acceleration, body gyroscope, total acceleration; each X/Y/Z.");$("upload-preview").hidden=false;safeText("signal-note","Review the preview before accepting. No data is transmitted.");}
 catch(err){safeText("signal-note","Upload rejected: "+err.message+"; previous input retained.")}
 finally{e.target.value=""}
});
$("accept-upload").addEventListener("click",()=>{if(!pending)return;windowData=pending;pending=null;$("comparison").replaceChildren();$("upload-preview").hidden=true;document.querySelectorAll(".sample").forEach(b=>{b.classList.remove("active");b.setAttribute("aria-pressed","false")});safeText("signal-kind","LOCAL UPLOADED WINDOW");safeText("signal-note","Validated locally; channel ordering remains the uploader's responsibility.");wave();rawTable();execute()});
$("cancel-upload").addEventListener("click",()=>{pending=null;$("upload-preview").hidden=true;safeText("signal-note","Upload cancelled; previous input retained.")});
const options=()=>[Number($("confidence").value)/100,Number($("budget").value)];
$("compare").addEventListener("click",()=>{const box=$("comparison");box.className="comparison";box.replaceChildren();try{for(const m of ["shallow","full","auto"]){const r=run(model,windowData,m,...options());const item=element("div",m);item.append(element("b",r.label===undefined?"No prediction":CLASSES[r.label]),element("span",r.route+" · "+r.browser_ms.toFixed(2)+" ms"));box.append(item)}}catch(e){box.textContent=e.message}});
$("export-policy").addEventListener("click",()=>{const [threshold,budget_ms]=options();const url=URL.createObjectURL(new Blob([JSON.stringify({schema:1,mode,threshold,budget_ms,shallow_ms:1,full_ms:3,cost_source:"illustrative_browser",model_sha256:MODEL_SHA256},null,2)],{type:"application/json"}));const a=element("a");a.href=url;a.download="siliconforge-policy.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
const currentPolicy=()=>({mode,threshold:Number($("confidence").value)/100,budget_ms:Number($("budget").value)});
let previous=null,committed=currentPolicy();
function sessionStatus(message){safeText("session-status",message)}
function persist(){
 if(!$("session-opt-in").checked)return;
 try{saveLocal(localStorage,currentPolicy());sessionStatus("Policy saved locally. No sensor data saved.")}
 catch(e){$("session-opt-in").checked=false;sessionStatus("Local storage unavailable: "+e.message)}
}
function recordPolicy(){
 const p=currentPolicy();if(JSON.stringify(p)!==JSON.stringify(committed)){previous=committed;committed=p;$("session-undo").disabled=false;persist();$("comparison").replaceChildren()}
}
function applyPolicy(p,record=true){
 p=validatePolicy(p);mode=p.mode;$("confidence").value=p.threshold*100;$("budget").value=p.budget_ms;
 document.querySelectorAll(".mode button").forEach(b=>{b.classList.toggle("active",b.dataset.mode===mode);b.setAttribute("aria-pressed",String(b.dataset.mode===mode))});
 updateControls();execute();if(record)recordPolicy();
}
document.querySelectorAll(".mode button").forEach(b=>b.addEventListener("click",recordPolicy));
for(const id of ["confidence","budget"])$(id).addEventListener("change",recordPolicy);
$("policy-preset").addEventListener("change",e=>{const p=PRESETS[e.target.value];if(p)applyPolicy(p);e.target.value=""});
$("session-undo").addEventListener("click",()=>{if(!previous)return;applyPolicy(previous,false);committed=currentPolicy();previous=null;$("session-undo").disabled=true;$("comparison").replaceChildren();persist();});
$("session-opt-in").addEventListener("change",()=>{if($("session-opt-in").checked)persist();else{try{clearLocal(localStorage);sessionStatus("Saved policy removed; storage disabled.")}catch(e){sessionStatus("Could not remove storage: "+e.message)}}});
$("session-clear").addEventListener("click",()=>{try{clearLocal(localStorage);$("session-opt-in").checked=false;sessionStatus("Saved policy removed.");}catch(e){sessionStatus("Could not remove storage: "+e.message)}});
$("session-export").addEventListener("click",()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(encodeSession(currentPolicy()),null,2)],{type:"application/json"}));const a=element("a");a.href=url;a.download="siliconforge-session.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);sessionStatus("Policy-only session exported.")});
$("session-import").addEventListener("change",async e=>{const f=e.target.files[0];if(!f)return;try{if(f.size>4096)throw Error("Session too large");applyPolicy(decodeSession(await f.text()));sessionStatus("Policy-only session imported.")}catch(err){sessionStatus("Import rejected: "+err.message)}finally{e.target.value=""}});
try{const saved=readLocal(localStorage);if(saved){$("session-opt-in").checked=true;applyPolicy(saved,false);committed=currentPolicy();sessionStatus("Restored saved policy; no sensor data restored.")}}catch(e){sessionStatus("Saved session unavailable or incompatible.")}
new ResizeObserver(wave).observe($("wave"));new ResizeObserver(()=>drawChip()).observe($("chip"));updateControls();rawTable();wave();drawChip();
async function verified(path,expected){
 const response=await fetch(path,{cache:"no-store"});if(!response.ok)throw Error("Could not load "+path);
 const bytes=await response.arrayBuffer();if(!globalThis.crypto?.subtle)throw Error("Secure digest API unavailable");
 const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),b=>b.toString(16).padStart(2,"0")).join("");
 if(digest!==expected)throw Error("Asset provenance mismatch: "+path);
 return new TextDecoder().decode(bytes);
}
async function loadModel(){
 model=null;$("run").disabled=true;$("compare").disabled=true;$("retry").hidden=true;safeText("model-status","VERIFYING MODEL");
 try{
  const [graph,evidenceText]=await Promise.all([verified("assets/har.sf",MODEL_SHA256),verified("assets/evidence.json",ASSET_SHA256.evidence)]);
  const evidence=JSON.parse(evidenceText);if(evidence.training.graph_sha256!==MODEL_SHA256||evidence.parity.status!=="passed")throw Error("Model provenance mismatch");
  model=parseModel(graph);displayEvidence(evidence);safeText("model-status","DIGEST VERIFIED");safeText("digest",MODEL_SHA256);$("run").disabled=false;$("compare").disabled=false;execute();
 }catch(e){safeText("model-status","UNAVAILABLE");safeText("reason",e.message+" — serve via localhost or HTTPS.");safeText("digest","Model verification did not complete.");$("retry").hidden=false}
}
$("retry").addEventListener("click",loadModel);loadModel();
try{const data=JSON.parse(await verified("assets/studies.json",ASSET_SHA256.studies));safeText("bench-status","Study manifests verified against pinned digests.");let selected="optimizer";renderStudy($("study"),data,selected);safeText("qualification-state",data.hardening.status+"; "+data.research.external.reason);document.querySelectorAll("[data-study]").forEach(b=>b.addEventListener("click",()=>{selected=b.dataset.study;document.querySelectorAll("[data-study]").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));renderStudy($("study"),data,selected)}))}catch(e){safeText("bench-status","Study evidence unavailable: "+e.message)}
