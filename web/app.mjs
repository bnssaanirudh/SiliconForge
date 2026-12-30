import {CLASSES,MODEL_SHA256,parseModel,parseWindow,run,sample} from "./engine.mjs";
const $=id=>document.getElementById(id);
let model=null,windowData=sample(0),mode="auto",activeRoute="idle";
const pct=v=>(v*100).toFixed(1)+"%";
const safeText=(id,value)=>$(id).textContent=value;
function canvasSize(canvas){
  const box=canvas.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.max(1,Math.round(box.width*dpr)),h=Math.max(1,Math.round(box.height*dpr));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);return [ctx,box.width,box.height];
}
function wave(){
  const [c,w,h]=canvasSize($("wave"));c.clearRect(0,0,w,h);
  c.strokeStyle="#34423a";c.lineWidth=.7;
  for(let i=0;i<=8;i++){c.beginPath();c.moveTo(i*w/8,0);c.lineTo(i*w/8,h);c.stroke();}
  for(let j=0;j<=6;j++){c.beginPath();c.moveTo(0,j*h/6);c.lineTo(w,j*h/6);c.stroke();}
  const colors=["#d5fa64","#72ccc8","#e4bb85"];
  for(let k=0;k<3;k++){
    let max=0;for(let t=0;t<128;t++)max=Math.max(max,Math.abs(windowData[k*128+t]));
    c.beginPath();c.strokeStyle=colors[k];c.lineWidth=1.4;
    for(let t=0;t<128;t++){const x=t*w/127,y=(k+.5)*h/3-windowData[k*128+t]/Math.max(max,.1)*h*.13;t===0?c.moveTo(x,y):c.lineTo(x,y);}
    c.stroke();
  }
}
const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
function drawChip(ts=0){
  const [c,w,h]=canvasSize($("chip"));c.clearRect(0,0,w,h);
  const scale=Math.min(w/630,h/550),cx=w*.53,cy=h*.55;
  const phase=reduced?0:Math.sin(ts/2300)*3;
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
    const active=layer===0||activeRoute==="full"||((activeRoute==="shallow"||activeRoute==="idle")&&layer===1);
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
  if(!reduced)requestAnimationFrame(drawChip);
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
    activeRoute=result.route;if(reduced)drawChip();$("node-shallow").classList.toggle("on",result.route!=="abstain"||Number($("budget").value)>=1);
    $("node-full").classList.toggle("on",result.route==="full");
    safeText("route",result.route==="abstain"?"ABSTAIN / NO LABEL":result.route.toUpperCase()+" / ACCEPTED");
    safeText("prediction",result.label===undefined?"No prediction":CLASSES[result.label]);safeText("reason",result.reason);
    safeText("result-confidence",result.confidence===undefined?"—":pct(result.confidence));safeText("timing","Browser execution: "+result.browser_ms.toFixed(2)+" ms");
    const list=$("probabilities");list.replaceChildren();
    if(result.probabilities)result.probabilities.forEach((p,i)=>{
      const el=document.createElement("div");el.className="prob";const top=document.createElement("div");top.className="prob-top";const a=document.createElement("span"),b=document.createElement("span");a.textContent=CLASSES[i];b.textContent=pct(p);top.append(a,b);const bar=document.createElement("div"),fill=document.createElement("i");bar.className="bar";fill.style.width=(p*100)+"%";bar.append(fill);el.append(top,bar);list.append(el);
    });
  }catch(e){activeRoute="idle";safeText("route","INPUT ERROR");safeText("prediction","No prediction");safeText("reason",e.message);safeText("result-confidence","—");safeText("timing","Browser execution: —");$("probabilities").replaceChildren();$("node-shallow").classList.remove("on");$("node-full").classList.remove("on")}
}
document.querySelectorAll(".sample").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll(".sample").forEach(x=>x.classList.toggle("active",x===b));windowData=sample(Number(b.dataset.sample));safeText("signal-kind","SYNTHETIC STIMULUS");safeText("signal-note","Generated input for exploration, not an actual activity recording or a model-quality test.");wave();execute()}));
document.querySelectorAll(".mode button").forEach(b=>b.addEventListener("click",()=>{mode=b.dataset.mode;document.querySelectorAll(".mode button").forEach(x=>{x.classList.toggle("active",x===b);x.setAttribute("aria-pressed",String(x===b))});updateControls();execute()}));
for(const id of ["confidence","budget"]){$(id).addEventListener("input",updateControls);$(id).addEventListener("change",execute)}
$("run").addEventListener("click",execute);
$("upload").addEventListener("change",async e=>{const f=e.target.files[0];if(!f)return;try{if(f.size>250000)throw Error("Window file too large");windowData=parseWindow(await f.text());document.querySelectorAll(".sample").forEach(b=>b.classList.remove("active"));safeText("signal-kind","LOCAL UPLOADED WINDOW");safeText("signal-note","File is processed locally, not transmitted. Input must be 9 × 128 channel-major samples.");wave();execute()}catch(err){safeText("signal-note","Upload rejected: "+err.message+"; previous input retained.")}finally{e.target.value=""}});
new ResizeObserver(wave).observe($("wave"));if(reduced)new ResizeObserver(()=>drawChip()).observe($("chip"));updateControls();wave();requestAnimationFrame(drawChip);
try{
  const [response,evidenceReq]=await Promise.all([fetch("assets/har.sf"),fetch("assets/evidence.json")]);
  if(!response.ok||!evidenceReq.ok)throw Error("Could not load model/evidence");
  const bytes=await response.arrayBuffer(),evidence=await evidenceReq.json();
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),b=>b.toString(16).padStart(2,"0")).join("");
  if(digest!==MODEL_SHA256||digest!==evidence.training.graph_sha256||evidence.parity.status!=="passed")throw Error("Model provenance mismatch");
  model=parseModel(new TextDecoder().decode(bytes));displayEvidence(evidence);safeText("model-status","DIGEST VERIFIED");safeText("digest",digest);$("run").disabled=false;execute();
}catch(e){safeText("model-status","UNAVAILABLE");safeText("reason",e.message+" — serve via localhost or HTTPS.");safeText("digest","Model verification did not complete.");}
