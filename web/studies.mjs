const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e};
const num=(n,d=2)=>Number(n).toFixed(d),pct=n=>num(n*100)+"%",us=n=>num(n/1000)+" µs";
export function renderStudy(root,data,view){
 root.replaceChildren();
 function card(title,subtitle,version,wide=false){
  const c=el("article",undefined,"study-card"+(wide?" wide":""));c.append(el("h3",title),el("p",subtitle));root.append(c);
  const a=el("a","Source: v0."+version+" qualification CI ↗");a.href="https://github.com/bnssaanirudh/SiliconForge/actions/runs/"+data.sources[version].run;a.target="_blank";a.rel="noopener";c.append(a);return c;
 }
 function table(c,headers,rows){const wrapper=el("div",undefined,"scroll-table"),t=el("table",undefined,"study-table"),head=el("thead"),hr=el("tr");headers.forEach(h=>hr.append(el("th",h)));head.append(hr);t.append(head);const body=el("tbody");rows.forEach(row=>{const r=el("tr");row.forEach((v,i)=>r.append(el(i?"td":"th",v)));body.append(r)});t.append(body);wrapper.append(t);c.append(wrapper)}
 function chart(c,rows,format){const max=Math.max(...rows.map(x=>x[1]),1e-9);rows.forEach(([label,value])=>{const r=el("div",undefined,"chart-row"),track=el("div",undefined,"chart-track"),fill=el("i");fill.style.width=(100*value/max)+"%";track.append(fill);r.append(el("span",label),track,el("span",format(value),"chart-value"));c.append(r)})}
 if(view==="optimizer"){
  const o=data.optimizer,c=card("Native full-path latency","Matched host: "+o.host+". 96 held-out windows, three processes. Lower is better.",5,true);
  chart(c,Object.entries(o.timing).map(([k,v])=>[k,v.full.heldout_or_synthetic.p50]),us);
  table(c,["Kernel","Shallow p50","Full p50","Full p95","Full p99"],Object.entries(o.timing).map(([k,v])=>[k,us(v.shallow.heldout_or_synthetic.p50),us(v.full.heldout_or_synthetic.p50),us(v.full.heldout_or_synthetic.p95),us(v.full.heldout_or_synthetic.p99)]));
  const speed=card("Paired speedup","Same-host forced full vs reference; three process trials.",5);speed.append(el("div",num(o.summary.measured_speedup)+"×","big"),el("p","Bootstrap interval "+o.summary.speedup_interval.map(v=>num(v)).join("–")+"×; no universal speed guarantee."));
  const batch=card("96-window full batch","Includes thread launch and join. Windows per second.",5);chart(batch,o.batch.filter(x=>!x.mixed).map(x=>[x.workers+" workers",x.throughput_windows_s]),x=>Math.round(x).toLocaleString());
  const mem=card("Memory and allocation","Peak process RSS is not workspace or measured allocation.",5,true);table(mem,["Kernel","Workspace B","Allocations","Peak RSS KiB"],Object.entries(o.memory).map(([k,v])=>[k,v.workspace_bytes,v.allocation_calls,v.process_peak_rss_kib]));
 }else if(view==="interop"){
  const i=data.interop,c=card("Runtime comparison","Matched "+i.host+". Forced full, batch 1 median.",6,true);
  chart(c,Object.entries(i.timing).filter(([k])=>k.endsWith("/full/1")).map(([k,v])=>[k.split("/")[0],v.p50_ns]),us);
  table(c,["Backend / path / batch","p50 per call","p95 per call","Windows/s"],Object.entries(i.timing).map(([k,v])=>[k,us(v.p50_ns),us(v.p95_ns),Math.round(v.throughput_windows_s).toLocaleString()]));
  c.append(el("p",i.limitations+" p99 is not available in this frozen summary."));
 }else if(view==="policy"){
  const p=data.policy;const c=card("Quality and cost","Official held-out test, original reference host. The frozen adaptive policy collapsed to fixed shallow.",4,true);
  table(c,["Policy","Macro-F1","Coverage","Risk","Mean latency","Shallow / full / abstain"],["fixed_shallow","fixed_full","adaptive"].map(k=>{const v=p[k],r=v.route_counts;return[k,pct(v.macro_f1),pct(v.coverage),pct(v.risk),us(v.mean_ns),[r.shallow,r.full,r.abstain].join(" / ")]}));
  c.append(el("p","Recommendation: "+p.recommendation+". Adaptive benefit demonstrated: "+p.adaptive_advantage_demonstrated));
  const recall=card("Class-specific recall","Fixed full, all test windows.",4);chart(recall,p.fixed_full.classes.map((v,i)=>[["Walk","Upstairs","Downstairs","Sit","Stand","Lay"][i],v.recall]),pct);
  const mix=card("Actual frozen route mix","2,947 test windows. Not a browser estimate.",4);chart(mix,Object.entries(p.adaptive.route_counts),x=>x.toLocaleString());
 }else{
  const r=data.research,c=card("Model registry","Frozen SFGRAPH1 remains the only approved browser graph. Alternatives are research candidates; validation only unless selected before test.",7,true);
  table(c,["Candidate","Parameters","Validation full F1"],r.candidates.map(x=>[x.name,x.parameters,pct(x.validation)]));c.append(el("p","Three baseline seeds: mean "+pct(r.seed_mean)+"; sample SD "+pct(r.seed_std)+". Test results for selected candidates are in the downloadable evidence."));
  const stress=card("Controlled perturbations","Original model, official test set. Synthetic changes are not external-device results.",7,true);chart(stress,r.robustness.map(x=>[x.kind+" "+x.severity,x.full]),pct);table(stress,["Condition","Full F1","Shallow F1","Diagnostic early route"],r.robustness.map(x=>[x.kind+" "+x.severity,pct(x.full),pct(x.shallow),pct(x.early)]));stress.append(el("p",r.external.reason));
 }
}
