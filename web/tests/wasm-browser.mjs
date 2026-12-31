import {verifiedModel,benchmark} from "./wasm-harness.mjs";
try{
 const model=await verifiedModel(await (await fetch("../assets/har.sf")).arrayBuffer());
 const bytes=await (await fetch("experimental.wasm")).arrayBuffer();
 const report=await benchmark(bytes,model);document.querySelector("#report").textContent=JSON.stringify(report);document.body.dataset.status="passed";
}catch(e){document.querySelector("#report").textContent=e.message;document.body.dataset.status="failed";}
