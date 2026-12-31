const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const {mkdirSync}=require("node:fs");
const out="runs/ui-preview";
mkdirSync(out,{recursive:true});
(async()=>{
 const b=await chromium.launch({args:["--no-sandbox"]});
 const desktop=await b.newPage({viewport:{width:1440,height:900},reducedMotion:"reduce"});
 const errors=[],requests=[];desktop.on("request",r=>requests.push({url:r.url(),method:r.method()}));desktop.on("pageerror",e=>errors.push(e.message));
 try {
  await desktop.goto("http://127.0.0.1:8765/");
  await desktop.getByText("DIGEST VERIFIED",{exact:true}).waitFor({timeout:20000});
  await desktop.screenshot({path:out+"/desktop.png",fullPage:true});
  for(const [button,route] of [["Shallow","SHALLOW"],["Full","FULL"]]){
   await desktop.getByRole("button",{name:button,exact:true}).click();
   assert.ok((await desktop.locator("#route").innerText()).startsWith(route));
  }
  await desktop.getByRole("button",{name:"Adaptive",exact:true}).click();
  await desktop.locator("#budget").fill("0");
  await desktop.getByRole("button",{name:"Run inference"}).click();
  assert.ok((await desktop.locator("#route").innerText()).startsWith("ABSTAIN"));
  await desktop.locator("#upload").setInputFiles({name:"invalid.txt",mimeType:"text/plain",buffer:Buffer.from("bad")});
  await desktop.getByText(/Upload rejected:/).waitFor();
  await desktop.locator("#upload").setInputFiles({name:"valid.txt",mimeType:"text/plain",buffer:Buffer.from("0 ".repeat(1152))});
  await desktop.getByRole("button",{name:"Use uploaded window"}).click();
  await desktop.getByText("LOCAL UPLOADED WINDOW",{exact:true}).waitFor();
  assert.ok(await desktop.locator("#node-in").evaluate(n=>!n.classList.contains("on")));
  const before=requests.length;
  await desktop.getByRole("button",{name:"Compare paths"}).click();
  assert.equal(await desktop.locator("#comparison > div").count(),3);
  await desktop.getByRole("checkbox",{name:"Body gyro X"}).check();
  await desktop.locator("#zoom").fill("32");
  assert.equal(await desktop.locator("#zoomout").innerText(),"32");
  assert.equal(requests.length,before);
  for(const name of ["Runtime comparison","Routing and quality","Model research","Native kernels"]){
    await desktop.getByRole("button",{name,exact:true}).click();
    assert.ok(await desktop.locator(".study-card").count()>0);
  }
  assert.ok(requests.every(r=>r.method==="GET"&&r.url.startsWith("http://127.0.0.1:8765/")));
  await desktop.getByText("Experiment session",{exact:true}).click();
  await desktop.locator("#policy-preset").selectOption("balanced");
  assert.equal(await desktop.locator("#confidence").inputValue(),"85");
  await desktop.locator("#policy-preset").selectOption("abstain");
  await desktop.getByRole("button",{name:"Undo policy"}).click();
  assert.equal(await desktop.locator("#confidence").inputValue(),"85");
  assert.equal(await desktop.evaluate(()=>localStorage.getItem("siliconforge.session.v1")),null);
  await desktop.locator("#session-opt-in").check();
  assert.ok(await desktop.evaluate(()=>JSON.parse(localStorage.getItem("siliconforge.session.v1")).policy.threshold===.85));
  await desktop.reload();await desktop.getByText("DIGEST VERIFIED",{exact:true}).waitFor();
  assert.equal(await desktop.locator("#confidence").inputValue(),"85");
  assert.equal(await desktop.locator("#signal-kind").innerText(),"SYNTHETIC STIMULUS");
  await desktop.getByText("Experiment session",{exact:true}).click();
  await desktop.locator("#session-import").setInputFiles({name:"bad.json",mimeType:"application/json",buffer:Buffer.from('{"raw":[1]}')});
  await desktop.getByText(/Import rejected:/).waitFor();
  await desktop.getByRole("button",{name:"Clear saved session"}).click();
  assert.equal(await desktop.evaluate(()=>localStorage.getItem("siliconforge.session.v1")),null);
  assert.deepEqual(errors,[]);
  const bad=await b.newPage();await bad.route("**/assets/har.sf",route=>route.fulfill({body:"invalid",contentType:"text/plain"}));
  await bad.goto("http://127.0.0.1:8765/");await bad.getByText("UNAVAILABLE",{exact:true}).waitFor();assert.ok(await bad.locator("#run").isDisabled());
  await bad.unroute("**/assets/har.sf");await bad.getByRole("button",{name:"Retry model verification"}).click();await bad.getByText("DIGEST VERIFIED",{exact:true}).waitFor();
  await bad.close();
  const mobile=await b.newPage({viewport:{width:390,height:844},isMobile:true,deviceScaleFactor:1,reducedMotion:"reduce"});
  await mobile.goto("http://127.0.0.1:8765/");
  await mobile.getByText("DIGEST VERIFIED",{exact:true}).waitFor();
  assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await mobile.screenshot({path:out+"/mobile.png",fullPage:true});
  await mobile.setViewportSize({width:320,height:760});
  assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  console.log("Desktop/mobile render and interaction checks passed");
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exit(1)});
