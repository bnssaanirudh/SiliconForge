const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const {mkdirSync}=require("node:fs");
const out="runs/ui-preview";
mkdirSync(out,{recursive:true});
(async()=>{
 const b=await chromium.launch({args:["--no-sandbox"]});
 const desktop=await b.newPage({viewport:{width:1440,height:900},reducedMotion:"reduce"});
 const errors=[];desktop.on("pageerror",e=>errors.push(e.message));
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
  await desktop.getByText("LOCAL UPLOADED WINDOW",{exact:true}).waitFor();
  assert.deepEqual(errors,[]);
  const mobile=await b.newPage({viewport:{width:390,height:844},isMobile:true,deviceScaleFactor:1,reducedMotion:"reduce"});
  await mobile.goto("http://127.0.0.1:8765/");
  await mobile.getByText("DIGEST VERIFIED",{exact:true}).waitFor();
  assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await mobile.screenshot({path:out+"/mobile.png",fullPage:true});
  console.log("Desktop/mobile render and interaction checks passed");
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exit(1)});
