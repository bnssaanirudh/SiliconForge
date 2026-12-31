const {chromium}=require("playwright");const fs=require("node:fs");
(async()=>{const b=await chromium.launch({headless:true});try{
 const page=await b.newPage();await page.goto("http://127.0.0.1:8765/tests/wasm-browser.html");
 await page.waitForFunction(()=>document.body.dataset.status!==undefined);
 const status=await page.locator("body").getAttribute("data-status"),report=await page.locator("#report").innerText();
 if(status!=="passed")throw Error(report);fs.writeFileSync("runs/extensions/wasm-browser.json",JSON.stringify(JSON.parse(report),null,2)+"\n");
}finally{await b.close()}})().catch(e=>{console.error(e);process.exit(1)});
