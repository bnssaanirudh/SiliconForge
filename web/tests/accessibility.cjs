const { chromium }=require("playwright");
const axe=require("axe-core");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const base=process.env.BASE_URL||"http://127.0.0.1:8765/";
const out="runs/ui-preview";
fs.mkdirSync(out,{recursive:true});
(async()=>{
  const browser=await chromium.launch({args:["--no-sandbox"]});
  const reports=[];
  try{
    for(const width of [1440,390,320]){
      const page=await browser.newPage({viewport:{width,height:900},reducedMotion:"reduce"});
      await page.goto(base);
      await page.getByText("DIGEST VERIFIED",{exact:true}).waitFor();
      await page.keyboard.press("Tab");
      assert.equal(await page.evaluate(()=>document.activeElement.textContent),"Skip to inference lab");
      await page.keyboard.press("Enter");
      assert.equal(await page.evaluate(()=>document.activeElement.id),"lab");
      await page.getByText("Experiment session",{exact:true}).click();
      await page.getByText("Raw sample values (all nine channels)",{exact:true}).click();
      await page.getByRole("button",{name:"High motion",exact:true}).click();
      assert.equal(await page.getByRole("button",{name:"High motion",exact:true}).getAttribute("aria-pressed"),"true");
      await page.getByRole("button",{name:"Full",exact:true}).click();
      await page.getByRole("button",{name:"Compare paths"}).click();
      await page.evaluate(axe.source);
      const result=await page.evaluate(async()=>window.axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21a","wcag21aa"]}}));
      reports.push({width,violations:result.violations.map(v=>({id:v.id,impact:v.impact,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))})),passes:result.passes.length,incomplete:result.incomplete.map(v=>v.id)});
      await page.close();
    }
  }finally{
    fs.writeFileSync(out+"/accessibility.json",JSON.stringify({scope:"Automated WCAG 2.1 A/AA and keyboard checks; not an assistive-technology certification",reports},null,2)+"\n");
    await browser.close();
  }
  assert.equal(reports.flatMap(r=>r.violations).length,0,JSON.stringify(reports,null,2));
  console.log("Automated WCAG and keyboard checks passed");
})().catch(e=>{console.error(e);process.exit(1)});
