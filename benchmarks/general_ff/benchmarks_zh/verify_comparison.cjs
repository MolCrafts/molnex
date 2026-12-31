"use strict";
const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const {chromium}=require("playwright-core");
(async()=>{
 const [src,shots]=process.argv.slice(2);
 const base=path.resolve(src,"general-ff-comparison");
 const data=JSON.parse(readFileSync(base+".json","utf-8"));
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1344,390,320,768,1024]){
   const page=await browser.newPage({viewport:{width,height:width>=900?900:870},acceptDownloads:true,locale:"zh-CN"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(r.url().startsWith("http"))errors.push(r.url());});
   page.setDefaultTimeout(5000);
   await page.goto(pathToFileURL(base+".html").href);
   assert.deepEqual(errors,[]);
   assert.equal(await page.textContent("#diff"),"−0.2111");
   await page.screenshot({path:path.join(shots,"cmp-"+width+".png"),fullPage:true});
   const report=await page.evaluate(()=>{
    const byId=id=>document.getElementById(id);
    const data=JSON.parse(byId("data").textContent);
    const failures=[];
    const choose=(id,value)=>{byId(id).value=value;byId(id).dispatchEvent(new Event("change"));};
    for(const s of data.studies){
     [...byId("tab").children].find(b=>b.textContent===s.group).click();
     choose("bench",s.title);
     choose("scope",s.scope);
     for(const metric of [0,1]){
      document.querySelector('[data-m="'+metric+'"]').click();
      const actual=Number(byId("diff").textContent.replaceAll(",","").replace("−","-"));
      const [a,b]=s.default;
      if(!(Math.abs(actual-(s.models[a][metric]-s.models[b][metric]))<.000051))failures.push([s.title,s.scope,"delta",actual]);
      if(byId("bars").children.length!==Object.keys(s.models).length)failures.push([s.title,"bars"]);
      if(document.documentElement.scrollWidth>innerWidth+1)failures.push([s.title,s.scope,"overflow"]);
      if(document.body.textContent.slice(0,document.body.textContent.indexOf("B8-M · 导出")).includes("NaN"))failures.push([s.title,s.scope,"nan"]);
      if(!byId("log").disabled)byId("log").click();
     }
    }
    return failures;
   });
   assert.deepEqual(report,[]);
   await page.locator("#jump").click();
   assert.match(await page.textContent("#count"),/4,569/);
   assert.equal(await page.locator("#scope").inputValue(),"10 < E ≤ 100");
   await page.getByRole("button",{name:"片段合力"}).click();
   await page.selectOption("#a","p27");
   await page.selectOption("#b","p30");
   assert.equal(await page.textContent("#diff"),"+0.2111");
   assert.match(await page.textContent("#ci"),/0.1459.*0.2805/);
   if(width===1344){
    const download=async id=>{
     const [file]=await Promise.all([page.waitForEvent("download"),page.locator("#"+id).click()]);
     return readFileSync(await file.path(),"utf-8");
    };
    const text=await download("save");
    assert.match(text,/2.0516/);
    await page.locator("summary").click();
    assert.deepEqual(JSON.parse(await download("download")),data);
   }
   assert.deepEqual(errors,[]);
   console.log(width,"verified",data.studies.length,"slices");
   await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
