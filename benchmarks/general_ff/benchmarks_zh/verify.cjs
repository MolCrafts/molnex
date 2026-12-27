"use strict";
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
const {chromium}=require('playwright-core');

(async()=>{
 const [folder,shots]=process.argv.slice(2);
 const target=path.resolve(folder,"general-ff-26.html");
 const data=JSON.parse(fs.readFileSync(path.join(folder,"general-ff-26.json"),"utf8"));
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1344,390,320,768,1024]){
   const page=await browser.newPage({viewport:{width,height:width>=900?876:875},locale:"zh-CN",acceptDownloads:true});
   const errors=[];
   page.on("pageerror",e=>{errors.push(e.message);console.log("ERROR",e.message);});
   page.on("request",r=>{if(r.url().startsWith("http"))errors.push(r.url());});
   page.setDefaultTimeout(4500);
   await page.goto(pathToFileURL(target).href);
   assert.equal(await page.locator("#gap").innerText(),"+0.122");
   assert.equal(await page.locator("#closed").innerText(),"70.9%");
   assert.equal(await page.locator("#molecular tbody tr").count(),6);
   assert.equal(await page.locator("#cloud .row").count(),5);
   assert.equal(await page.locator("#transfer-table tbody tr").count(),7);
   const overflow=()=>page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
   assert.equal(await overflow(),0);
   await page.screenshot({path:path.join(shots,"hero-"+width+".png")});
   if(width===1344||width===390){
    await page.locator("#total").scrollIntoViewIfNeeded();
    await page.evaluate(()=>document.querySelector("#total").scrollIntoView());
    await page.screenshot({path:path.join(shots,"total-"+width+".png")});
   }
   const tally=await page.evaluate((exhaustive)=>{
    const change=(key,value)=>{const el=document.getElementById(key);el.value=value;el.dispatchEvent(new Event("change"));};
    const values=id=>Array.from(document.getElementById(id).options,x=>x.value);
    let cases=0;
    const check=id=>{
      if(/NaN|undefined|Infinity/.test(document.getElementById(id).textContent))throw Error("Missing number "+id);
      if(document.documentElement.scrollWidth>innerWidth)throw Error("Overflow "+id);
      cases++;
    };
    for(const set of values("dataset")){
      change("dataset",set);
      if(!exhaustive){check("total");continue;}
      for(const subset of values("subset")){
        change("subset",subset);
        for(const contrast of values("contrast")){
          change("contrast",contrast);
          for(const metric of values("metric")){
            change("metric",metric);
            check("total");
          }
        }
      }
    }
    for(const pose of values("pose"))for(const net of values("net"))for(const s of values("surface")){
      change("pose",pose);change("net",net);change("surface",s);check("molecular");
    }
    for(const k of values("contact")){change("contact",k);check("cloud");}
    document.querySelectorAll('details').forEach(d=>d.open=true);
    check("method");
    return cases;
   },width===1344);
   console.log(width,tally,errors);
   assert.deepEqual(errors,[]);
   assert.equal(await overflow(),0);
   if(width===1344){
     const [saved]=await Promise.all([page.waitForEvent("download"),page.locator("#save").click()]);
     await saved.saveAs(path.join(shots,"out.json"));
     assert.deepEqual(JSON.parse(fs.readFileSync(path.join(shots,"out.json"),"utf8")),data);
   }
   await page.close();
  }
 }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
