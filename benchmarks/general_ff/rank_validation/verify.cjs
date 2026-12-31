"use strict";
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const {chromium}=require("playwright-core");
(async()=>{
 const [src,shots,mode]=process.argv.slice(2);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1344,390,320,768,1024]){
   const page=await browser.newPage({viewport:{width,height:900},locale:"zh-CN"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",req=>{if(req.url().startsWith("http"))errors.push(req.url());});
   await page.goto(pathToFileURL(path.resolve(src)).href);
   await page.screenshot({path:path.join(shots,"summary-"+width+".png"),fullPage:true});
   const count=await page.evaluate(mock=>{
    const el=id=>document.getElementById(id);
    const check=(a,b)=>{if(!a)throw Error(b);};
    const change=(id,value)=>{el(id).value=value;el(id).dispatchEvent(new Event("change"));};
    const data=JSON.parse(el("dataset").textContent);
    check(data.frames.length===512&&data.fixture===mock,"Wrong release");
    let n=0;
    for(const group of Object.keys(data.groups)){
     change("group",group);
     for(const layer of Object.keys(data.layers)){
      change("layer",layer);
      const t=data.tables[group][layer];
      for(const c of ["p30r0","p30r2","s60r2","pol","ff"]){
       change("base",c);
       const s=t.contrasts["p60r2-"+c];
       for(const id of ["energy","force"]){
        el(id).click();
        const idx=id==="energy"?0:1;
        const order=Array.from(el("chart").children,r=>r.dataset.model);
        check(order.length===8&&new Set(order).size===8,"incomplete comparison");
        const dataRows=order.map(k=>t.metrics[k].mean[idx]);
        check(dataRows.every((v,i)=>i===0||v>=dataRows[i-1]),"not sorted");
        const d=el("cards").querySelectorAll(".delta")[idx].textContent;
        check(Math.abs(Number(d.replace("−","-"))-s.mean[idx])<=.00501,"incorrect contrast");
        check(!document.body.innerText.includes("NaN"),"NaN");
        check(el("pairs").querySelectorAll("tbody tr").length===8,"missing examples");
        check(el("distance").querySelectorAll("tbody tr").length===4,"missing layers");
        check(document.documentElement.scrollWidth<=window.innerWidth+1,"horizontal overflow");
        n++;
       }
      }
     }
    }
    el("log").click();
    check(el("log").getAttribute("aria-pressed")==="true","scale");
    el("reset").click();
    check(el("group").value==="all"&&el("base").value==="p30r0"&&el("layer").value==="all","reset");
    return n;
   },mode==="mock");
   assert.equal(count,320);assert.deepEqual(errors,[]);
   console.log(width,count);
   await page.close();
  }
 } finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
