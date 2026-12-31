"use strict";
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const {chromium}=require("playwright-core");
(async()=>{
 const [src,shots]=process.argv.slice(2);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1120,768,390,320,1366]){
   const page=await browser.newPage({viewport:{width,height:980},locale:"zh-CN"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",req=>{if(req.url().startsWith("http"))errors.push(req.url());});
   await page.goto(pathToFileURL(path.resolve(src)).href);
   await page.screenshot({path:path.join(shots,"study-"+width+".png"),fullPage:true});
   const report=await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const changed=(id,v)=>{get(id).value=v;get(id).dispatchEvent(new Event("change"));};
    const ensure=(a,k)=>{if(!a)throw Error(k);};
    const d=JSON.parse(get("data").textContent);
    let tests=0;
    const check=()=>{
      ensure(document.documentElement.scrollWidth<=window.innerWidth,"overflow");
      ensure(document.querySelectorAll("#models tr").length===10,"models");
      ensure(document.querySelectorAll("#blind tr").length===8,"confirm");
      ensure(document.querySelectorAll("#tracks tr").length===4,"curves");
      ensure(!/NaN|undefined|Infinity/.test(document.body.innerText),"nonfinite");
    };
    check();
    for(const p of ["fig","des"]){
     changed("panel",p);
     for(const b of get("against").options){
      changed("against",b.value);check();
      const q=d.public[p].paired["p60r2-"+b.value];
      ensure(get("effect").textContent.replaceAll("−","-").includes(q.delta[0].toFixed(4)),"wrong difference");
      const total=Array.from(document.querySelectorAll("#bins .number")).reduce((s,e)=>s+Number(e.textContent.replace("−","-").replace("无样本","0")),0);
      ensure(Math.abs(total-q.delta[0])<0.00022,"wrong contributions"); tests++;
     }
    }
    for(const s of ["mutual","static"])for(let m=1;m<=5;m++){
     changed("mode",s);changed("metric",m);check();
     for(let i=0;i<32;i++){
      get("step").value=i;get("step").dispatchEvent(new Event("input"));
      ensure(get("offset").textContent.replaceAll(",","")===String(256*(i+1)),"wrong step");
      let t=d.traces["four_"+s].series[i];
      ensure(get("tracks").lastElementChild.children[1].textContent===t[m].toFixed(4),"wrong point");
      ensure(get("plot").querySelectorAll("circle").length===4,"markers");
      tests++;
     }
     get("selected").click();
     ensure(get("step").value==="15","selection");
    }
    return tests;
   });
   assert.deepEqual(errors,[]);
   console.log(width,report);await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
