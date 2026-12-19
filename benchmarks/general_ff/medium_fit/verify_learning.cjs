"use strict";
const {chromium}=require("playwright-core"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url"),fs=require("node:fs/promises"),pathlib=require("node:path");
(async()=>{
 const [file,out]=process.argv.slice(2);await fs.mkdir(out);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
 for(const width of [360,390,768,1024,1440]){
   const p=await browser.newPage({viewport:{width,height:1000},locale:"zh-CN"}),warnings=[];
   p.on("pageerror",e=>warnings.push(e.message));
   p.on("console",m=>{if(m.type()==="error")warnings.push(m.text());});
   p.on("request",r=>{if(!r.url().startsWith("file:"))warnings.push("nonlocal");});
   await p.goto(pathToFileURL(file).href);
   await p.screenshot({path:pathlib.join(out,width+".png"),fullPage:true});
   const result=await p.evaluate(()=>{
    const bad=[], $=k=>document.getElementById(k);
    const data=JSON.parse($("source").textContent);
    const change=(k,v,event="change")=>{$(k).value=v;$(k).dispatchEvent(new Event(event));};
    const check=()=>{
       if(document.documentElement.scrollWidth>innerWidth+1)bad.push("overflow");
       if(/Infinity|undefined|NaN/.test(document.body.innerText+$("chart").innerHTML))bad.push("nonfinite");
       const lines=[...$("chart").querySelectorAll("polyline")];
       if(lines.length!==4||lines.some(l=>l.points.length!==33))bad.push("missing curve");
       for (const [id,n] of [["detail",4],["comparison",5],["gpu",3]]){
         if($(id).tBodies[0].rows.length!==n)bad.push(id);
       }
       if($("comparison").querySelectorAll("tr.active").length!==1)bad.push("selection");
    };
    let profiles=0,points=0;
    for(const [id,run] of Object.entries(data)){
      const trigger=$("runs").querySelector('[data-name="'+id+'"]');
      trigger.click();
      if(trigger.getAttribute("aria-pressed")!=="true")bad.push("navigation");
      if(!($("seals").textContent.includes(run.seal)&&$("seals").textContent.includes(run.formal.id)))bad.push("seal");
      const e=id==="72A";
      if($("branch").options.length!==(e?3:2))bad.push("options");
      for(const k of (e?["0","1","2"]:["mutual","static"])){
        change("branch",k);
        const selected=run.choices[e?("r"+k+"_joint"):k], arm=run.arms[selected];
        if(Number($("step").value)!==arm.best/256)bad.push("initial");
        for(let m=0;m<6;++m){
         change("metric",m);check();++profiles;
         for(let j=0;j<=32;++j){
           change("step",j,"input");++points;
           const row=$("detail").querySelector("tr.active");
           if(row.cells[1].textContent!==arm.curve[j][m].toFixed(4))bad.push("current");
           if(e&&row.cells[4].textContent!==(arm.curve[j][6]?"通过":"超限"))bad.push("eligibility");
           if(!$("point").textContent.includes((j*256).toLocaleString("en-US")))bad.push("step");
         }
         $("best").click();if(Number($("step").value)!==arm.best/256)bad.push("best");
        }
      }
    }
    return {profiles,points,bad:[...new Set(bad)]};
   });
   console.log(width,result);assert.ok(result.profiles>=12);assert.equal(result.points,33*result.profiles);assert.deepEqual(result.bad,[]);assert.deepEqual(warnings,[]);
   await p.close();
 }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
