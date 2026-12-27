"use strict";
const {chromium}=require("playwright-core"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url"),fs=require("node:fs/promises"),path=require("node:path");
(async()=>{
 const [file,out,flag]=process.argv.slice(2);
 await fs.mkdir(out);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try {
 for (const width of [1280,390,320,768,1440]){
   const p=await browser.newPage({viewport:{width,height:1000},locale:"zh-CN"});
   const errors=[];
   p.on("pageerror",e=>errors.push(e.message));p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url());});
   p.on("console",c=>{if(c.type()==="error")errors.push(c.text());});
   await p.goto(pathToFileURL(file).href);
   await p.screenshot({path:path.join(out,width+".png"),fullPage:true});
   const facts=await p.evaluate(preview=>{
     const bad=[],list=id=>Array.from($(id).options,o=>o.value);
     let seen=0,parts=0;
     const set=(id,value,evt="change")=>{$(id).value=value;$(id).dispatchEvent(new Event(evt));};
     function check(){
       if(document.documentElement.scrollWidth>innerWidth+1)bad.push("overflow");
       if([...document.querySelectorAll("svg.graph")].some(el=>/undefined|NaN|Infinity/.test(el.innerHTML)))bad.push("svg");
       if(/undefined|NaN|Infinity/.test(document.body.innerText))bad.push("text");
     }
     if($("compare").tBodies[0].rows.length!==list("left").length+1||$("cards").childElementCount!==4)bad.push("models");
     if($("terms").hidden!==preview)bad.push("diagnostic visibility");
     for(const seed of list("seed")){
       set("seed",seed);
       for(const metric of list("metric")){
          set("metric",metric);
          for(const m of list("left")){
             set("left",m);set("segment",seen%8+1,"input"); seen++;
             if($("left").value===$("right").value||$("trajectory").querySelectorAll("polyline").length!==2||$("rdf").querySelectorAll("polyline").length!==2)bad.push("curves");
             if($("cards").querySelector("strong").textContent!==fmt(D.models[m].samples[seed].stats.pressure_atm[0],1))bad.push("card");
             check();
          }
       }
       for(const id of ["wide","near"]){
          $(id).click();set("radius",$("radius").max,"input");check();
       }
       if(!preview){
          $("sensitivity").open=true;
          for(const id of ["energy","pressure"]){
             $(id).click();check();parts++;
             if($("parts").querySelectorAll("rect").length!==(id==="energy"?3:4)||$("sum").tBodies[0].rows.length!==4||$("swaps").tBodies[0].rows.length!==6)bad.push("terms");
             const row=seed==="all"?D.results[id].combined:D.results[id].seeds[seed];
             const avg=["P","S"].map(m=>D.models[m].samples[seed].stats[id==="energy"?"potential_kcal_mol":"pressure_atm"][0]);
             if(Math.abs(avg[0]-avg[1]-row.contributions.window)>1e-7)bad.push("window");
          }
       }
     }
     return {seen,parts,bad:[...new Set(bad)]};
   },flag==="preview");
   console.log(width,facts);
   assert.deepEqual(errors,[]);assert.deepEqual(facts.bad,[]);
   assert.equal(facts.seen,(flag==="preview"?7:8)*4*9);assert.equal(facts.parts,flag==="preview"?0:8);
   await p.close();
 }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
