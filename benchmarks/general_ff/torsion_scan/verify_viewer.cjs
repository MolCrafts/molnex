"use strict";
const {chromium}=require("playwright-core"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url"),fs=require("node:fs/promises"),pathlib=require("node:path");
(async()=>{
 const [file,out]=process.argv.slice(2);await fs.mkdir(out);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
 for(const width of [1280,390,320,768,1440]){
   const p=await browser.newPage({viewport:{width,height:1000},locale:"zh-CN"}),warnings=[];
   p.on("pageerror",e=>warnings.push(e.message));
   p.on("console",m=>{if(m.type()==="error")warnings.push(m.text());});
   p.on("request",r=>{if(!r.url().startsWith("file:"))warnings.push("nonlocal");});
   await p.goto(pathToFileURL(file).href);
   await p.screenshot({path:pathlib.join(out,width+".png"),fullPage:true});
   const result=await p.evaluate(()=>{
    const bad=[];
    const change=(k,v,event="change")=>{$(k).value=v;$(k).dispatchEvent(new Event(event));};
    const check=()=>{
       if(document.documentElement.scrollWidth>innerWidth+1)bad.push("overflow");
       if(/Infinity|undefined|NaN/.test(document.body.innerText+$("plot").innerHTML+$("model").innerHTML))bad.push("nonfinite");
       if($("plot").querySelectorAll("polyline").length!==3)bad.push("missing curve");
    };
    let profiles=0,angles=0;
    for(const [k,s] of Object.entries(D.systems)){
       change("scan",k);
       for(const m of Object.keys(D.macro)){
           change("primary",m);
           if(active()[0]===active()[1])bad.push("same comparison");
           for(const j of ["torque","energy"]){
              $(j).click();check();profiles++;
              const counts=[...$("plot").querySelectorAll("polyline")].map(el=>el.points.length);
              if(!counts.every(n=>n===25))bad.push("angles");
              if(!$("point").textContent.includes(num(r()[m][j][idx()])))bad.push("label");
           }
       }
       for(let i=0;i<24;i++){
           change("pose",i,"input");change("yaw",i*15-180,"input");check();angles++;
           if($("model").querySelectorAll("[data-atom]").length!==s.z.length||$("model").querySelectorAll("line").length!==s.bonds.length)bad.push("atom map");
           if($("deg").textContent!==i*15+"°")bad.push("angle");
       }
       $("next").click();if(idx()!==0)bad.push("next");
       $("prev").click();if(idx()!==23)bad.push("prev");
       $("total").click();check();
       if($("stats").tBodies[0].rows.length!==11)bad.push("macro");
       $("single").click();check();
       if($("stats").tBodies[0].rows.length!==12)bad.push("single");
       $("stats").querySelector("[data-model='P2']").click();if(active()[0]!=="P2")bad.push("selection");
    }
    $("paths").querySelector("[data-key='ethane-CC']").click();if(path()!=="ethane-CC")bad.push("path");
    return {profiles,angles,bad:[...new Set(bad)]};
   });
   console.log(width,result);assert.deepEqual(result,{profiles:110,angles:120,bad:[]});assert.deepEqual(warnings,[]);
   await p.close();
 }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
