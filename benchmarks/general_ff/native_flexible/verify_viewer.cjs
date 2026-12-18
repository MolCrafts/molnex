"use strict";
const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
(async()=>{
 const [source,out]=process.argv.slice(2);
 await fs.mkdir(out);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for (const width of [1280,390,320,768,1440]){
   const page=await browser.newPage({viewport:{width,height:1080},locale:"zh-CN",acceptDownloads:true});
   const problems=[];
   page.on("request",r=>{if(/^https?:/.test(r.url()))problems.push("external request")});
   page.on("pageerror",e=>problems.push(e.message));
   page.on("console",c=>{if(c.type()==="error")problems.push(c.text())});
   await page.goto(pathToFileURL(source).href);
   await page.screenshot({path:path.join(out,width+".png"),fullPage:true});
   const count=await page.evaluate(full=>{
    const $=id=>document.getElementById(id),book=JSON.parse($("records").textContent);
    let count=0;
    for (const [key,trial] of Object.entries(book)){
     const [name,mode,steps]=key.split("-");
     $("system").value=name;
     $("profile").value=mode;
     $("steps").value=steps;
     $("profile").dispatchEvent(new Event("change"));
     if($("steps").disabled===mode.endsWith("2"))throw new Error("Half step");
     for(const i of (full?[0,1,2,3,4,5,6,7,8]:[0,8])){
      $("slider").value=i;
      $("atom").value=(i*7+1)%16;
      $("slider").dispatchEvent(new Event("input"));
      if ($("scene").querySelectorAll("circle[data-atom]").length!==16||$("energy").childElementCount!==8)throw new Error("Counts "+key);
      if ($("clock").textContent!==(1.6*i).toFixed(1)+" fs")throw new Error("Clock "+key);
      const e=+$("energy").lastChild.lastChild.textContent.replace("−","-");
      if (Math.abs(e-trial.frames[i].t[6])>1e-7)throw new Error("Total "+key);
      if (document.documentElement.scrollWidth>innerWidth+1||document.body.innerText.match(/NaN|undefined|Infinity/))throw new Error("Layout "+key+" "+innerWidth);
      if($("prev").disabled!==(i===0)||$("next").disabled!==(i===8))throw new Error("Bounds");
      count++;
     }
    }
    return count;
   },width===1280);
   const b=await page.locator("#scene").boundingBox();
   const before=await page.locator("#scene").innerHTML();
   await page.mouse.move(b.x+120,b.y+100);
   await page.mouse.down();await page.mouse.move(b.x+160,b.y+150,{steps:5});await page.mouse.up();
   assert.notEqual(await page.locator("#scene").innerHTML(),before);
   await page.locator("#reset").click();
   assert.equal(await page.locator("#scene").innerHTML(),before);
   if(width===1280){
     const event=page.waitForEvent("download");
     await page.locator("#download").click();
     const d=await event;
     const rows=(await fs.readFile(await d.path(),"utf8")).trim().split("\n").map(l=>l.split(","));
     assert.equal(rows.length,145);assert.ok(rows.every(r=>r.length===20));
     assert.equal(rows[144][1],"12.8");
     assert.equal(rows[144][2],"16");
   }
   assert.deepEqual(problems,[]);
   console.log(width,count,"checks passed");
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
