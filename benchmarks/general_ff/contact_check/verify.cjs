"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
const {chromium}=require("playwright-core");

(async()=>{
 const [folder,shots,flag]=process.argv.slice(2);
 const target=path.resolve(folder,"general-ff-27.html");
 fs.mkdirSync(shots,{recursive:true});
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1360,390,320,768,1024]){
   const page=await browser.newPage({viewport:{width,height:width>950?950:880},locale:"zh-CN",acceptDownloads:true});
   const errors=[];
   page.on("pageerror",e=>{errors.push(e.message);console.log("ERROR",e.message);});
   page.on("request",r=>{if(!r.url().startsWith("file:")&&!r.url().startsWith("blob:"))errors.push(r.url());});
   const snap=tag=>page.screenshot({path:path.join(shots,"w"+width+"-"+tag+".png")});
   const fits=async tag=>{
     const extra=await page.evaluate(()=>[document.documentElement.scrollWidth,window.innerWidth]);
     assert.ok(extra[0]<=extra[1]+1,tag+" "+extra.join("/"));
   };
   await page.goto(pathToFileURL(target).href);
   await page.evaluate(()=>document.fonts.ready);
   assert.deepEqual(errors,[]);
   await fits("opening");
   assert.match(await page.innerText("#numbers"),/3\.489/);
   assert.match(await page.innerText("#readings"),/42\.584/);
   assert.match(await page.innerText("#contact"),/Br···P/);
   assert.equal(await page.locator("#choose option").count(),514);
   assert.match(await page.innerText("#confidence"),/1\.405/);
   if(width===1360||width===390)await snap("main");
   await page.selectOption("#ref","pol");
   await fits("pol");
   assert.equal(await page.locator("#choose option").count(),296);
   assert.match(await page.innerText("#numbers"),/1\.907/);
   assert.match(await page.innerText("#numbers"),/3\.529/);
   assert.match(await page.innerText("#coverage"),/218/);
   await page.selectOption("#label","Br");
   assert.ok(await page.locator("#nohits").isVisible());
   await page.click("#restore");
   await page.selectOption("#overlap","0");
   assert.equal(await page.locator("#choose option").count(),57);
   assert.match(await page.innerText("#numbers"),/3\.959/);
   await page.selectOption("#our","s27");
   await page.selectOption("#ref","p27");
   assert.match(await page.innerText("#confidence"),/仅用于诊断/);
   await page.click("#reset");await page.focus("#scatter");
   await page.keyboard.press("ArrowRight");
   assert.notEqual(await page.inputValue("#choose"),"1325");
   await page.click("#prev");assert.equal(await page.inputValue("#choose"),"1325");
   await page.locator("#case").evaluate(e=>e.scrollIntoView());
   if(width===1360||width===390)await snap("sample");
   const bitmap=async()=>await page.evaluate(()=>document.querySelector("#molecule").toDataURL());
   const img=await bitmap();
   await page.focus("#molecule");await page.keyboard.press("ArrowRight");
   assert.notEqual(img,await bitmap());
   await page.click("#restorePose");assert.equal(img,await bitmap());
   await page.selectOption("#choose","158");
   await fits("case158");
   await page.selectOption("#scope","common");
   const [file]=await Promise.all([page.waitForEvent("download"),page.click("#download")]);
   const csv=fs.readFileSync(await file.path(),"utf-8");
   assert.equal(csv.trim().split("\n").length,297);
   await page.click("[data-view=curves]");
   await fits("dissociation");
   assert.match(await page.innerText("#curvepanel"),/0\.8181/);
   for(const band of ["short","contact","near","middle","long","all","main"]){
     await page.selectOption("#band",band);await fits(band);
     assert.doesNotMatch(await page.innerText("#curvepanel"),/NaN|undefined/);
   }
   await page.locator("#nav").evaluate(e=>e.scrollIntoView());
   if(width===1360)await snap("dissociation");
   if(flag==="signed"){
     await page.click("[data-view=engines]");
     await fits("engines");
     assert.match(await page.innerText("#engine"),/1028/);
     assert.match(await page.innerText("#engine"),/976/);
     if(width===1360)await snap("engine");
     await page.click("[data-sample='297']");
     assert.equal(await page.inputValue("#choose"),"297");
     assert.match(await page.innerText("#nativeCase"),/12 Å/);
     await page.selectOption("#choose","1325");
     assert.match(await page.innerText("#nativeCase"),/42\.583943/);
     await page.selectOption("#our","s27");
     assert.match(await page.innerText("#nativeCase"),/52\.110140/);
   }
   await page.click("[data-view=mainview]");await fits("final");
   assert.deepEqual(errors,[]);console.log(width,"passed",flag||"preview");
   await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
