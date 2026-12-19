"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
const {chromium}=require("playwright-core");
(async()=>{
 const [target,shots]=process.argv.slice(2);
 fs.mkdirSync(shots,{recursive:true});
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
 for(const width of [1360,390,320,768,1024]){
  const page=await browser.newPage({viewport:{width,height:950},locale:"zh-CN",acceptDownloads:true});
  const errors=[];
  page.on("pageerror",e=>{errors.push(e.message);console.log("ERROR",e.message)});
  page.on("request",r=>{if(!/^(file|blob):/.test(r.url()))errors.push(r.url())});
  const count=async n=>assert.equal(await page.locator("#scatter circle").count(),n);
  const snap=tag=>page.screenshot({path:path.join(shots,"w"+width+"-"+tag+".png")});
  const fits=async tag=>{
    const n=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
    assert.ok(n<=1,[width,tag,n].join(" "));
  };
  await page.goto(pathToFileURL(path.resolve(target)).href);
  await page.evaluate(()=>document.fonts.ready);
  await count(514);
  assert.equal(await page.locator("#picked h3").textContent().then(x=>x.split(" ")[0]),"#1325");
  assert.match(await page.innerText("#compare"),/1\.197/);
  assert.match(await page.innerText("#counts"),/313/);
  await fits("main");
  if(width>=1300||width===390)await snap("top");
  await page.selectOption("#set","common");await count(296);
  await page.selectOption("#baseline","pol");
  assert.match(await page.innerText("#compare"),/2\.103/);
  await page.click("[data-mode=permanent]");
  await page.selectOption("#set","all");
  assert.match(await page.innerText("#compare"),/0\.475/);
  await page.click("[data-mode=cloud]");
  assert.match(await page.innerText("#compare"),/0\.434/);
  await page.selectOption("#set","unseen");await count(57);
  await page.click("[data-mode=interaction]");await page.selectOption("#set","all");
  await page.locator("#counts button").first().click();
  assert.match(await page.innerText("#matches"),/^313 对/);
  await page.focus("#query");await fits("select");
  await page.click("#reset");
  await page.selectOption("#range","absent");
  assert.equal(await page.innerText("#matches"),"21 对");
  const waiting=page.waitForEvent("download");
  await page.click("#download");
  const d=await waiting;
  const csv=fs.readFileSync(await d.path(),"utf8");
  assert.equal(csv.trim().split("\n").length,22);
  assert.ok(csv.includes("1325"));
  await page.click("#next");assert.match(await page.innerText("#position"),/^2/);
  await page.click("#prev");await page.fill("#query","xyz_not_found");
  assert.equal(await page.locator("#rows button").count(),0);
  await page.fill("#query","1325");assert.match(await page.innerText("#picked"),/−40\.274/);
  await fits("detail");
  if(width>=1300||width===390){
    await page.locator("#detail").evaluate(el=>el.scrollIntoView());await snap("detail");
    await page.locator("#breakdown").evaluate(el=>el.scrollIntoView());await snap("plot");
  }
  await page.click("#reset");
  if(width===1360){
    const result=await page.evaluate(()=>{
     let comparisons=0;
     for(const m of ["interaction","permanent","cloud"]){
      document.querySelector("#mode button[data-mode="+m+"]").click();
      for(const g of Array.from(document.getElementById("set").options).map(v=>v.value)){
       document.getElementById("set").value=g;document.getElementById("set").onchange();
       for(const c of Array.from(document.getElementById("candidate").options).map(v=>v.value)){
        document.getElementById("candidate").value=c;document.getElementById("candidate").onchange();
        for(const b of Array.from(document.getElementById("baseline").options).map(v=>v.value)){
         document.getElementById("baseline").value=b;document.getElementById("baseline").onchange();
         if(/undefined|NaN/.test(document.getElementById("compare").innerText))throw Error("missing data");
         comparisons++;
        }
       }
      }
     }return comparisons;
    });console.log("contrasts",result);
  }
  assert.deepEqual(errors,[]);console.log("ok",width);await page.close();
 }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
