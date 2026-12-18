"use strict";
const path=require("node:path"),fs=require("node:fs/promises"),assert=require("node:assert/strict");
const {chromium}=require("playwright-core");

async function printRoadmap(){
 const [, ,folder,target]=process.argv;
 const pageData=JSON.parse(await fs.readFile(path.join(folder,"metrics.json"),"utf8"));
 const {inversion:v,liquid:l}=pageData,p=v.paired.stats.heavy.pooled;
 const src=await fs.readFile(path.join(__dirname,"roadmap.html"),"utf8");
 const original=v.nh2.original.macro,flip=v.nh2.reversal.macro;
 const mu=original.metrics.dipole_D,normal=flip.metrics.normal_D;
 const vals={
   sites:original.n,base:mu.mean[0].toFixed(3),new:mu.mean[1].toFixed(3),
   pairs:flip.n,good:normal.improved,oldN:normal.mean[0].toFixed(3),newN:normal.mean[1].toFixed(3),
   frames:p.n,share:(p.methods.r1_full.fraction*100).toFixed(2)+"%",
   anion:v.paired.stats.heavy["-1"].methods.r1_full.response_D.toFixed(3),nh:v.paired.nh2,
   static:l.summary.S.pressure_atm.toFixed(0).replace("-","−"),mutual:l.summary.P.pressure_atm.toFixed(0).replace("-","−"),
   native:v.native.frames.toLocaleString("en-US"),hits:v.scope.train.graphs
 };
 const html=src.replace(/@([a-zA-Z]+)@/g,(_,k)=>{assert(Object.hasOwn(vals,k));return vals[k]});
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
   const page=await browser.newPage({viewport:{width:794,height:1123},locale:"zh-CN"});
   await page.emulateMedia({media:"print"});
   await page.setContent(html);
   await page.evaluate(()=>document.fonts.ready);
   const dimensions=await page.evaluate(()=>[document.body.scrollHeight,document.body.scrollWidth]);
   console.log(dimensions);
   assert(!/NaN|undefined|Infinity|@[a-zA-Z]+@/.test(await page.innerText("body")));
   const result=await page.pdf({preferCSSPageSize:true,printBackground:true,tagged:true,path:target});
   console.log(result.length,"bytes");
 } finally {await browser.close()}
}
printRoadmap().catch(e=>{console.error(e);process.exitCode=1});
