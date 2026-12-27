"use strict";
const {chromium}=require("playwright-core"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url"),fs=require("node:fs/promises"),path=require("node:path");
(async()=>{
 const [file,out]=process.argv.slice(2);await fs.mkdir(out);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
 for(const width of [1280,390,320,768,1440]){
  const page=await browser.newPage({viewport:{width,height:1000},locale:"zh-CN"});
  const errors=[];
  page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("nonlocal "+r.url());});
  page.on("pageerror",e=>errors.push(e.message));page.on("console",c=>{if(c.type()==="error")errors.push(c.text());});
  await page.goto(pathToFileURL(file).href);
  await page.screenshot({path:path.join(out,width+".png"),fullPage:true});
  const facts=await page.evaluate(()=>{
    const sizes=new Set(),warnings=[];let paths=0;
    const change=(id,val)=>{const el=document.getElementById(id);el.value=val;el.dispatchEvent(new Event("change"));};
    const items=id=>Array.from(document.getElementById(id).options,v=>v.value);
    const check=()=>{if(document.documentElement.scrollWidth>innerWidth+1)warnings.push("overflow");};
    for(const sys of items("system")){
      change("system",sys);
      for(const prof of items("profile")){
        change("profile",prof);
        for(const n of ($("step").disabled?["256"]:items("step"))){
          change("step",n);sizes.add(sys+"-"+prof+"-"+n);
          const r=active();check();
          if(r.x.length!==9||r.proper.length!==items("path").length)warnings.push("schema");
          for(const p of items("path")){
            change("path",p);paths++;
            if($("model").querySelectorAll("[data-atom]").length!==(r.atoms.length-6)/2)warnings.push("atom count");
            if($("model").querySelectorAll("line[stroke='#ffd678']").length!==3)warnings.push("bonds");
            if(!r.proper[p].slice(0,4).every(i=>$("model").querySelector("[data-atom='"+i+"']")))warnings.push("id");
            if($("now").textContent!==fmt(r.phi[frame()][p],2)+"°")warnings.push("angle");
          }
          move(0);if(!$("prev").disabled||$("time").textContent!=="0.0 fs")warnings.push("t0");
          move(8);if(!$("next").disabled||$("time").textContent!=="12.8 fs")warnings.push("t1");
          if(document.querySelectorAll("#terms tr").length!==9||document.querySelectorAll("#contrast tr").length!==3)warnings.push("table");
          if(/NaN|undefined|Infinity/.test(document.body.innerText))warnings.push("numeric");
          move(4);
        }
      }
    }
    check();return [sizes.size,paths,warnings.slice(0,5)];
  });
  assert.equal(facts[0],22);assert.ok(facts[1]>240);assert.deepEqual(facts[2],[]);
  await page.locator("#diff").click();assert.equal(await page.locator("#trace polyline").count(),1);
  await page.locator("#diff").click();assert.equal(await page.locator("#trace polyline").count(),2);
  await page.locator("#whole").click();
  assert.equal(await page.locator("#model [data-atom]").count(),22);
  await page.locator("#whole").click();await page.locator("#prev").click();
  assert.equal(await page.locator("#time").textContent(),"4.8 fs");
  const model=page.locator("#model"),loc=await model.boundingBox(),start=await model.innerHTML();
  await page.mouse.move(loc.x+loc.width*.4,loc.y+loc.height*.65);await page.mouse.down();
  await page.mouse.move(loc.x+loc.width*.7,loc.y+loc.height*.32,{steps:5});await page.mouse.up();
  assert.notEqual(start,await model.innerHTML());await page.locator("#reset").click();
  assert.equal(start,await model.innerHTML());assert.deepEqual(errors,[]);
  console.log(width,...facts);await page.close();
 }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
