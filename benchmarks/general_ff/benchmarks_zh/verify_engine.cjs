"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const {chromium}=require("playwright-core");

(async()=>{
 const [folder,shots]=process.argv.slice(2);
 const target=path.resolve(folder,"general-ff-native.html");
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1344,390,320,768,1024]){
   const page=await browser.newPage({viewport:{width,height:width>=900?900:880},locale:"zh-CN",acceptDownloads:true});
   const errors=[];
   page.on("pageerror",e=>{errors.push(e.message);console.log("ERROR",e.message);});
   page.on("request",r=>{if(r.url().startsWith("http"))errors.push(r.url());});
   page.setDefaultTimeout(5000);
   await page.goto(pathToFileURL(target).href);
   const img=page.locator("#mol");
   const pixels=()=>img.evaluate(e=>e.toDataURL().slice(100));
   const initial=await pixels();
   assert.ok(initial.length>4000);
   const snap=width===1344?"engine.png":"engine-"+width+".png";
   await page.screenshot({path:path.join(shots,snap)});
   const p=await img.boundingBox();
   await page.mouse.move(p.x+p.width*.37,p.y+p.height*.48);
   await page.mouse.down();await page.mouse.move(p.x+p.width*.65,p.y+p.height*.65,{steps:6});await page.mouse.up();
   assert.notEqual((await pixels())===initial,true);
   await page.click("#reset");
   assert.equal((await pixels())===initial,true);
   await page.click("#force");
   assert.equal((await pixels())===initial,false);
   await page.click("#force");
   await page.click("#next");assert.match(await page.innerText("#time"),/0\.1 fs/);
   await page.click("#prev");assert.match(await page.innerText("#time"),/0\.0 fs/);
   if(width===1344){
    const [dl]=await Promise.all([page.waitForEvent("download"),page.click("#csv")]);
    const rows=fs.readFileSync(await dl.path(),"utf8").trim().split("\n");
    assert.equal(dl.suggestedFilename(),"26A-water3-mutual.csv");
    assert.equal(rows.length,129*9+1);
    assert.equal(rows[1].split(",").length,16);
    assert.equal(rows.at(-1).split(",")[0],"128");
    assert.ok(rows.every(r=>r.split(",").length===16));
    await page.evaluate(()=>document.getElementById("gap").scrollIntoView());
    await page.screenshot({path:path.join(shots,"engine-gap.png")});
   }
   const tally=await page.evaluate(()=>{
    const $=id=>document.getElementById(id);
    const change=(k,v,type="change")=>{$(k).value=v;$(k).dispatchEvent(new Event(type));};
    const choices=id=>Array.from($(id).options,x=>x.value);
    const data=JSON.parse($("data").textContent);
    const count={series:0,frames:0,sets:0,speeds:0};
    function check(k){
     const s=$(k).innerText;
     if(/NaN|undefined|Infinity/.test(s))throw Error("Invalid value in "+k+" "+s.slice(-88));
     if(document.documentElement.scrollWidth>innerWidth)throw Error("Overflow "+k);
    }
    for(const name of choices("system")){
     change("system",name);
     for(const key of choices("mode")){
      change("mode",key);
      const a=data.cases[key];
      count.series++;
      const last=a.z.length-1;
      change("atom",last);
      for(const i of [0,1,Math.floor(a.t.length/2),a.t.length-1]){
       change("step",i,"input");check("replay");check("check");
       for(const [id,val] of [["pe",a.e[i]],["et",a.total[i]],["ep",a.polar?.[i]]]){
        const s=val==null?"已关闭":val.toFixed(6);
        if($(id).textContent!==s)throw Error(id+" "+key+" value");
       }
       if($("vector").textContent!==a.f[i][last].map(v=>v.toFixed(4)).join("  "))throw Error("force "+key);
       count.frames++;
      }
     }
    }
    for(const k of choices("panel")){change("panel",k);check("gap");count.sets++;
     if(Math.abs(Number($("delta").textContent)-data.sets[k].delta)>.0005001)throw Error("CI delta");
    }
    for(const k of choices("bench")){change("bench",k);check("speed");count.speeds++;}
    document.querySelectorAll("details").forEach(x=>x.open=true);check("top");
    return count;
   });
   assert.deepEqual(tally,{series:8,frames:32,sets:7,speeds:4});
   assert.deepEqual(errors,[]);
   console.log(width,tally);
   await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
