"use strict";
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright-core");
(async()=>{
 const [src,shots]=process.argv.slice(2);
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1344,390,320,768,1024]){
   const page=await browser.newPage({viewport:{width,height:900},locale:"zh-CN"});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(r.url().startsWith("http"))errors.push(r.url());});
   await page.goto(pathToFileURL(path.resolve(src)).href);
   await page.screenshot({path:path.join(shots,"contact-"+width+".png"),fullPage:true});
   const count=await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const change=(id,value)=>{get(id).value=value;get(id).dispatchEvent(new Event("change"));};
    const read=JSON.parse(get("dataset").textContent);
    let n=0;
    for(const entry of Array.from(get("pair").options)){
     change("pair",entry.value);
     for(const mode of ["angle","distance","angular","radial"]){
      change("mode",mode);
      const options=get("fixed").style.display==="none"?[get("at").options[0]]:Array.from(get("at").options);
      for(const opt of options){
       change("at",opt.value);
       for(const field of ["error","energy"]){
        change("scale",field);
        const table=get("raw").rows, a=Number(get("at").value);
        const rows=read.filter(d=>d.key===entry.value&&(
         mode==="angle"?d.grid==="new"&&d.distance===a:mode==="distance"?d.grid!=="stencil"&&d.angle===a:
         d.grid==="stencil"&&(mode==="angular"?d.distance===3.3:d.angle===150)));
        if(table.length!==rows.length+1||rows.length<4||get("plot").querySelectorAll("circle").length!==4*rows.length||
          get("plot").outerHTML.includes("NaN")||document.documentElement.scrollWidth>innerWidth)throw Error("layout or chart");
        for(const line of Array.from(table).slice(1)){
          const x=Number(line.cells[0].textContent);
          const row=rows.find(r=>r[mode==="angle"||mode==="angular"?"angle":"distance"]===x);
          ["quantum","p2","element_4","ff26"].forEach((k,i)=>{
            if(Math.abs(+line.cells[i+1].textContent-row[k])>5.01e-5||
             line.cells[i+1].classList.contains("bad")!==(row[k]*row.quantum<0))throw Error("mismatched cell");
          });
        }
        n++;
       }
      }
     }
    }
    return n;
   });
   assert.equal(count,416);
   await page.locator("#weak").click();
   assert((await page.locator("#raw .bad").count())>0);
   assert.equal(await page.locator("#at").inputValue(),"4.4");
   await page.selectOption("#compare","local");
   assert.equal(await page.locator("#plot polyline").count(),3);
   assert.deepEqual(errors,[]);
   console.log(width,count,"views passed");
   await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
