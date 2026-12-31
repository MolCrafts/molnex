"use strict";
const {chromium}=require("playwright-core");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
(async()=>{
 const [target,shots]=process.argv.slice(2);
 fs.mkdirSync(shots,{recursive:true});
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
 try{
  for(const width of [1360,390,320,768,1024]){
    const page=await browser.newPage({viewport:{width,height:960},locale:"zh-CN",acceptDownloads:true});
    const errors=[];
    page.on("request",r=>{if(!/^(file|blob):/.test(r.url()))errors.push(r.url())});
    page.on("pageerror",e=>{errors.push(e.message);console.log(e.message)});
    const fits=async tag=>assert.ok((await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth))<=1,[tag,width]);
    const snap=async tag=>page.screenshot({path:path.join(shots,width+"-"+tag+".png")});
    await page.goto(pathToFileURL(path.resolve(target)).href);
    await page.evaluate(()=>document.fonts.ready);
    const rec=await page.evaluate(()=>JSON.parse(document.querySelector("#data").textContent));
    assert.equal(await page.locator("#ts svg").count(),1);
    await fits("start");
    await snap("top");
    assert.match(await page.innerText("#values"),/3,663\.0/);
    assert.match(await page.innerText("#insight"),/57\.4/);
    assert.match(await page.innerText("#count"),/9,216/);
    assert.match(await page.innerText("#values"),/3,720\.4/);
    for(const [sec,s] of Object.entries(rec.sections)){
      if(sec!=="long")await page.selectOption("#period",sec);
      const length=Object.keys(s.series).length;
      assert.equal(await page.locator("#values tbody tr[data-m]").count(),length);
      assert.equal(await page.locator("#ts circle").count(),length*s.blocks);
      assert.equal(await page.locator("#rdf path").count(),length);
      await page.selectOption("#seed","1137");
      for(const key in s.series){
        await page.locator('#keys button[data-m="'+key+'"]').click();
        assert.equal(await page.inputValue("#focus"),key);
        await fits(sec+"-"+key);
      }
      await page.selectOption("#focus","lj");
      await page.selectOption("#quantity","temperature_K");
      await page.check("#solo");
      assert.equal(await page.locator("#ts circle").count(),s.blocks);
      await page.selectOption("#radius","12");
      await page.locator("#rdf svg").hover();
      assert.equal(await page.locator("#tip").isVisible(),true);
      await page.mouse.move(2,5);
      await page.uncheck("#solo");
      const show=sec==="long"&&length===5;
      assert.equal(await page.locator("#swaps").isVisible(),show);
      if(show){
        await page.locator("#swaps").scrollIntoViewIfNeeded();
        await snap("swaps");
        for(const metric of Object.keys(rec.contrasts.all)){
          await page.selectOption("#swapMetric",metric);
          assert.equal(await page.locator("#effect strong").count(),4);
          assert.doesNotMatch(await page.innerText("#effect"),/NaN|undefined|Infinity/);
        }
      }
      const [down]=await Promise.all([page.waitForEvent("download"),page.click("#csv")]);
      assert.equal(down.suggestedFilename(),"water-"+sec+"-1137.csv");
      const csv=fs.readFileSync(await down.path(),"utf8").trim().split("\r\n");
      assert.equal(csv.length,1+length*s.blocks);
      assert.doesNotMatch(csv.join(""),/NaN|undefined|Infinity/);
      await page.selectOption("#seed","all");
      await fits(sec);
    }
    await page.click("summary");await fits("notes");
    assert.deepEqual(errors,[]);
    assert.doesNotMatch(await page.innerText("body"),/NaN|undefined|Infinity/);
    await page.close();
    console.log(width,"ok",Object.keys(rec.sources).join(" "));
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
