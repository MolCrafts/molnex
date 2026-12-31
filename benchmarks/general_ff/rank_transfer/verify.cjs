"use strict";
const {pathToFileURL} = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const {chromium} = require("playwright-core");

(async()=>{
  const [source, dest] = process.argv.slice(2);
  const browser = await chromium.launch({executablePath:process.env.CHROME, args:["--disable-dev-shm-usage"]});
  try {
    for(const width of [1180,320,768,390,1440]) {
      const page = await browser.newPage({viewport:{width,height:940},locale:"zh-CN"});
      const problems=[];
      page.on("request",r=>{if(/^https?:/.test(r.url())) problems.push("external "+r.url());});
      page.on("pageerror",e=>problems.push(e.message));
      page.on("console",c=>{if(c.type()==="error") problems.push(c.text());});
      await page.goto(pathToFileURL(path.resolve(source)).href);
      await page.screenshot({path:path.join(dest,"overview-"+width+".png"),fullPage:true});
      const r=await page.evaluate((full)=>{
        const get=k=>document.getElementById(k);
        const data=JSON.parse(get("data").textContent);
        const update=(k,v)=>{get(k).value=v; get(k).dispatchEvent(new Event("change"));};
        let tests=0,groups=0,methods=0;
        const check=(ok,why)=>{if(!ok) throw Error([get("panel").value,get("group").value,get("comparison").value,why].join(" "));};
        const numeric=txt=>parseFloat(txt.replace("−","-").replaceAll(",",""));
        check(get("methods").querySelectorAll(".clipped").length===1,"expected FIG outlier");
        get("scale").click();
        check(!get("methods").querySelectorAll(".clipped").length,"full scale");
        get("scale").click();
        for(const [k,x] of Object.entries(data.panels)){
          update("panel",k);
          check(get("group").value===x.first,"default group");
          for(const [g,y] of Object.entries(x.groups)){
            groups++;
            update("group",g);
            const rows=Object.entries(y.metrics);
            check(get("rows").childElementCount===rows.length,"row mismatch");
            methods+=rows.length;
            check(get("comparison").options.length === Object.keys(y.contrasts).length,"missing comparison");
            for(const [j,[c,v]] of Object.entries(y.contrasts).entries()){
              if (!full && j!==0) continue;
              update("comparison",c);
              check(Math.abs(numeric(get("effect").textContent)-v.d)<0.00005001,"wrong delta");
              check([...get("point").querySelectorAll("span")].map(t=>t.textContent).join("|")===c.split("-").map(key=>data.names[key]).join("|"),"wrong model names");
              check(!document.querySelector(".left .clipped,.right .clipped"),"selected score clipped");
              check(get("ci").childElementCount===Object.keys(v.ci).length,"wrong uncertainty");
              check(get("scope").textContent.startsWith(y.n.toLocaleString("en-US")+" "),"wrong denominator");
              check(get("methods").querySelectorAll(".left,.right").length===2,"highlight");
              check(!/undefined|NaN|Infinity|null/.test(document.querySelector("main").textContent),"nonfinite text");
              if(j===0 || full&&window.innerWidth===320){
                check(document.documentElement.scrollWidth<=window.innerWidth,"page overflows");
                for(const key of ["point","scope","ci","methods","effect"]){
                  check(get(key).scrollWidth<=get(key).clientWidth+1,"element overflows "+key);
                }
              }
              tests++;
            }
          }
        }
        check(groups===data.counts.slices&&methods===data.counts.estimates,"totals");
        if (full) check(tests===data.counts.comparisons,"not all selections");
        for(const button of get("shortcuts").children){
          button.click();
          check(button.getAttribute("aria-pressed")==="true","quick link");
          check(numeric(button.children[1].textContent)===numeric(get("effect").textContent),"card");
        }
        return {tests,groups,methods};
      },width===320||width===1180);
      await page.screenshot({path:path.join(dest,"excluded-"+width+".png"),fullPage:true});
      const [file]=await Promise.all([page.waitForEvent("download"),page.locator("#download").click()]);
      assert.equal(file.suggestedFilename(),"R1-heavy-excluded.csv");
      const raw = await fs.readFile(await file.path(),"utf-8");
      assert.equal(raw.trim().split(/\r?\n/).length,8);
      assert.match(raw,/60A P2/);
      assert.doesNotMatch(raw,/ByteFF-Pol/);
      await page.selectOption("#panel","shell_medium");
      await page.selectOption("#group","near");
      await page.screenshot({path:path.join(dest,"shell-"+width+".png"),fullPage:true});
      assert.deepEqual(problems,[]);
      console.log(width,r);
      await page.close();
    }
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
