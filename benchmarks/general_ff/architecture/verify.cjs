"use strict";
const {chromium}=require("playwright-core"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url"),fs=require("node:fs/promises"),path=require("node:path");
(async()=>{
  const [file,out]=process.argv.slice(2);
  await fs.mkdir(out);
  const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-dev-shm-usage"]});
  try{
    for(const width of [1440,360,390,768,1024]){
      const p=await browser.newPage({viewport:{width,height:1060},locale:"zh-CN"}),warnings=[];
      p.setDefaultTimeout(4000);
      p.on("pageerror",e=>warnings.push(e.stack));
      p.on("console",m=>{if(m.type()==="error")warnings.push(m.text())});
      p.on("request",r=>{if(!r.url().startsWith("file://"))warnings.push(r.url())});
      await p.goto(pathToFileURL(file).href);
      async function validate(name){
        assert.deepEqual(warnings,[]);if(name==="default"&&width<=390)await p.screenshot({path:path.join(out,"small"+width+".png"),fullPage:true});
        const info=await p.evaluate(()=>({width:document.documentElement.scrollWidth,
          bad:/NaN|undefined|Infinity|\[object Object\]/.test(document.body.innerText),
          nodes:[...document.querySelectorAll(".panel,section,main")].filter(x=>x.clientWidth&&x.scrollWidth>x.clientWidth+1).map(x=>[x.id||x.className,x.clientWidth,x.scrollWidth,x.innerText.slice(0,20)])}));
        assert(info.width<=width,JSON.stringify([width,name,info]));assert(!info.bad,name);assert.deepEqual(info.nodes,[],name);
        if(width===1440||width===360)await p.screenshot({path:path.join(out,name+width+".png")})
      }
      await validate("default");
      if(await p.isVisible("[data-section=verdict]")){
        assert.equal(await p.isVisible("#verdict"),true);
        assert.match(await p.innerText("#nitStats"),/0\.588/);
        assert.match(await p.innerText("#nitStats"),/0\.368/);
        assert.match(await p.innerText("#nitGap"),/N–N.*0\.415.*0\.475 D/);
        assert.match(await p.innerText("#nitSummary"),/35 对/);
        assert.match(await p.innerText("#nitPressure"),/2462/);
        await p.click("#nitKind [data-v=original]");
        assert.match(await p.innerText("#nitStats"),/0\.333/);
        assert.equal(await p.locator("#nitStats tbody tr").count(),3);
        await p.selectOption("#nitFamily","amide");
        assert.match(await p.innerText("#nitCount"),/27 个分子.*仅作诊断/);
        await validate("nitrogen");
        assert.equal(await p.locator("#nitStats .t").evaluate(e=>e.scrollWidth<=e.clientWidth+1),true);
        for(const family of ["amine","conjugated","macro"])await p.selectOption("#nitFamily",family);
        if(await p.isVisible("#pairOpen")){
          await p.click("#pairOpen");
          assert.match(await p.innerText("#pairRatio"),/46\.28%/);
          assert.match(await p.innerText("#pairRatio"),/201 对.*87 对/);
          assert.match(await p.innerText("#pairTable tr.mark"),/0\.715/);
          await validate("paired");
          await p.selectOption("#pairSet","-1");
          assert.match(await p.innerText("#pairTable tr.mark"),/0\.918/);
          await p.selectOption("#pairAlign","all");
          assert.match(await p.innerText("#pairTable tr.mark"),/0\.923/);
          await p.selectOption("#pairSet","0");
          assert.match(await p.innerText("#pairTable tr.mark"),/0\.486/);
          await p.selectOption("#pairSet","1");
          await p.selectOption("#pairSet","without_nh2");
          assert.match(await p.innerText("#pairTable"),/285 对/);
          await p.selectOption("#pairSet","pooled");
          assert.match(await p.innerText("#pairRatio"),/46\.25%/);
          await validate("allatoms");
        }
        await p.click("[data-jump=inversion]");
        assert.equal(await p.isVisible("#inversion"),true);
        assert.equal(await p.locator("#invGraph polyline").count(),4);
        assert.match(await p.innerText("#invDirection"),/反向/);
        assert.match(await p.innerText("#invValues"),/0\.5111/);
        assert.match(await p.innerText("#invLimit"),/0\.200/);
        assert.match(await p.innerText("#invEngine"),/5,166/);
        assert.match(await p.innerText("#invSupport"),/共 0 个/);
        assert.match(await p.innerText("#invCoverage"),/2,438,720/);
        assert.match(await p.innerText("#invCoverage"),/253 个/);
        await validate("nf3");
        assert.equal(await p.locator("#invErrors .t").evaluate(e=>e.scrollWidth<=e.clientWidth+1),true);
        await p.selectOption("#invProbe","PF3");
        assert.match(await p.innerText("#invValues"),/−0\.3911/);
        assert.match(await p.innerText("#invPrecision"),/1\.3571/);
        assert.match(await p.innerText("#invLimit"),/0\.443/);
        await p.selectOption("#invMetric","1");
        assert.match(await p.innerText("#invErrors tr.mark"),/3\.902/);
        await p.click("#invZero");assert.match(await p.innerText("#invDirection"),/接近零/);
        assert.equal(await p.inputValue("#invH"),"6");
        await p.locator("#invH").press("Home");
        assert.match(await p.innerText("#invIndex"),/−0\.40/);
        await p.locator("#invH").press("End");
        assert.match(await p.innerText("#invIndex"),/0\.40/);
        for(const m of ["PH3","NH3"]){
          await p.selectOption("#invProbe",m);
          for(let j=0;j<=12;j++){
            await p.locator("#invH").fill(String(j));
            assert.equal(await p.locator("#invValues b").count(),3);
          }
        }
        await p.selectOption("#invMetric","2");
        await p.click("#invZero");
        assert.match(await p.innerText("#invSupport"),/共 1 个/);
        await validate("nh3");
      }
      if(await p.isVisible("[data-section=isolate]")){
        await p.click("[data-section=planar]");
        assert.match(await p.innerText("#roleChecks"),/150/);
        assert.match(await p.innerText("#roleAtom"),/355\/400/);
        assert.match(await p.innerText("#roleExample"),/H₁.*H₂/s);
        await validate("alkene");
        await p.selectOption("#roleOrder","swap");
        await p.selectOption("#roleKind","amide");
        assert.match(await p.innerText("#roleExample"),/H₂.*H₁/s);
        assert.match(await p.innerText("#roleAtom"),/21\/27/);
        assert.match(await p.innerText("#roleAtom"),/0\.01522/);
        assert.match(await p.innerText("#roleEffective"),/37\.0%/);
        await validate("amide");
        await p.click("[data-section=isolate]");
        assert.match(await p.innerText("#isoBars"),/5.110/);
        assert.match(await p.innerText("#isoProof"),/255/);
        assert.match(await p.innerText("#isoFrame"),/2\.868/);
        assert.match(await p.innerText("#isoFrame"),/812/);
        assert.equal(await p.locator("#isoFrame tbody tr").count(),3);
        assert.equal(await p.locator("#isoSigns tbody tr").count(),4);
        await p.selectOption("#isoMode","j");
        assert.match(await p.innerText("#isoFrame tr.mark"),/31\/62/);
        assert.match(await p.innerText("#isoBars"),/4.246/);
        assert.equal(await p.locator("#isoSigns tbody tr").count(),2);
        await validate("coulomb");
        await p.selectOption("#isoSplit","dev");
        await p.selectOption("#isoLevel","heavy");
        assert.match(await p.innerText("#isoBars"),/8.066/);
        await p.selectOption("#isoMode","s");
        for(const level of ["near","far","middle","all","hydrogen"])await p.selectOption("#isoLevel",level);
        for(const metric of ["2","3","4","5","0"])await p.selectOption("#isoMetric",metric);
        assert.match(await p.innerText("#isoBars"),/1.442/);
        await validate("static");
        await p.click("[data-section=sources]");
      }
      if(await p.isVisible("[data-section=sources]")){
        assert.equal(await p.locator("#sourceBench tbody tr").count(),7);
        assert.match(await p.innerText("#sourceBars"),/3.71%/);
        await p.selectOption("#sourceDistance","1");
        assert.match(await p.innerText("#sourceBars"),/7.87%/);
        for(const k of ["1","2","3"])await p.selectOption("#sourceMetric",k);
        await validate("fields");
        if(await p.isVisible("#blindPanel")){
          assert.equal(await p.locator("#independentScore tbody tr").count(),7);
          await p.selectOption("#independentSet","S");
          for(const k of ["U-C","U-B","U-Q","T-U","O-H"]){
            await p.selectOption("#independentCompare",k);
            assert.equal(await p.locator("#independentDifference tbody tr").count(),2);
          }
          await p.locator("#blindPanel").scrollIntoViewIfNeeded();
          await validate("independent")
        }
        await p.click("[data-section=pressure]");
        assert.match(await p.innerText("#placementEffect"),/1814.6/);
        assert.match(await p.innerText("#stressCheck"),/71.912/);
        await validate("pressure");
        await p.selectOption("#placementMode","S");await p.selectOption("#placementSeed","137");
        assert.match(await p.innerText("#pressureTerms"),/8 个固定快照/);
        await p.click("[data-section=components]");
        assert.match(await p.innerText("#projectionCheck"),/3.563/);
        for(const mode of ["s","p"]){
          await p.selectOption("#componentArm",mode);
          for(const split of ["confirm","dev"]){
            await p.selectOption("#componentSplit",split);
            for(const contact of ["far","mid","near","all"]){
              await p.selectOption("#componentScope",contact);
              assert.equal(await p.locator("#radialCheck tbody tr").count(),10)
            }
          }
        }
        await validate("components");
        await p.click("[data-section=torsion]");
      }
      assert.equal(await p.locator("#curve polyline").count(),3);
      assert.equal(await p.locator("#heat button").count(),96);
      assert.match(await p.innerText("#insight"),/292.5°/);
      for(const k of await p.locator("#scan option").evaluateAll(a=>a.map(o=>o.value))){
        await p.selectOption("#scan",k);
        assert.equal(await p.locator("#curve polyline").count(),3);
      }
      await p.selectOption("#model","control");
      await p.click("#measure [data-v='1']");
      await p.locator("#angleIndex").press("End");
      assert.equal(await p.innerText("#angle"),"352.5°");
      await p.selectOption("#surface","base");await p.click("#mapMode [data-v=error]");
      await p.click("#heat [data-cell='5']");assert.match(await p.innerText("#surfaceInfo"),/232.5°/);
      await p.selectOption("#aggregate","surface");await validate("map");
      await p.click("[data-section=total]");
      await validate("total");
      if(await p.isVisible("#polar"))await p.selectOption("#polar","static");
      for(const k of await p.locator("#stratum option").evaluateAll(a=>a.map(o=>o.value))){
        await p.selectOption("#stratum",k); assert(!/NaN|undefined/.test(await p.innerText("#total")));
      }
      await p.click("[data-section=response]");await validate("response");
      await p.selectOption("#subset","water");
      assert.equal(await p.locator("#trimer option").count(),3);
      assert.match(await p.innerText("#trimerValues"),/4.411/);
      await p.selectOption("#subset","other");assert.equal(await p.locator("#trimer option").count(),66);
      if(await p.isVisible("[data-section=near]")){
        await p.click("[data-section=near]");await validate("near");
        assert.equal(await p.locator("#contact button").count(),64);
        assert.equal(await p.locator("#contact .conflict").count(),10);
        assert.match(await p.innerText("#contactDetails"),/86.0%/);
        assert.match(await p.innerText("#contactDetails"),/0.156/);
        await p.selectOption("#waterModel","allowed");
        assert.match(await p.innerText("#contactDetails"),/不参与拟合/);
        await p.click('#contact [data-pos="2"]');
        assert.match(await p.innerText("#contactDetails"),/通过距离过滤/);
        await p.locator('#contact [data-pos="2"]').press("ArrowDown");
        assert.equal(await p.locator('#contact [aria-pressed="true"]').getAttribute("data-pos"),"10");
        await p.click("#responseView [data-v=ref]");
        for(const v of ["1","2","0"]){await p.selectOption("#shell",v);await validate("contact"+v)}
        await p.click("#responseView [data-v=model]");await p.selectOption("#waterModel","base");
        if(await p.isVisible("#nearResults")){
         await p.click("#outcome [data-v='1']");
         assert.equal(await p.locator("#tripID option").count(),48);
         await p.selectOption("#tripID","47");
         assert.equal(await p.locator("#tripEnergy tbody tr").count(),8);
         await validate("triples")
        }
      }
      await p.click("[data-section=native]");await p.check("#pen");await p.check("#induce");
      await p.selectOption("#rank","2");assert.match(await p.innerText("#switch"),/32,903/);
      await validate("native");
      await p.click("[data-section=torsion]");await p.selectOption("#model","multiple");
      await p.reload();await validate("reset");
      await p.close();console.log("checked",width);
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
