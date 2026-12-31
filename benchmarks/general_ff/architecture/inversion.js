const invFamilies={macro:"三类等权",amide:"伯酰胺",conjugated:"其他共轭",amine:"其他非共轭"};
const invNames={NF3:"NF₃",PF3:"PF₃",NH3:"NH₃",PH3:"PH₃"};
const invMetrics={normal_D:"法向变化",vector_D:"向量变化",dipole_D:"偶极向量",esp16:"1.6 倍外势",esp20:"2.0 倍外势"};
let nitView="reversal";
function plotNitrogen(){
 const a=D.inversion, kind=$("nitFamily").value,flip=nitView==="reversal",macro=kind==="macro";
 const sample=a.nh2[nitView][kind],m=sample.metrics,k=flip?"normal_D":"dipole_D",main=m[k];
 const label=flip?"法向响应误差":"总偶极向量误差";
 const status=sample.eligible?(sample.passed?"通过预设判据":"未达预设判据"):"少于 30，仅作诊断";
 put("nitCount",`${sample.n} ${flip?"对构型":"个分子"} · ${status}`);
 put("nitStats",`<div class="nitResult"><strong>${label} · D</strong><b>${main.ratio<1?"降低 ":"增加 "}${pct(Math.abs(1-main.ratio))}</b></div>
 ${bars([["原始 R1",main.mean[0]],["修正后",main.mean[1]]])}
 ${table(["误差","原始","修正后","95% 区间","优 / 劣"],Object.entries(m).map(([id,v])=>[invMetrics[id],F(v.mean[0]),F(v.mean[1]),interval(...v.interval,3).replace(", ",", <span>")+"</span>",v.improved+" / "+v.worsened]),0)}`);
 let note=flip?"只反转两个氢，所有重原子固定。配对误差衡量预测的偶极变化与量化变化之差。":"每个骨架一个原构型。外势取每个分子壳层 RMSE 的均值，单位 kcal/(mol·e)。";
 let result=flip?`${main.improved} 对法向误差减小，${main.worsened} 对增加。`:`${main.improved} 个分子总偶极更准，${main.worsened} 个更差。`;
 if(macro)result+=flip?"改善的 35 对都还没有补足法向响应，唯一变差的一对含 N–N 键。":"两个指标达到预设降幅。原构型与反转均通过，保留为可选读出。";
 else if(!sample.eligible)result+="这一组不单独做通过判定。";
 put("nitSummary",`<div class="${sample.eligible&&sample.passed?"note":"warning"}">${result}</div>`);
 put("nitDesign",note+(macro?" 三个家族各占 1/3。":" 组内每个骨架等权。")+" 误差越小越好，差值为新增读出减去 R1。");
}
function startReview(){
 if(!D.inversion){
   for(const id of ["verdict","inversion"])document.querySelector(`[data-section=${id}]`).hidden=true;
   return;
 }
 const a=D.inversion,t=a.training,s=a.signed,w=D.liquid.summary;
 fill("nitFamily",invFamilies,"macro");
 tabs("nitKind",key=>{nitView=key;plotNitrogen()});
 change("nitFamily",plotNitrogen);
 put("nitSource",`98 个未参与拟合的独立骨架，含 27 个伯酰胺、31 个其他共轭分子和 40 个其他非共轭分子，各取 12 对反转。全部 134 个构型在量化前已锁定，几何筛查标记 ${t.flags} 个。密度拟合 RKS PBE0/def2-TZVPD，4 级网格。按骨架配对重采样 ${a.nh2.resamples} 次，种子 ${a.nh2.seed}。原构型至少一项改善 10%，反转法向响应至少改善 20%，改善区间上端须小于零，其他指标无可靠退化。`);
 put("nitFits",`固定主干后，新增的 ${t.parameters} 个参数在 ${t.train.toLocaleString("en-US")} 个图上拟合。另 ${t.test.toLocaleString("en-US")} 个留出图的 MBIS 对照中，${t.local} 类局部读出达标，${t.transfer} 类分子指标达标。上方采用独立的整分子 PBE0 对照。`);
 put("nitGap",`新增项仅沿 NH₂ 局部法向，不能改动面内误差。36 对构型仍有平均 ${F(s.mean_transverse_D)} D 的面内变化误差。面外修正量相对于所需改变量的中位比为 ${pct(s.fraction_quartiles[1])}。唯一的 N–N 反例经 5 级网格、关闭密度拟合复算后，法向误差仍由 ${F(a.strict_pair.signed[0])} 增至 ${F(a.strict_pair.signed[1])} D。`);
 put("nitPressure",`60A 水盒静态和互极化分支的平均压力为 ${F(w.S.pressure_atm,0)} 和 ${F(w.P.pressure_atm,0)} atm。需重新验证短程与静电的配合。`);
 document.querySelectorAll("[data-jump]").forEach(b=>b.onclick=()=>{
   document.querySelector(`[data-section=${b.dataset.jump}]`).click();
   document.querySelector("nav").scrollIntoView({block:"start"});
 });
 plotNitrogen();
 startPairs();
 fill("invProbe",invNames,"NF3");
 fill("invMetric",{0:"偶极向量 · D",1:"1.6 倍外势",2:"2.0 倍外势"},"0");
 change("invProbe invMetric",drawInversion);
 $("invH").addEventListener("input",drawInversion);
 $("invZero").onclick=()=>{$("invH").value=6;drawInversion()};
 put("invLegend",`<span style="--color:${navy}">PBE0</span><span class="dash" style="--color:${red}">原始 R1</span><span style="--color:${green}">连续轴</span>`);
 const n=a.native,z=n.maxima,max=key=>Math.max(...Object.entries(z).filter(([k])=>k.endsWith(key)).map(v=>v[1]));
 put("invEngine",`<p class="help">氨与水 · 同一图轴表 · 相互作用能 kcal/mol</p>
 ${table(["高度","原版刚体投影","图轴扩展"],[["down","−0.2"],["plane","0"],["up","+0.2"],["saturated","+0.4"]].map(([k,name])=>[name,F(n.energy["stock-"+k],6),F(n.energy["graph-"+k],6)]))}
 <p class="note">图轴扩展共复算 ${n.frames.toLocaleString("en-US")} 帧。与引擎能量差分相比，最大原子力分量差 ${sci(max("_atoms"))} kcal/(mol·Å)，最大应变导数差 ${sci(max("_strain"))} kcal/mol。</p>`);
 put("invAudit",`<p>原版刚体每次换几何都重新投影。扩展仅限串行非周期永久静电。从源码重新构建后复核 ${n.builds} 组连续轴输入、${n.prior} 组 NH₂ 输入、${n.ordinary} 组普通输入、${n.graph} 组历史图轴输入，拒绝 ${n.rejected} 个非法输入。旧版 ${n.reproduced} 份示例导出结果一致。</p><p>general-ff-permanent-v2.zip SHA-256</p><code>${n.archive}</code>`);
}
function drawInversion(){
 const key=$("invProbe").value,g=D.inversion.panels[key],j=+$("invH").value;
 const [h,old,now,qm,strict]=g.series[j];
 const box=$("invGraph"),W=Math.max(240,box.clientWidth),H=W<440?230:275,L=42,R=W-10,U=16,B=H-31;
 const ymax=Math.max(...g.series.flatMap(r=>r.slice(1,4)).map(Math.abs));
 const unit=Math.ceil(ymax*11)/10;
 const x=t=>L+(R-L)*(t+0.4)/0.8, y=z=>U+(B-U)*(1-z/unit)/2;
 const line=(a,b,c,d,color="#dce2df",dash="")=>`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${color}" stroke-dasharray="${dash}"/>`;
 const dot=(t,v,color,r,open=false)=>`<circle cx="${x(t)}" cy="${y(v)}" r="${r}" fill="${open?"white":color}" stroke="${open?color:"white"}" stroke-width="${open?1.5:1}"/>`;
 const path=(pts,color,dash="")=>`<polyline fill="none" stroke="${color}" stroke-dasharray="${dash}" stroke-width="2.6" stroke-linejoin="round" points="${pts.map(([t,v])=>x(t)+","+y(v)).join(" ")}"/>`;
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${invNames[key]} 三个等价邻居反转时的有符号偶极">`;
 for(const v of [-unit,-unit/2,0,unit/2,unit])
   svg+=line(L,y(v),R,y(v),v===0?"#8b9c99":"#e0e6e2")+`<text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v===0?0:F(v,2)}</text>`;
 for(const t of [-.4,-.2,0,.2,.4])
   svg+=line(x(t),B,x(t),B+4,"#bfccc6")+`<text x="${x(t)}" y="${B+21}" text-anchor="middle">${t===0?0:F(t,1)}</text>`;
 svg+=line(x(0),U,x(0),B,"#c4d0ca","5 4")+line(x(h),U,x(h),B,"#7b8988","2 3");
 const sm=Array.from({length:321},(_,i)=>{
    let t=(i-160)/400,u=Math.min(1,Math.max(-1,3*t)),f=(15*u-10*u**3+3*u**5)/8;
    return [t,g.k*t+g.b*f];
 });
 svg+=path(g.series.map(r=>[r[0],r[3]]),navy)+path(sm,green);
 for(const sign of [-1,1]){
   svg+=path([[sign*.4,sign*(g.k*.4+g.b)],[0,sign*g.b]],red,"6 5")+dot(0,sign*g.b,red,3.1,true);
 }
 for(const [t,,,v] of g.series)svg+=dot(t,v,navy,3);
 svg+=dot(0,0,red,2.7,true)+dot(h,qm,navy,6)+dot(h,old,red,4.6,true)+dot(h,now,green,3.3);
 box.innerHTML=svg+"</svg>";
 box.onclick=e=>{
   const rect=box.getBoundingClientRect(),v=0.8*((e.clientX-rect.left)*W/rect.width-L)/(R-L)-0.4;
   $("invH").value=g.series.reduce((best,p,i)=>Math.abs(v-p[0])<Math.abs(v-g.series[best][0])?i:best,0);
   drawInversion();
 };
 const mark=h===0?"0":signed(h,Math.abs(h)<.001?5:Math.abs(h)<.1?3:2);
 $("invH").setAttribute("aria-valuetext","h = "+mark); put("invIndex","h = "+mark);
 const num=v=>Math.abs(v)<1e-9?"0":Math.abs(v)<.001?sci(v):signed(v,4);
 put("invValues",[["PBE0",qm,navy],["原始 R1",old,red],["连续轴",now,green]].map(([n,v,c])=>`<div><span>${n} · D</span><b style="color:${c}">${num(v)}</b></div>`).join(""));
 const help=strict===null?"严格复核只覆盖非负高度。":`严格复核为 ${num(strict)} D。`;
 put("invPrecision",`${help} 深蓝圆点为 PBE0 单点，连线仅作引导。平面上下的两个橙色空心点表示旧轴的单侧极限，恰好共面时旧读出置零。滑块按样本排列，横轴按 h 比例绘制。`);
 const pairKey={NH3:"7-1",PH3:"15-1",NF3:"7-9",PF3:"15-9"}[key];
 put("invSupport",`R1 训练图里，与 ${invNames[key]} 同中心元素、同种三等价配体元素的 THREE 位点共 <b>${D.inversion.scope.train.pairs[pairKey]||0} 个</b>。正式独立评测中为 0 个。`);
 put("invTitle",invNames[key]+" 的两侧差值");
 put("invDelta",`<div class="focus"><span>h = ±10⁻⁵ · 两构型偶极之差的绝对值</span><b>${F(Math.abs(g.jump[0]),4)} → ${sci(Math.abs(g.jump[1]))} D</b><span>原始 R1 → 连续轴</span></div>`);
 const ambiguous=Math.abs(qm)<.001||Math.abs(now)<.001;
 const current=ambiguous?"当前点太接近零，不判定方向。":qm*now<0?"当前高度的连续轴与量化参考反向。":"当前高度的方向一致。";
 const flag=g.disagree.length>0;
 const list=flag?`严格复核中，h 为 ${g.disagree.join("、")} 时仍然反向。`:"严格复核中，未见两者都超过 0.001 D 且反向的点。";
 put("invDirection",`<div class="${flag?"warning":"note"}">${current} ${list}</div>`);
 put("invLimit",`<h3>仅重拟合中心偶极的限制</h3>
 <p>保留其余 R1 系数，任意单一中心幅度在 h = ${g.fixed.heights.join("、")} 两点上，至少一点的误差不小于 <strong>${F(g.fixed.worst_at_least_D,3)} D</strong>。</p>
 <p class="help">同时放开随高度线性变化项的系数时，三点给出的下界为 ${F(g.joint.worst_at_least_D,4)} D。下界由严格复核算得，不代表训练后可达到的误差。</p>`);
 const m=+$("invMetric").value;
 put("invErrors",table(["探针","原始 R1","连续轴","变化"],Object.entries(invNames).map(([id,title])=>{
   const u=D.inversion.panels[id].mean;return [title,F(u[0][m]),F(u[1][m]),signed(u[1][m]-u[0][m])];
 }),Object.keys(invNames).indexOf(key)));
}
function drawPaired(){
 const p=D.inversion.paired,s=p.stats[$("pairAlign").value][$("pairSet").value],r=s.methods.r1_full;
 const q=s.difference.r1_increment.response;
 const rows=[["b8m_full","8 轮完整"],["r1","R1 有效点"],["r1_direct","R1 物理电荷"],["r1_full","R1 完整"]];
 put("pairTable",`<div class="row"><h3>分子偶极误差 · D</h3><span class="help">${s.n} 对构象</span></div>
 ${table(["静态表","原构象","第二帧","响应"],rows.map(([key,name])=>{
 const item=s.methods[key];return [name,F(item.first_D),F(item.second_D),F(item.response_D)]}),3)}
 <p class="help">响应误差是两帧偶极变化的预测值与量化值之差的模。完整表在物理电荷上增加局部永久偶极。有效点电荷是单独的读出。</p>`);
 const f=r.fraction;
 put("pairRatio",`<h3>R1 完整表 · 两帧平方误差构成</h3>
 <div class="pairStack"><div style="width:${100*(1-f)}%">共同 ${pct(1-f,2)}</div><div style="width:${100*f}%">变化 ${pct(f,2)}</div></div>
 <p class="help">变化项占比的 95% 区间为 ${pct(r.ci[0])} 至 ${pct(r.ci[1])}。共同偏差的均方根为 ${F(r.shared_rms_D)} D。</p>
 <div class="note">物理电荷保持不变时，加入局部偶极使 ${q.improved} 对的响应误差减小、${q.worsened} 对增加。平均差为 ${signed(q.mean)} D，95% 区间为 ${interval(...q.ci,3)} D。</div>`);
 put("pairNote",`按相同原子映射做正旋转叠合。令两帧偶极误差分别为 e₁ 和 e₂，共同偏差取两者的平均向量，响应误差取两者的差向量。两帧均方误差等于共同偏差模平方加上响应误差模平方的 1/4。按净电荷分层做 ${p.resamples} 次骨架配对重采样。原有 288 对中只有 ${p.nh2} 对具有合格的中性 NH₂ 位点，均没有 THREE，${p.sites_changed} 个原子的局部轴有效性发生变化。共复核 3,456 个误差值，最大差 ${sci(p.original_max_gap_D)} D。本项为已有评测的事后分解，未调参。`);
}
function startPairs(){
 const d=D.inversion,scope=d.scope,train=scope.train,impact=d.impact;
 if(d.paired){
  $("pairReport").hidden=false;
  fill("pairSet",{pooled:"全部",neutral:"中性",negative:"负离子",positive:"正离子",without_nh2:"排除 NH₂ 位点"},"pooled");
  for(const o of $("pairSet").options)o.value=({neutral:"0",negative:"-1",positive:"1"})[o.value]||o.value;
  fill("pairAlign",{heavy:"重原子",all:"全原子"},"heavy");
  change("pairSet pairAlign",drawPaired);
  $("pairOpen").onclick=()=>{$("pairReport").focus({preventScroll:true});$("pairReport").scrollIntoView({block:"start"})};
  drawPaired();
 }else $("pairOpen").hidden=true;
 const names={train:"R1 训练",monitor:"原监控",independent:"独立骨架",alternate:"第二构象"};
 put("invCoverage",`<div><h3>这次修改会影响多少张图</h3>
 ${table(["来源","总图数","命中图","位点"],Object.entries(names).map(([k,title])=>{
  const g=scope[k];return [title,g.n.toLocaleString("en-US"),g.graphs,g.sites]
 }),0)}</div><div class="pairCards">
 <p>训练图中有 ${train.pairs["7-6"]} 个位点是氮连三个等价碳。原有两组正式评测都没有这种三等价邻居的轴，穿面跳变无法解释换构象时的总体误差。</p>
 <p class="help">${impact.n} 个训练图上，改用连续轴后 ${impact.better} 个分子的总偶极误差降低，${impact.worse} 个上升，其余在数值容差内不变，最坏一例增加 ${F(impact.worst_delta)} D。训练回放只检查原有几何的影响。默认权重不变。</p></div>`);
}

startReview();
