"use strict";

const study=D.diagnose;
const localNames={B:"B · 原始 R1",Q:"Q · 调整电荷",O:"O · 氧偶极",H:"H · 氢偶极",C:"C · 总矩约束",U:"U · 量化电场",T:"T · 阻尼电场"};
const localKeys=Object.keys(localNames);
const inspected=(fields)=>fields.map(([name,value])=>`<div><span>${name}</span><b>${value}</b></div>`).join("");
function checkBars(list,format,mark){
 const max=Math.max(...list.map(([_,v])=>Math.abs(v)),1e-15);
 return '<div class="checkbars">'+list.map(([name,v],i)=>`<div class="barrow"><span>${name}</span><div class="track"><div style="width:${100*Math.abs(v)/max}%;background:${i===mark?green:i===0?red:navy}"></div></div><strong>${format(v)}</strong></div>`).join("")+"</div>"
}
function sourceTable(){
 const group=study.source,idx=+$("sourceDistance").value,kind=+$("sourceMetric").value;
 const data=group.review,fmt=(v,n=2)=>kind===3?F(v,3):pct(v,n);
 put("sourceTitle",kind===3?"能量 MAE · kcal/mol":"平均相对误差");
 put("sourceBars",checkBars(localKeys.map(name=>[localNames[name],data[name][kind][idx]]),v=>fmt(v),5));
 put("sourceKey",inspected([["原表 B",fmt(data.B[kind][idx])],["约束 C",fmt(data.C[kind][idx])],["学场 U",fmt(data.U[kind][idx])]]));
 put("sourceBench",`<div class="row"><h2>从电场到电子响应</h2><span class="badge">${idx?F(group.radii[idx-1],2)+" Å":"四层等权"}</span></div>
 ${table(["静态参数表","未阻尼电场","阻尼电场","响应矩阵","库仑 MAE · kcal/mol"],localKeys.map(k=>[localNames[k],...data[k].map((v,i)=>i===3?F(v[idx]):pct(v[idx],2))]),5)}
 <p class="warning">U 把四层平均的物理电场误差从 ${pct(data.B[0][0],2)} 降至 ${pct(data.U[0][0],2)}，但响应矩阵误差从 ${pct(data.B[2][0],2)} 变为 ${pct(data.U[2][0],2)}。输入电场预测与极化响应需要独立检查。</p>
 <p class="help">B 使用原始分子矩。Q 至 T 匹配同一分子总偶极与四极。仅 Q 改变原子电荷。T 在拟合中使用引擎阻尼，U 使用未阻尼点矩场。没有用液体压力或三体能反调这些参数。</p>`);
}
function independentTable(){
 const cohort=$("independentSet").value,choice=$("independentCompare").value;
 const record=study.trials.summary[cohort],compare=record.contrasts[choice],v=compare.change;
 const msg=study.trials.passed?"两种来源都通过当前三体比较，仍需新分子图验证。":"局部源场读出未通过两套取样的全部三体条件，保留原有默认表。";
 put("independentScore",`<div class="data-stack"><div class="${study.trials.passed?"note":"warning"}">${msg}</div>
 ${table(["参数表","未阻尼电场","阻尼电场","最低阶 MAE","完整三体 MAE","最低阶 P95","完整三体 P95"],localKeys.map(k=>[localNames[k],...record.scores[k].map((v,i)=>i<2?pct(v,2):F(v,4))]),5)}
 <p class="help">场按六组有向相互作用的相对范数平均。能量误差单位为 kcal/mol。P95 为绝对误差的第 95 百分位。当前来源为 ${cohort}2 的 24 帧。</p></div>`);
 put("independentDifference",`<div class="data-stack">${table(["指标","平均绝对误差差","95% 配对区间","误差下降","改善构型","判据"],["最低阶","完整三体"].map((name,i)=>[name,signed(v.mean[i],4),interval(v.lower[i],v.upper[i],4),pct(compare.decision.relative_reduction[i],1),v.improved[i]+" / 48",compare.decision.outcomes[i]?"通过":"未通过"]))}
 <p class="help">以前者减后者，负差表示前者误差更小。每项要求 MAE 相对下降至少 10%，三个种子同向，配对区间上界小于零。主比较为 U 对 C，另须优于 B。</p></div>`)
}
function pressureTable(){
 const k=$("placementMode").value,seed=$("placementSeed").value;
 const id=seed?k+"-"+seed:k,rows=study.source.pressure[id],v=study.source.strain[id];
 put("placementEffect",`<h3>相同分子矩下更换原子分配</h3>
 <div class="focus"><div><span>O 减 H · 诱导压力差</span><b>${signed(rows["O-H"][0],1)} atm</b><span>永久压力差 ${signed(rows["O-H"][1],1)} atm</span></div></div>
 ${table(["源场","诱导压力","永久压力变化","诱导能"],["B","Q","O","H"].map(j=>[localNames[j],signed(rows[j][0],1),signed(rows[j][1],1),F(rows[j][2])]))}
 <p class="help">永久压力以 B 为参照。O 和 H 的原子电荷相同，分子总偶极和四极亦相同。Q 改变原子电荷，未重做短程表。仅比较可隔离的分项。</p>`);
 const names={"D-S":"直接诱导","M-D":"反馈增量","M-S":"全部诱导"};
 put("pressureTerms",`<h3>冻结 B 的径向表，按体积导数分解</h3>
 ${checkBars(Object.keys(names).map(j=>[names[j],v[j][0]]),x=>signed(x,0),2)}
 ${table(["开关差","压力 atm","每分子能量"],Object.keys(names).map(j=>[names[j],signed(v[j][0],1),signed(v[j][1])]),2)}
 <p class="help">${k}2 来源 · ${seed?"8":"24"} 个固定快照。能量为 kcal/mol 每分子。用同一程序、同一 S2 径向表的能量做刚体体积差分，横条长度表示压力差绝对值。压力由各项大幅抵消后得到。</p>`);
}
function componentTable(){
 const split=$("componentSplit").value,which=$("componentArm").value,scope=$("componentScope").value;
 const a=study.radial[split],g=a.groups[scope],j=g.fields,z=g.variants;
 const options=["78","88","78rC","78xC","78rT","78xT","60xC","60xT","60rT","keep"];
 const nick={"78":"78A 原配","88":"88 · 60rC","keep":"固定总量"};
 put("fieldCheck",`<h3>独立库仑合力误差</h3>
 ${checkBars([["R1",j.j1[1]],["72A",j.j72[1]],["88",j.j88[1]]],v=>F(v),2)}
 <p class="help">${a.pairs} 对 · ${a.pairs*(scope==="all"?3:1)} 帧 · 冻结密度参考。按片段平移合力误差的模求平均，单位 kcal/(mol·Å)。</p>`);
 put("forceCheck",`<h3>加回其余作用后的总合力误差</h3>
 ${checkBars(["78","88","78rC"].map(i=>[nick[i]||i,z[which+i][1]]),v=>F(v),1)}
 <p class="help">隔离 ${study.native.retired} 个异常训练帧后重新训练 88，三层合并的总合力误差为 ${F(a.clean[which+"88"][1])}。隔离没有改变这组误差的主要来源。</p>`);
 put("radialCheck",`<div class="row"><h2>短程项承担了哪些误差</h2><span class="unit">能量 kcal/mol · 力 kcal/(mol·Å)</span></div>
 ${table(["短程读出","总能 MAE","总合力","余项能 MAE","余项合力","力平方交叉项"],options.map(k=>{const v=z[which+k];return [nick[k]||k,...v.slice(0,4).map(x=>F(x)),signed(v[5],2)]}),1)}
 <p class="help">60 或 78 指短程基表，r 为有理基函数，x 为重叠函数。C 用独立库仑参考拆分，T 用模型预测拆分。交叉项是两类力误差向量内积均值的两倍，负数表示抵消。固定总量仅重新划分势能。</p>`);
 const sub=study.native.shifts[split];
 const modes={parent:"72A 图表",legacy:"刚体投影",reduced:"直接删项",adjusted:"总四极补偿"};
 put("projectionCheck",`<div class="row"><h2>原生轴限制下的四极近似</h2><span class="unit">仅受影响的 ${sub.frames} 帧 · 三层合并</span></div>
 ${table(["方案","参考能量误差","参考合力误差","相对原势的合力变化","最近层合力变化","原子峰值 P95","最大原子变化"],Object.keys(modes).map(k=>[modes[k],...[0,1,3,4,5,6].map(i=>F(sub.effects[k][i]))]),3)}
 <p class="warning">补偿分子总四极会加大部分原子的受力偏差。该变体仅供研究，未进入离线导表包。</p>`);
}
function startStudies(){
 if(!study){
   ["sources","components"].forEach(id=>document.querySelector("[data-section="+id+"]").hidden=true);
   if(!D.liquid)document.querySelector("[data-section=pressure]").hidden=true;
   else document.querySelectorAll("#pressure > :not(#water)").forEach(el=>el.hidden=true);
   return;
 }
 const fields=study.source,fig=fields.five;
 fill("sourceDistance",{"0":"全部距离",...Object.fromEntries(fields.radii.map((r,i)=>[i+1,F(r,2)+" Å"]))});
 change("sourceDistance sourceMetric",sourceTable);sourceTable();
 if(study.trials){
   $("blindPanel").hidden=false;
   fill("independentCompare",{"U-C":"U 对 C","U-B":"U 对 B","U-Q":"U 对 Q","T-U":"T 对 U","O-H":"O 对 H"});
   change("independentSet independentCompare",independentTable);independentTable()
 }
 put("offsiteResults",`<h2>添加两个极化中心的反例</h2>
 ${table(["读出","平均响应误差","2.85 Å","3.15 Å","3.65 Å","5.50 Å","最低阶 MAE","完整 MAE","完整 P95"],["base","joint","virtual"].map((k,i)=>[["R1 原表","联合拟合三点","五位点"][i],...fig[k].map((v,j)=>j<5?pct(v,2):F(v,4))]),2)}
 <p class="help">响应取 128 个额外方向，能量 MAE 与 P95 取原 48 组三聚体，单位 kcal/mol。固定五位点输入时，近场训练矩阵在半正定约束下的误差下界为 ${pct(fields.bound,2)}。虚位点只做了气相零步核验。</p>`);
 change("placementMode placementSeed",pressureTable);pressureTable();
 put("stressCheck",`<h2>原生压力与能量体积导数的最大绝对差</h2>
 ${table(["48 帧 · 逐帧对照","原版 atm","隔离副本 atm","原子力变化"],["S","M","D"].map((k,i)=>[["关闭极化","MUTUAL","DIRECT"][i],...fields.native[k].map(v=>F(v,5))]),2)}
 <p class="warning">原版 DIRECT 在 48 帧上都超过 20 atm。隔离副本只改变倒空间纯诱导项的维里符号。原生产轨迹用无极化或 MUTUAL，均未采用该修改。这里只验证各向同性压力。</p>`);
 change("componentSplit componentScope componentArm",componentTable);componentTable();
 const a=study.native,nicks={cluster:"整簇导表",remap:"局部轴复算",rank2:"72A 与 78A",rank1:"一阶精确化",projected:"四极研究变体"};
 $("deliveryCheck").hidden=false;
 put("deliveryCheck",`<h2>原生引擎能否保持导出势的逐原子导数</h2>
 ${table(["核验内容","单点数","最大能量差","最大原子力差"],a.rows.map(([k,n,e,f])=>[nicks[k],n,sci(e),sci(f)]),2)}
 <div class="inspect">${inspected([["二阶精确算例",a.exact],["仅限刚体算例",a.rigid],["一阶可用图",a.rank1+" / "+a.graphs]])}</div>
 <p class="warning">上表核对每个已导出的势。若把仅限刚体的投影直接当柔性原子力，最大偏差可达 ${F(a.peak)} kcal/(mol·Å)。一阶简化避开了未启用的横轴，但不解决任意二阶矩的表示限制。</p>
 <p class="help">72A 和 78A 使用配套父权重，显式选择、中性气相、零步。v3 保留 ${a.files} 个原生输入文件并拒绝 ${a.invalid} 个不兼容请求。能量单位 kcal/mol，力单位 kcal/(mol·Å)。</p>`)
}
startStudies();
