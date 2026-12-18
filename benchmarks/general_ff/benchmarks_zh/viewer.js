"use strict";
const $=id=>document.getElementById(id);
const D=JSON.parse($("values").textContent);
const html=(id,str)=>{$(id).innerHTML=str;};
const text=(id,v)=>{$(id).textContent=v;};
const number=(n,d=3)=>Number(n).toFixed(d);
const count=n=>n.toLocaleString('en-US');
const delta=(n,k=3)=>(n>=0?"+":"−")+number(Math.abs(n),k);
const diff=n=>`<span class="${n>0?"bad":"good"}">${delta(n)}</span>`;
const range=(a,b)=>`[${delta(a)}, ${delta(b)}]`;
const unit="kcal/mol";
function options(id,entries,value){
  const el=$(id);el.replaceChildren(...entries.map(([k,v])=>new Option(v,k)));
  if(value!==undefined&&entries.some(([k])=>k===value)){el.value=value;}
}
const table=(id,labels,rows,mark=[])=>{
  const cells=(items,k)=>items.map(x=>`<${k}>${x}</${k}>`).join("");
  html(id,`<table><thead><tr>${cells(labels,"th")}</tr></thead><tbody>${rows.map((r,i)=>`<tr class="${mark.includes(i)?"mark":""}">${cells(r,"td")}</tr>`).join("")}</tbody></table>`);
  $(id).setAttribute("tabindex","0");
};
const jade="#008372",sky="#718e9b",copper="#b95430",blue="#386997";
const bars=(id,series)=>{
  const max=Math.max(...series.map(a=>a[1]));
  html(id,series.map(([k,x,c])=>`<div class="row"><span>${k}</span><span class="track" aria-hidden="true"><i style="--c:${c};--w:${max?100*x/max:0}%"></i></span><b>${number(x,x>=100?2:3)}</b></div>`).join(""));
};
const dataset={fig:"ByteFF-Pol 公开验证组",atlas:"NCIAtlas 独立检验",des:"DES370K 留出组",splinter:"SPLINTER v1"};
const label={common:"共同支持域",primary:"本项目全部支持样本",paper:"共同域 · 参考能量 ≤ 100",unique:"独立组去重",attractive:"参考能量 ≤ 0",weak:"0 < 参考能量 ≤ 10",repulsive:"10 < 参考能量 ≤ 100",above:"参考能量 > 100",ge2:"最近距离 ≥ 2 Å",lt2:"最近距离 < 2 Å",neutral:"两个中性分子",ion:"至少一个带电片段",opposite:"两侧异号",like:"两侧同号",novel:"有新单体",familiar:"旧单体新搭配",both_novel:"两个新单体",one_novel:"一个新单体",phosphorus:"含磷",sulfur:"含硫且不含磷",no_ps:"不含磷、硫",chon:"仅 H / C / N / O",opt_raw:"原始优化构型",opt_perturb:"优化构型扰动",random:"随机构型",matched:"旧总能面板交集"};
const caption={fig:"公开组用于回顾。ByteFF-Pol 与本项目都能覆盖该组全部分子对。强压缩构型会把采用 Lennard-Jones 排斥势的数值显著拉高。",atlas:"各系列的共同域可能比独立主检小。主检以 1,657 对为准，完整保留各系列的原始样本。",des:"DES370K 与训练数据同源。独立无序分子对按哈希留出，单体可能在拟合数据中出现过。",splinter:"SAPT0 分量与模型各项不严格等价。分子对共享片段。原始优化构型、扰动构型和随机构型有不同的能量分布。"};
const methods={mutual:"26A P",old_mutual:"25 P",static:"26A S",old_static:"25 S",pol_total:"ByteFF-Pol-25",ff_total:"ByteFF-26"};
const color={mutual:jade,old_mutual:sky,static:blue,old_static:"#90a9be",pol_total:copper,ff_total:"#80628f"};
const measures={pair_mae:"分子对等权 MAE",mean_pair_rmse:"逐对 RMSE 均值",pooled_mae:"逐帧 MAE",pooled_rmse:"全体帧 RMSE"};
const pretty=k=>k.startsWith("common_")?"共同域 · "+(label[k.slice(7)]??k.slice(7)):label[k]??k;
const metricOf=(p,k,m="pair_mae")=>p.metrics[k]?.[m];
const full=D.results.fig.common;
const current=metricOf(full,"mutual"),base=metricOf(full,"old_mutual"),official=metricOf(full,"pol_total");
bars("overview",[["25 P",base,"#89aab8"],["26A P",current,"#a9edbb"],["ByteFF-Pol-25",official,"#ffbd90"]]);
text("gap",delta(current-official));$("gap").classList.add("bad");
text("closed",number(100*(base-current)/(base-official),1)+"%");
options("dataset",Object.entries(dataset));options("metric",Object.entries(measures));
function datasetChange(){
 const set=$("dataset").value;
 options("subset",Object.keys(D.results[set]).map(k=>[k,pretty(k)]),set==="atlas"?"primary":"common");
 subsetChange(true);
}
function subsetChange(reset){
 const set=$("dataset").value, part=$("subset").value;
 const group=D.results[set][part];
 const preferred=(reset||!$("contrast").value)?(set==="atlas"?"mutual-old_mutual":"mutual-pol_total"):$("contrast").value;
 const names=["mutual-pol_total","mutual-old_mutual","static-old_static","mutual-static","mutual-ff_total","static-pol_total","static-ff_total","old_mutual-pol_total"];
 options("contrast",names.filter(k=>k in group.paired).map(k=>[k,k.split("-").map(t=>methods[t]).join(" − ")]),preferred);
 render();
}
function render(){
 const key=$("dataset").value,part=$("subset").value,metric=$("metric").value,versus=$("contrast").value;
 const p=D.results[key][part], c=p.paired[versus], x=versus.split("-");
 const onPair=metric==="pair_mae"||metric==="mean_pair_rmse",mi=metric==="mean_pair_rmse"?1:0;
 const order=["mutual","pol_total","old_mutual","static","old_static","ff_total"].filter(k=>p.metrics[k]);
 text("support",count(p.pairs)+" 个分子对 · "+count(p.rows)+" 帧");
 const shown=order.filter(k=>k!=="ff_total"||x.includes(k));
 bars("energy-chart",shown.map(k=>[methods[k],metricOf(p,k,metric),color[k]]));
 if (!shown.includes("ff_total")){
   const ff=document.createElement('div');ff.className="muted";
   ff.textContent="同组 ByteFF-26 为 "+number(metricOf(p,"ff_total",metric))+"。切换差值对照可将它加入图中。";
   $("energy-chart").append(ff);
 }
 const value=metricOf(p,x[0],metric)-metricOf(p,x[1],metric);
 let ci;
 if(onPair&&c.pairs){ci=[c.pairs.lower[mi],c.pairs.upper[mi]];}
 if(!onPair&&metric==="pooled_mae"&&versus==="mutual-pol_total"&&p.pooled_gap){ci=p.pooled_gap.interval;}
 let message=`<b class="ci-diff ${value>0?"bad":"good"}">${delta(value,4)}</b>`;
 message+=`<p>${methods[x[0]]} 的误差比 ${methods[x[1]]} ${value>=0?"高":"低"} ${number(100*Math.abs(value)/metricOf(p,x[1],metric),1)}%</p>`;
 if(ci){
   message+=`<p>配对 95% 区间 ${range(...ci)}${ci[0]<=0&&ci[1]>=0?"，包含零":""}</p>`;
 }else{message+="<p>此统计口径仅报告点估计。</p>";}
 if(onPair&&c.fragments){message+=`<p>按片段交叉抽样 ${range(c.fragments.lower[mi],c.fragments.upper[mi])}</p>`;}
 if(onPair){message+=`<p>前者误差较低的分子对占 ${number(100*c.better[mi],1)}%</p>`;}
 html("ci",message);
 const different=p.metrics.pol_total?"":"部分样本超出 ByteFF-Pol-25 的元素域，本范围不列该模型分数。";
 text("scope",caption[key]+different+(metric==="mean_pair_rmse"?"每对先计算自身 RMSE，再对分子对求平均。":""));
 table("energy-table",["模型","逐对 MAE","逐对 RMSE","逐帧 MAE","全体 RMSE","逐对偏差","P95","最大值"],
 order.map(k=>[methods[k],...["pair_mae","mean_pair_rmse","pooled_mae","pooled_rmse","pair_bias","p95","maximum"].map(t=>number(metricOf(p,k,t)))]),
 order.map((k,i)=>x.includes(k)?i:-1));
}
$("dataset").onchange=datasetChange;$("subset").onchange=()=>subsetChange(false);$("metric").onchange=render;$("contrast").onchange=render;
datasetChange();
table("across",["共同域","分子对","26A P","ByteFF-Pol-25","ByteFF-26","差值","95% 区间"],
["fig","atlas","des","splinter"].map(k=>{
 const p=D.results[k].common,c=p.paired["mutual-pol_total"];
 return [dataset[k],count(p.pairs),...["mutual","pol_total","ff_total"].map(z=>number(metricOf(p,z))),diff(c.delta[0]),range(c.pairs.lower[0],c.pairs.upper[0])];
}));
const bp=["attractive","weak","repulsive","above"],gl=["E ≤ 0","0 < E ≤ 10","10 < E ≤ 100","E > 100"];
const scale=66/D.gap.repulsive.contribution;
html("burden",bp.map((k,i)=>{
 const g=D.gap[k],v=g.contribution;
 return `<div class="row"><span>${gl[i]}</span><small>${count(g.rows)} 帧</small><div class="track" aria-hidden="true"><i style="--x:${30+Math.min(scale*v,0)}%;--w:${Math.abs(scale*v)}%;--c:${v>0?copper:jade}"></i></div><b>${delta(v,4)}</b></div>`;
}).join(""));
const rep=D.gap.repulsive;
text("attribution",`各段先按每对的全部帧数加权，合计 ${delta(current-official,4)}。10 到 100 区间内的逐帧 MAE 为 ${number(rep.ours)} 与 ${number(rep.official)}，26A P 平均偏低 ${number(-rep.mean_signed)} ${unit}。超过 100 的极端段对差距有抵消作用。`);
const mix=(p,m)=>`<span>${number(metricOf(p,"mutual",m))}</span> / ${number(metricOf(p,"pol_total",m))}`;
html("all-score",mix(full,"pair_mae"));
const cutoff=D.results.fig.paper;
html("paper-score",mix(cutoff,"pooled_mae"));
text("paper-range",`参考能量 ≤ 100 后，${count(cutoff.rows)} 帧逐帧平均。差值 ${delta(cutoff.pooled_gap.delta)}，95% 区间 ${range(...cutoff.pooled_gap.interval)}。`);

const ml={b8m:"B8-M 八轮 · 有效点",r1:"R1 · 有效点",r1_full:"R1 · 完整物理表",ff:"ByteFF-26",pol:"ByteFF-Pol-25",pol_q:"ByteFF-Pol-25 · 仅电荷"};
options("pose",Object.entries({independent:"主组",matched:"配对子集 · 原构象",second:"配对子集 · 第二构象",both:"配对子集 · 两帧均值"}));
options("net",[["all","全部"],["-1","−1"],["0","0"],["1","+1"]]);
options("surface",[["0","1.6 × 范德华半径"],["2","1.0 × 范德华半径"],["3","1.2 × 范德华半径"],["4","2.0 × 范德华半径"]]);
function molecule(){
 const g=D.single[$("pose").value],net=$("net").value,i=Number($("surface").value);
 const x=net==="all"?g:g.net[net];
 text("molecule-n",`${count(x.n)} 个分子 · 电势面与偶极原点一致`);
 table("molecular",["模型","电势均值","电势 P90","偶极均值","偶极 P90"],Object.entries(ml).map(([k,name])=>{
   const t=x.metrics[k];return [name,...[t.mean[i],t.p90[i],t.mean[1],t.p90[1]].map(z=>number(z))];
 }),[1]);
}
["pose","net","surface"].forEach(id=>$(id).onchange=molecule);molecule();
options("contact",["common","ge2","lt2","opt_raw"].map(k=>[k,label[k]]));
function cloud(){
 const x=D.electrostatic[$("contact").value];
 text("contact-n",`${count(x.pairs)} 个分子对 · ${count(x.n)} 帧`);
 bars("cloud",[["R1 · 有效点","r1",sky],["R1 · 物理单极","r1_direct",blue],["R1 · 球形穿透","r1_cloud",jade],["ByteFF-26","ff","#80628f"],["ByteFF-Pol-25","pol",copper]].map(([k,m,c])=>[k,x.metrics[m].pair_mae,c]));
}
$("contact").onchange=cloud;cloud();
const atlas=D.results.atlas;
table("transfer-table",["NCIAtlas · MAE","分子对","25 P","26A P","P 的变化","25 S","26A S","S 的变化"],
["primary","unique","R739x5","SH250x10","phosphorus","sulfur","chon"].map(k=>{
 const p=atlas[k];
 return [k==="primary"?"全部独立分子对":pretty(k),count(p.pairs),...["mutual","static"].flatMap(m=>[number(metricOf(p,"old_"+m)),number(metricOf(p,m)),diff(p.paired[m+"-old_"+m].delta[0])])];
}),[0]);
const phosphorus=D.development.P.terms.short;
html("counter",`<div>静电偏差<b style="color:#a9edbb">${delta(phosphorus.cp_bias,2)}</b></div><div>总能偏差<b style="color:#ffbd90">${delta(phosphorus.pred.mutual.bias,2)}</b></div><small>26A P · 预测减参考 · kcal/mol</small>`);
text("hashes","26A 发行记录  "+D.release+"\n"+Object.entries(D.inputs).map(([k,v])=>k+"  "+v).join("\n"));
$("save").onclick=()=>{
 const url=URL.createObjectURL(new Blob([JSON.stringify(D)+"\n"],{type:"application/json"}));
 const a=document.createElement("a");a.download="general-ff-26.json";a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);
};
