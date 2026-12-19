"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const label = {...data.names, s30:"30A S0", p30:"30A P0", s27:"27A S0", p27:"27A P0"};
const val = x => x.toFixed(4);
const change = n => (n>0?"+":n===0?"":"−")+val(Math.abs(n));
const count = n => n.toLocaleString("en-US");
const sign = n => n>0?"positive":n===0?"":"negative";
const put = (k,v) => { $(k).textContent = v; };
const blind = data.independent.all;
const primary = blind.contrasts["p60r2-p30r0"];
const gains = primary.mean.map((v,i)=>100*v/blind.metrics.p30r0.mean[i]);
const publicGap = data.public.fig.paired["p60r2-pol"].delta[0];
function tile(title,n,unit){
  return `<article><span>${title}</span><b class="${sign(n)}">${change(n)}</b><small>${unit}</small></article>`;
}
$("highlights").innerHTML = tile("新组　能量 MAE 差",primary.mean[0],"对 30A P0　·　kcal/mol")+
 tile("新组　合力误差变化",primary.mean[1],"对 30A P0　·　kcal/(mol·Å)")+
 tile("公开验证组　能量 MAE 差",publicGap,"对 ByteFF-Pol-25　·　kcal/mol");
put("gate",data.preferred?"主比较通过":"主比较未通过");
put("stamp",data.model);
function row(k,base,values){
  return `<tr class="${k==="p60r2"?"chosen":k===base?"rival":""}"><td>${label[k]}</td>${values.map(x=>"<td>"+val(x)+"</td>").join("")}</tr>`;
}
$("blind").innerHTML = Object.keys(blind.metrics).sort((a,b)=>blind.metrics[a].mean[1]-blind.metrics[b].mean[1])
  .map(k=>row(k,"p30r0",[...blind.metrics[k].mean,data.independent.near.metrics[k].mean[1],data.independent.far.metrics[k].mean[1]])).join("");
const span = (v,i=0)=>"["+change(v.lower[i])+", "+change(v.upper[i])+"]";
put("primary",`60A P2 相对 30A P0，能量 MAE 变化 ${gains[0].toFixed(1)}%，合力误差变化 ${gains[1].toFixed(1)}%。按单体重采样，两项误差差值的 95% 区间依次为 ${span(primary.endpoints)} 和 ${span(primary.endpoints,1)}。`);
function panels(){
 const s=data.public[$("panel").value], base=$("against").value, a="p60r2";
 const q=s.paired[a+"-"+base], v=q.delta[0];
 put("cohort",count(s.pairs)+" 对　·　"+count(s.rows)+" 帧");
 put("population","前两列先在各对内统计，再对分子对等权平均。");
 $("models").innerHTML=Object.keys(s.metrics).sort((x,y)=>s.metrics[x].pair_mae-s.metrics[y].pair_mae)
   .map(k=>row(k,base,[s.metrics[k].pair_mae,s.metrics[k].mean_pair_rmse,s.paper[k].pooled_mae])).join("");
 put("cutoff",`末列只统计参考能量 E ≤ 100 kcal/mol 的 ${count(s.paper_rows)} 帧，按构型等权计算 MAE。`);
 put("title","60A P2 减 "+label[base]);
 $("effect").innerHTML=`<div class="band"><div>分子对等权 MAE 差<strong class="${sign(v)}">${change(v)}</strong></div><div>两套 95% 区间<br>对　${span(q.pairs)}<br>单体 ${span(q.monomers)}</div></div>`;
 const zones={attractive:"E ≤ 0",weak:"0–10",repulsive:"10–100",above:"E > 100"};
 const list=Object.entries(zones).map(([k,z])=>[z,(s.contributions[a][k]?.contribution??0)-(s.contributions[base][k]?.contribution??0),s.contributions[a][k]?.rows??0]);
 const limit=Math.max(1e-10,...list.map(([,d])=>Math.abs(d)));
 $("bins").innerHTML=list.map(([z,d,n])=>{
   const size=48*Math.abs(d)/limit;
   return `<div class="bin" title="${count(n)} 帧"><span>${z}</span><div class="track"><span class="bar ${sign(d)}" style="left:${d<0?50-size:50}%;width:${size}%"></span></div><span class="number ${sign(d)}">${n?change(d):"无样本"}</span></div>`;
 }).join("");
 const diff=s.paper[a].pooled_mae-s.paper[base].pooled_mae;
 const ci=[q.pairs,q.monomers];
 const decision=ci.every(c=>c.upper[0]<0)?"两种区间均支持 60A P2 的全组 MAE 较低。":ci.every(c=>c.lower[0]>0)?"两种区间均支持参照表的全组 MAE 较低。":"至少一套全组差异区间包含零，无法确定跨单体的优劣。";
 put("gap",decision+`按 E ≤ 100 的构型等权时，MAE 差为 ${change(diff)} kcal/mol。`);
}
const colors=["#64768c","#975397","#b65020","#00796a"];
function plot(){
 const mode=$("mode").value, col=+$("metric").value, n=+$("step").value;
 const series=Object.values(data.traces).filter(r=>r.label===(mode==="mutual"?"P2":"S2")).sort((a,b)=>a.weight-b.weight);
 const vals=series.flatMap(r=>r.series.map(v=>v[col]));
 const lo=Math.min(...vals), hi=Math.max(...vals);
 const x=i=>81+i*489/31, y=v=>242-(v-lo)*211/(hi-lo);
 const item=series[0].series[n][0];
 let svg="";
 for(let i=0;i<5;i++){
  const v=lo+(hi-lo)*i/4, h=y(v);
  svg+=`<line class="grid" x1="81" x2="570" y1="${h}" y2="${h}"/><text x="71" y="${h+5}" text-anchor="end">${v.toFixed(3)}</text>`;
 }
 for(const i of [0,7,15,23,31]){
  svg+=`<text x="${x(i)}" y="275" text-anchor="middle">${series[0].series[i][0]}</text>`;
 }
 svg+=`<line stroke="#223b43" stroke-dasharray="4 4" x1="${x(n)}" x2="${x(n)}" y1="17" y2="251"/>`;
 series.forEach((r,j)=>{
   const pts=r.series.map((v,i)=>x(i)+","+y(v[col])).join(" ");
   svg+=`<polyline fill="none" stroke-linejoin="round" stroke-width="${r.selected?3.8:2.5}" stroke="${colors[j]}" points="${pts}"/><circle cx="${x(n)}" cy="${y(r.series[n][col])}" r="5" fill="${colors[j]}" stroke="white" stroke-width="1.5"/>`;
 });
 $("plot").innerHTML=svg;
 put("offset",count(item));
 $("tracks").innerHTML=series.map((r,j)=>`<tr class="${r.selected?"chosen":""}"><td><span class="l" style="background:${colors[j]}"></span>${r.weight} ${r.selected?"获选":""}</td><td>${val(r.series[n][col])}</td><td>${count(r.step)}</td></tr>`).join("");
}
for(const id of ["panel","against"])$(id).onchange=panels;
for(const id of ["mode","metric"])$(id).onchange=plot;
$("step").oninput=plot;
$("selected").onclick=()=>{
 const r=data.traces["four_"+$("mode").value];
 $("step").value=r.series.findIndex(t=>t[0]===r.step);
 plot();
};
panels();plot();
