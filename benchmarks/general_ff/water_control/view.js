"use strict";
const $=k=>document.getElementById(k);
const data=JSON.parse($("data").textContent);
const labels={
  spline:["26A S","#006f60","B8-M 静态电荷，含球形穿透、排斥与色散。"],
  mutual:["26A P","#b45015","LAMMPS AMOEBA 互诱导与配套短程参数。与 S 的差同时包含短程重调和极化。"],
  lj:["ByteFF-26","#2d5eae","单水参数中的电荷与 LJ。H 电荷为中性微调至多 2.98×10⁻⁸ e。仅检验此分支，官方溶剂配方不在本次比较内。"],
  ewq:["只换电荷","#93467c","ByteFF-26 水分支 LJ 和 Ew 电荷。"],
  ewlj:["只换 LJ","#a16b05","ByteFF-26 水分支电荷和 Ew 的氧 LJ。"],
  ew:["Ew 对照","#326b81","Ew 电荷和氧 LJ，采用本次对照的求解条件。"]
};
const metrics={
 pressure_atm:["分子压力","atm",1],raw_atm:["原生压力","atm",1],temperature_K:["温度","K",2],
 hvap_kcal_mol:["气化焓估计","kcal/mol",3],peak_A:["O–O 峰位","Å",2],height:["峰高","",3],
 neighbors_3_3:["近邻数","",3],Smin:["最小波矢 S(k)","",4],oxygen_msd_4ps_A2:["4.096 ps 均方位移","Å²",3]
};
const txt=m=>labels[m][0],col=m=>labels[m][1];
const options=d=>Object.keys(d).map(k=>'<option value="'+k+'">'+d[k][0]+'</option>').join("");
const fmt=(n,d=1)=>n.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const badge=m=>'<i style="background:'+col(m)+'"></i>'+txt(m);
const cells=(a,tag="td")=>a.map(x=>"<"+tag+">"+x+"</"+tag+">").join("");
const table=(head,rows)=>"<thead><tr>"+cells(head,"th")+"</tr></thead><tbody>"+rows.map(r=>"<tr>"+cells(r)+"</tr>").join("")+"</tbody>";
const seed=()=>$("seed").value, period=()=>$("period").value;
const section=()=>data.sections[period()];
const focus=()=>$("focus").value;
const active=()=>Object.keys(labels).filter(m=>section().series[m]);
const get=(m,s=seed())=>section().series[m][s];
const val=(m,s=seed(),k="all")=>get(m,s).summary[k];
const keys=()=>Array.from({length:section().blocks},(_,i)=>"block_"+String(i+1).padStart(2,"0"));
const times=()=>keys().map((k,i)=>(section().start+(section().end-section().start)*(i+1)/section().blocks)/1000);
function switchPeriod(){
 const previous=focus();
 $("focus").innerHTML=options(Object.fromEntries(active().map(k=>[k,labels[k]])));
 if(active().includes(previous)) $("focus").value=previous;
 else if(period()==="short")$("focus").value="mutual";
 $("solo").checked=false;
 render();
}
function render(){
 const m=focus(),row=val(m),s=section(),k=seed();
 $("count").textContent=fmt(row.samples,0)+" 条热力学记录 · "+fmt(row.frames,0)+" 帧氧坐标";
 const reference=m==="lj"?"spline":"lj";
 const diff=row.pressure_atm-val(reference).pressure_atm;
 const hn=row.hvap_kcal_mol-data.reference.hvap_kcal_mol;
 $("insight").innerHTML=badge(m)+" 的分子压力比 "+txt(reference)+(diff<0?" 低 ":" 高 ")+"<strong>"+fmt(Math.abs(diff))+" atm</strong>。气化焓估计比参照值"+(hn<0?"低 ":"高 ")+fmt(Math.abs(hn),3)+" kcal/mol。";
 const id=["pressure_atm","raw_atm","temperature_K","hvap_kcal_mol","peak_A","height","neighbors_3_3"];
 const body=$("values").querySelector("tbody");
 body.innerHTML=active().map(key=>'<tr data-m="'+key+'" class="'+(m===key?"active":"")+'">'+cells([badge(key),...id.map(z=>fmt(val(key)[z],metrics[z][2]))])+'</tr>').join("")+
 '<tr class="ref">'+cells(["参照尺度",fmt(data.reference.pressure_atm,4),"—","298.15",fmt(data.reference.hvap_kcal_mol,3),"2.80","2.57","—"])+'</tr>';
 for(const tr of body.querySelectorAll("[data-m]"))tr.onclick=()=>choose(tr.dataset.m);
 $("hint").textContent=period()==="short"?"同一时间窗下比较三组。26A P 与 S 也使用不同短程参数，两者差异不能全归因于极化。":"各组均舍弃前 65.536 ps。ByteFF-26 一行来自单个水分子的原始参数导出，不能代表官方溶剂推荐。";
 $("block").textContent=s.blocks+" 个区块，每块 "+fmt((s.end-s.start)/1000/s.blocks,3)+" ps · 横轴为区块结束时刻";
 $("keys").innerHTML=active().map(k=>'<button type="button" data-m="'+k+'" aria-pressed="'+(k===m)+'">'+badge(k)+'</button>').join("");
 for(const b of $("keys").children)b.onclick=()=>choose(b.dataset.m);
 let init=get(m).startup,temps=init.map(x=>x.maximum);
 const span=temps.length===1?fmt(temps[0]):fmt(Math.min(...temps))+"–"+fmt(Math.max(...temps));
 const first=[...new Set(init.map(x=>x.step))].join("、");
 $("startup").textContent=txt(m)+" 在第 "+first+" 步记录到全程最高温度 "+span+" K。表中压力均来自保留段。";
 $("bySeed").innerHTML=table(["种子","分子压力 atm","前半段 atm","后半段 atm","温度 K","ΔH kcal/mol"],
 data.seeds.map(x=>[x,fmt(val(m,x).pressure_atm),fmt(val(m,x,"first").pressure_atm),fmt(val(m,x,"last").pressure_atm),fmt(val(m,x).temperature_K,2),fmt(val(m,x).hvap_kcal_mol,3)]));
 $("source").innerHTML=Object.entries(data.sources).map(([k,v])=>"实验 "+k+" · SHA-256 &nbsp; "+v).join("<br>");
 $("notes").innerHTML=Object.entries(labels).filter(([m])=>Object.values(data.sections).some(s=>s.series[m])).map(([m,v])=>"<li>"+badge(m)+"　"+v[2]+"</li>").join("");
 $("ewnote").hidden=!data.contrasts.all;
 $("tip").hidden=true;
 swap();
 draw();
}
function choose(m){$("focus").value=m;render()}
function swap(){
 const show=period()==="long"&&!!data.contrasts.all;
 $("swaps").hidden=!show;
 if(!show)return;
 const q=$("swapMetric").value,[label,u,n]=metrics[q];
 const f=m=>fmt(val(m)[q],n);
 const g=k=>{const v=data.contrasts[seed()][q][k];return (v>0?"+":"")+fmt(v,n)+(u?" "+u:"")};
 $("factorTable").innerHTML=table([label+(u?" / "+u:""),"原 LJ","Ew LJ"],[["原电荷",f("lj"),f("ewlj")],["Ew 电荷",f("ewq"),f("ew")]]);
 $("effect").innerHTML=[["只换电荷","swap_q_original_lj"],["只换 LJ","swap_lj_original_q"],["两项都换","swap_both"],["交互项","interaction"]].map(([k,v])=>"<div><span>"+k+"</span><strong>"+g(v)+"</strong></div>").join("");
}
function plot(id,x,series,opts){
 const el=$(id),w=Math.max(220,Math.floor(el.getBoundingClientRect().width)),h=w<350?234:260;
 const yy=Object.values(series).flat(),left=53,right=w-16,top=15,bot=h-35;
 let low=Math.min(...yy),high=Math.max(...yy);
 if(opts.rdf){low=0;high=Math.max(high,2.75)}
 const margin=Math.max((high-low)*.12,10**(-opts.d)*1.25);
 if(!opts.rdf)low-=margin;
 high+=margin;
 const xx=v=>left+(v-x[0])/(x.at(-1)-x[0])*(right-left);
 const y=v=>bot-(v-low)/(high-low)*(bot-top);
 const line=(a,b,c,d,color,dash="")=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
 const text=(a,b,t,side="middle")=>'<text x="'+a+'" y="'+b+'" text-anchor="'+side+'">'+t+'</text>';
 let svg='<svg width="'+w+'" height="'+h+'" role="img" aria-label="'+opts.title+'"><title>'+opts.title+'</title>';
 for(let k=0;k<=4;k++){
   const v=low+(high-low)*k/4;
   svg+=line(left,y(v),right,y(v),"#e1e9e9")+text(left-7,y(v)+3,fmt(v,opts.d), "end");
 }
 const count=w<340?3:5;
 for(let j=0;j<count;j++){
   const v=x[Math.round(j*(x.length-1)/(count-1))];
   svg+=text(xx(v),bot+17,opts.rdf?fmt(v,2):fmt(v,1));
 }
 svg+=text((left+right)/2,h-1,opts.rdf?"O–O 距离 / Å":"时间 / ps");
 for(const m of Object.keys(series).sort((a,b)=>Number(a===focus())-Number(b===focus()))){
   const values=series[m],on=focus()===m;
   let path=values.map((v,i)=>(i===0?"M":"L")+xx(x[i]).toFixed(2)+","+y(v).toFixed(2)).join("");
   svg+='<path data-m="'+m+'" d="'+path+'" fill="none" stroke="'+col(m)+'" stroke-width="'+(on?2.9:1.7)+'" stroke-linecap="round" opacity="'+(on?1:.76)+'"/>';
   if(!opts.rdf)svg+=values.map((v,i)=>'<circle cx="'+xx(x[i])+'" cy="'+y(v)+'" r="'+(on?3.1:2.4)+'" fill="'+col(m)+'"/>').join("");
 }
 if(opts.rdf){
   const [a,b]=[xx(data.reference.peak_A),y(data.reference.height)];
   svg+=line(a-6,b,a+6,b,"#142f3f")+line(a,b-6,a,b+6,"#142f3f");
 }
 svg+='<line class="pointer" y1="'+top+'" y2="'+bot+'" stroke="#183c45" stroke-dasharray="3 4" opacity="0"/></svg>';
 el.innerHTML=svg;
 const mark=el.querySelector(".pointer"),tip=$("tip");
 el.onpointermove=e=>{
   const a=e.clientX-el.getBoundingClientRect().left;
   const i=x.reduce((best,t,j)=>Math.abs(xx(t)-a)<Math.abs(xx(x[best])-a)?j:best,0);
   mark.setAttribute("x1",xx(x[i]));mark.setAttribute("x2",xx(x[i]));mark.setAttribute("opacity",.5);
   tip.textContent=[fmt(x[i],opts.rdf?2:3)+(opts.rdf?" Å":" ps"),...Object.entries(series).map(([m,v])=>txt(m)+"  "+fmt(v[i],opts.rdf?3:metrics[$("quantity").value][2])+" "+opts.unit)].join("\n");
   tip.hidden=false;
   tip.style.top=Math.max(6,Math.min(e.clientY+12,window.innerHeight-tip.offsetHeight-8))+"px";
   tip.style.left=Math.max(6,Math.min(e.clientX+12,window.innerWidth-tip.offsetWidth-8))+"px";
 };
 el.onpointerleave=()=>{mark.setAttribute("opacity",0);tip.hidden=true};
}
function draw(){
 const q=$("quantity").value,unit=metrics[q][1],modes=$("solo").checked?[focus()]:active();
 const steps=Object.fromEntries(modes.map(m=>[m,keys().map(k=>val(m,seed(),k)[q])]));
 plot("ts",times(),steps,{d:metrics[q][2],unit,title:metrics[q][0]+" "+unit});
 const hi=Number($("radius").value),start=hi<12?110:0;
 const curves=Object.fromEntries(active().map(m=>[m,get(m).rdf.slice(start,hi*50)]));
 const x=curves[focus()].map((_,i)=>(start+i+.5)/50);
 plot("rdf",x,curves,{rdf:true,d:2,unit:"",title:"氧原子径向分布"});
}
function exportData(){
 let rows=[["model","seed","end_ps",...Object.keys(metrics)]];
 for(const m of active())keys().forEach((k,i)=>rows.push([m,seed(),times()[i],...Object.keys(metrics).map(f=>val(m,seed(),k)[f])]));
 const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(",")).join("\r\n")+"\r\n"],{type:"text/csv"}));
 a.download="water-"+period()+"-"+seed()+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
for(const id of ["quantity","swapMetric"])$(id).innerHTML=Object.entries(metrics).map(([k,[t,u]])=>'<option value="'+k+'">'+t+(u?" / "+u:"")+'</option>').join("");
$("periodBox").hidden=!data.sections.short;
$("period").onchange=switchPeriod;
for(const id of ["seed","focus"])$(id).onchange=render;
for(const id of ["quantity","radius","solo"])$(id).onchange=draw;
$("swapMetric").onchange=swap;
$("csv").onclick=exportData;
switchPeriod();
window.addEventListener("resize",draw);
