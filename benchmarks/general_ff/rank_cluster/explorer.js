"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent);
const groups={all:"全部",common:"Cl、S、P 共同域",missing:"Br、I",unseen:"两个单体均未见",Cl:"Cl 组",Br:"Br 组",I:"I 组",P:"P 组",S:"S 组",previous:"早期可运行集",extended:"本次新增",...Object.fromEntries([2,3,4,5,6].map(n=>["diameter"+n,"图直径 "+n]))};
const ranges={all:"全部元素组合",absent:"拟合中缺失",shorter:"短于训练最小值",one_to_three:"仅 1–3 对达到",four_or_more:"至少 4 对达到"};
const names={p0:"电荷 · 极化",p1:"至偶极 · 极化",p2:"至四极 · 极化",s0:"电荷 · 静态",s1:"至偶极 · 静态",s2:"至四极 · 静态",ff:"ByteFF-26",pol:"ByteFF-Pol-25",a0:"电荷",a1:"至偶极",a2:"至四极",b0:"电荷 + 穿透",b1:"至偶极 + 穿透",b2:"至四极 + 穿透",mono:"R1 点电荷",cp:"R1 + 穿透",cloud:"31B + 穿透",ff_q:"ByteFF-26 静电",ELEC:"ByteFF-Pol 静电"};
const modes={
 interaction:{list:["p0","p1","p2","s0","s1","s2","ff","pol"],pair:["p2","p0"],text:"以耦合簇总相互作用能为参考。六种 27A 开关都含电荷穿透、排斥和色散，只有三种含诱导极化。"},
 permanent:{list:["a0","a1","a2","b0","b1","b2"],pair:["b2","b0"],text:"以 SAPT2 静电分量为参考。比较永久电荷、偶极、四极，以及额外开启电荷穿透的三组参数。不含诱导、排斥或色散。"},
 cloud:{list:["mono","cp","cloud","ff_q","ELEC"],pair:["cloud","cp"],text:"同一个 SAPT2 静电分量参考。31B 为独立的静电读出，单独评估有效电荷与穿透修正。这里不使用总相互作用能。"}
};
const quadrants={gain_loss:["总能好转，静电变差","#b95421"],gain_gain:["两项都好转","#047d70"],loss_gain:["总能变差，静电好转","#5771ba"],loss_loss:["两项都变差","#744779"]};
const sym={1:"H",6:"C",7:"N",8:"O",9:"F",15:"P",16:"S",17:"Cl",35:"Br",53:"I"};
const clean=v=>String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt=(n,k=3)=>n==null?"—":n.toFixed(k).replace("-","−");
const signed=(n,k=3)=>(n>0?"+":"")+fmt(n,k);
const keyOf=r=>(r.total_change<0?"gain":"loss")+"_"+(r.permanent_change<0?"gain":"loss");
const size=10;
let mode="interaction",selected="all",quadrant="",id=1325,pg=0,shown=[],subset=[];
function includes(r,k){
 switch(k){
 case "all":return true;
 case "common":return r.pol!==null;
 case "missing":return r.pol===null;
 case "unseen":return !r.seen;
 case "previous":return r.legacy;
 case "extended":return !r.legacy;
 default:return k.startsWith("diameter")?+k.slice(8)===r.diameter:r.label===k;
 }
}
function options(dom,obj,def){
 dom.replaceChildren(...Object.entries(obj).map(([v,t])=>new Option(t,v)));
 dom.value=Object.hasOwn(obj,def)?def:Object.keys(obj)[0];
}
function stats(){return mode==="cloud"?data.cloud[selected]:data.rank[selected][mode];}
function baseline(){
 const key=$("candidate").value,cur=$("baseline").value;
 const keys=Object.keys(stats().paired).filter(v=>v.startsWith(key+"-")).map(v=>v.split("-")[1]);
 options($("baseline"),Object.fromEntries(keys.map(x=>[x,names[x]])),keys.includes(cur)?cur:modes[mode].pair[1]);
 chart();
}
function chart(){
 const ref=$("baseline").value,active=$("candidate").value,block=stats();
 const v=block.paired[active+"-"+ref],score=block.scores;
 const limit=Math.max(...Object.values(score).map(s=>s.mae));
 $("chart").innerHTML='<div class="chartline"><span>方法</span><span class="track"></span><span>MAE</span><span>偏差</span><span>异号数</span></div>'+
 modes[mode].list.filter(k=>score[k]).map(k=>`<div class="chartline"><span>${names[k]}</span><span class="track"><b class="${k===active?"key":k===ref?"ref":""}" style="width:${score[k].mae/limit*100}%"></b></span><b>${fmt(score[k].mae)}</b><span>${signed(score[k].bias)}</span><span>${score[k].wrong}</span></div>`).join("");
 const [lo,hi]=v.fragments;
 $("compare").className="estimate"+(hi<0?"":" neutral");
 $("compare").innerHTML=`<strong>${names[active]} 相对 ${names[ref]}，MAE ${v.delta<0?"下降":"上升"} ${fmt(Math.abs(v.delta))}</strong><br>配对变化 ${signed(v.delta)}，按片段重采样的 95% 区间 [${signed(lo)}, ${signed(hi)}]。${v.improved} 对改善，${v.worse} 对退步。${lo<=0&&hi>=0?"区间跨零，差异方向仍不确定。":""}`;
}
function refresh(resetCandidate=true){
 const source=mode==="cloud"?data.cloud:data.rank;
 const current=$("candidate").value;
 options($("set"),Object.fromEntries(Object.keys(groups).filter(k=>source[k]).map(k=>[k,groups[k]+" · "+source[k].n+" 对"])),selected);
 selected=$("set").value;
 subset=data.rows.filter(r=>includes(r,selected));
 if(source[selected].n!==subset.length)throw Error("Mismatched group");
 document.querySelectorAll("#mode button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===mode)));
 $("note").textContent=modes[mode].text;
 const keys=[...new Set(Object.keys(stats().paired).map(k=>k.split("-")[0]))];
 options($("candidate"),Object.fromEntries(keys.map(k=>[k,names[k]])),resetCandidate?modes[mode].pair[0]:current);
 if(resetCandidate)$("baseline").replaceChildren();
 baseline();quadrant="";scatter();filter();
}
function scatter(){
 const sx=d=>Math.sign(d)*Math.log1p(Math.abs(d));
 const span=Math.max(1,...subset.flatMap(r=>[Math.abs(r.total_change),Math.abs(r.permanent_change)]));
 const scale=140/sx(span);
 const x=d=>240+sx(d)*scale, y=d=>177-sx(d)*scale;
 const ticks=[-10,-3,-1,0,1,3,10].filter(v=>Math.abs(v)<=span);
 const axis=ticks.map(v=>`<path stroke="#dce7e4" stroke-width="1" d="M${x(v)} 31 V323 M90 ${y(v)} H390"/><text x="${x(v)}" y="343">${v}</text><text x="68" y="${y(v)+5}">${v}</text>`).join("");
 const dots=subset.map(r=>`<circle cx="${x(r.total_change)}" cy="${y(r.permanent_change)}" r="4" fill="${quadrants[keyOf(r)][1]}"><title>#${r.number} · 总能 ${signed(r.total_change)} · 静电 ${signed(r.permanent_change)}</title></circle>`).join("");
 $("scatter").innerHTML=`<svg viewBox="0 0 460 376" role="img" aria-label="按分子对比较总能与静电绝对误差变化。右侧列出四个象限的确切计数。"><g fill="#4a6268" font-size="14" text-anchor="middle"><text x="240" y="18">永久静电误差变化</text><text x="240" y="369">总能误差变化</text>${axis}<path stroke="#597176" d="M240 31 V323 M90 177 H390"/>${dots}</g></svg>`;
 $("counts").replaceChildren();
 for(const [k,[desc,color]] of Object.entries(quadrants)){
  const n=subset.filter(r=>keyOf(r)===k).length;
  const b=document.createElement("button");
  b.innerHTML=`<span><span class="dot" style="background:${color}"></span>${desc}</span><b>${n}</b>`;
  b.setAttribute("aria-pressed",String(quadrant===k));
  b.onclick=()=>{quadrant=quadrant===k?"":k;scatter();filter();};
  $("counts").append(b);
 }
}
function detail(){
 const r=shown.find(t=>t.number===id);
 $("picked").hidden=!r;
 if(!r)return;
 const cols=(name,keys)=>`<tr><td>${name}</td>${keys.map(k=>"<td>"+fmt(r[k])+"</td>").join("")}</tr>`;
 const grouping=r.element_reach+" / "+r.element_pairs;
 $("picked").innerHTML=`<h3>#${r.number} &nbsp; ${clean(r.donor)} · ${clean(r.acceptor)}</h3>
 <p>${sym[r.left_z]} #${r.left_map} 与 ${sym[r.right_z]} #${r.right_map} 相距 <b>${fmt(r.nearest,4)} Å</b>。${ranges[r.element_region]}。同元素组合达到这一距离的拟合分子对有 ${grouping}。按位点类别则为 ${r.class_reach} / ${r.class_pairs}。</p>
 <p><b>总能参考 ${fmt(r.total)}</b> &nbsp;·&nbsp; ByteFF-26 ${fmt(r.ff)} &nbsp;·&nbsp; ByteFF-Pol-25 ${fmt(r.pol)}<br><b>静电参考 ${fmt(r.coulomb)}</b> &nbsp;·&nbsp; 31B ${fmt(r.cloud)} </p>
 <table><thead><tr><th>27A</th><th>电荷</th><th>至偶极</th><th>至四极</th></tr></thead><tbody>
 ${cols("永久 + 穿透",["b0","b1","b2"])}${cols("诱导分量",["p0_pol","p1_pol","p2_pol"])}${cols("静态总能",["s0","s1","s2"])}${cols("极化总能",["p0","p1","p2"])}</tbody></table>
 <p class="small">电荷阶 → 四极阶，极化总能的绝对误差变化为 ${signed(r.total_change)}，永久静电为 ${signed(r.permanent_change)}。总能另含短程排斥和色散。</p>`;
}
function filter(){
 const q=$("query").value.toLowerCase().trim().replace(/^#/,"");
 const region=$("range").value;
 const cmp={worst:(a,b)=>Math.abs(b.p2-b.total)-Math.abs(a.p2-a.total),gain:(a,b)=>a.total_change-b.total_change,loss:(a,b)=>b.total_change-a.total_change,index:(a,b)=>a.number-b.number};
 shown=subset.filter(r=>(!quadrant||quadrant===keyOf(r))&&(region==="all"||r.element_region===region)&&(!q||(/^\d+$/.test(q)?String(r.number)===q:(r.donor+" "+r.acceptor).toLowerCase().includes(q)))).sort(cmp[$("order").value]);
 pg=0;
 $("matches").textContent=shown.length+" 对"+(quadrant?" · "+quadrants[quadrant][0]:"");
 $("download").disabled=!shown.length;
 draw(true);
}
function draw(first){
 const rows=shown.slice(pg*size,pg*size+size);
 if(first)id=rows[0]?.number;
 $("rows").innerHTML='<div><span>编号与分子对</span><span>距离 Å</span><span>参考</span><span>极化总能</span><span>误差变化</span></div>';
 for(const r of rows){
  const b=document.createElement("button");
  b.setAttribute("aria-pressed",String(id===r.number));
  b.innerHTML=`<span>#${r.number}<small>${clean(r.donor)} · ${clean(r.acceptor)}</small></span><span>${fmt(r.nearest,2)}</span><span>${fmt(r.total,2)}</span><span>${fmt(r.p2,2)}</span><span>${signed(r.total_change,2)}</span>`;
  b.onclick=()=>{id=r.number;draw(false);};
  $("rows").append(b);
 }
 $("prev").disabled=pg===0;
 $("next").disabled=(pg+1)*size>=shown.length;
 $("position").textContent=shown.length?(pg+1)+" / "+Math.ceil(shown.length/size):"无匹配记录";
 detail();
}
$("download").onclick=()=>{
 if(!shown.length)return;
 const cols=Object.keys(shown[0]);
 const esc=v=>v==null?"":'"'+String(v).replaceAll('"','""')+'"';
 const content=[cols.join(","),...shown.map(r=>cols.map(k=>esc(r[k])).join(","))].join("\r\n")+"\r\n";
 const url=URL.createObjectURL(new Blob([content],{type:"text/csv;charset=utf-8"}));
 const a=document.createElement("a");a.href=url;a.download="contacts-"+selected+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
};
function clearFilters(){
 $("query").value="";$("range").value="all";$("order").value="worst";quadrant="";
}
$("reset").onclick=()=>{selected="all";clearFilters();refresh();};
$("next").onclick=()=>{pg++;draw(true);};
$("prev").onclick=()=>{pg--;draw(true);};
$("query").oninput=filter;
$("range").onchange=filter;
$("order").onchange=filter;
$("set").onchange=()=>{selected=$("set").value;clearFilters();refresh(false);};
$("candidate").onchange=baseline;
$("baseline").onchange=chart;
$("mode").onclick=e=>{const m=e.target.dataset.mode;if(m){mode=m;clearFilters();refresh();}};
options($("range"),ranges,"all");
refresh();
