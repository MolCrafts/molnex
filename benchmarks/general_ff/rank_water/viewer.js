"use strict";
const $=id=>document.getElementById(id),D=JSON.parse($("data").textContent);
const entries=Object.entries(D.models),colors=["#006d77","#b35024"];
const metric=()=>D.metrics[$("metric").value],key=()=>$("seed").value;
const select=(id,list,value)=>{const el=$(id);for(const [k,name] of list)el.add(new Option(name,k));el.value=value;};
const modelOpts=entries.map(([k,v])=>[k,v.name]);
select("left", modelOpts, modelOpts[0][0]);
select("right",modelOpts,modelOpts[1][0]);
select("seed",[["all","三条合并"],...D.seeds.map(s=>[s,s])],"all");
select("metric",Object.entries(D.metrics).map(([k,v])=>[k,v[0]]),"pressure_atm");
const sample=m=>D.models[m].samples[key()],fmt=(x,n=2)=>x==null?"—":new Intl.NumberFormat("en-US",{minimumFractionDigits:n, maximumFractionDigits:n}).format(Math.abs(x)<0.5*10**(-n)?0:x);
const sign=(x,n=2)=>(x>=.5*10**(-n)?"+":"")+fmt(x,n);
const line=(x,y,x2,y2,attr="")=>`<line x1="${x}" x2="${x2}" y1="${y}" y2="${y2}" ${attr}/>`;
const text=(x,y,t,a="middle",att="")=>`<text x="${x}" y="${y}" text-anchor="${a}" ${att}>${t}</text>`;
const title=(t,s)=>`<g><title>${t}</title>${s}</g>`;
const mark=(j,x,y,r=4)=>j===0?`<circle cx="${x}" cy="${y}" r="${r}" fill="${colors[j]}" stroke="white" stroke-width="1.2"/>`:
 `<rect x="${x-r}" y="${y-r}" width="${2*r}" height="${2*r}" transform="rotate(45 ${x} ${y})" fill="${colors[j]}" stroke="white" stroke-width="1.2"/>`;
const poly=(pairs,j)=>`<polyline stroke="${colors[j]}" opacity=".97" stroke-width="2.5" stroke-linejoin="round" fill="none" points="${pairs.map(([x,y])=>x.toFixed(3)+","+y.toFixed(3)).join(" ")}"/>`;
const indexes=n=>Array.from({length:n},(_,i)=>i);
const selected=()=>[$("left").value,$("right").value];
const makeTable=(id,rows)=>$(id).querySelector("tbody").innerHTML=rows.map(([kind,...cells])=>`<tr ${kind==="ref"?'class="ref"':`data-color="${kind}"`}>${cells.map(t=>`<td>${t}</td>`).join("")}</tr>`).join("");
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const sd=x=>Math.sqrt(x.reduce((a,b)=>a+(b-mean(x))**2,0)/(x.length-1));
let near=true,term="pressure";
function domain(a,b) {
  const step=(b-a)/4||Math.abs(b||1)*.025;
  const power=10**Math.floor(Math.log10(step)),unit=[1,2,2.5,5,10].find(n=>n*power>=step)*power;
  const lo=Math.floor(a/unit),hi=Math.ceil(b/unit);
  return indexes(Math.max(hi-lo,1)+1).map(i=>(lo+i)*unit);
}
function axes(ticks,n,xTicks,x,ref,name) {
  const y=v=>219-201*(v-ticks[0])/(ticks.at(-1)-ticks[0]);
  let s="";
  for(const t of ticks){s+=line(72,y(t),508,y(t),'class="gridline"')+text(64,y(t)+4,fmt(t,n),"end");}
  for(const [v,t] of xTicks) s+=text(x(v),239,t);
  s+=text(291,262,name);
  if(ref!=null)s+=line(72,y(ref),508,y(ref),'class="refline"');
  return [y,s];
}
function drawTrend(){
  const m=$("metric").value,[name,u,n]=metric(),sel=selected(),idx=Number($("segment").value)-1;
  const rows=sel.map(k=>sample(k).stats[m].slice(3));
  const ref=D.refs[m],all=rows.flat().concat(ref==null?[]:[ref]),x=i=>81+60*i;
  const ticks=domain(Math.min(...all),Math.max(...all)),dec=Math.min(5,Math.max(0,Math.ceil(-Math.log10(ticks[1]-ticks[0])))+(Number.isInteger((ticks[1]-ticks[0])*10**Math.max(0,Math.ceil(-Math.log10(ticks[1]-ticks[0]))))?0:1));
  let [y,s]=axes(ticks,dec,indexes(8).map(i=>[i,1+i]),x,ref,"区块序号");
  s+=line(x(idx),16,x(idx),219,'stroke="#779592" stroke-dasharray="3 4"');
  rows.forEach((r,j)=>{
     s+=poly(r.map((v,i)=>[x(i),y(v)]),j);
     r.forEach((v,i)=>{s+=title(D.models[sel[j]].name+"　"+fmt(v,n)+" "+u,mark(j,x(i),y(v),idx===i?6:3.8));});
  });
  $("trajectory").innerHTML=s;
  $("readout").innerHTML=`<b class="a">${fmt(rows[0][idx],n)}</b>　<b class="b">${fmt(rows[1][idx],n)}</b>　${u}`;
  $("mTitle").textContent=name+(u?" / "+u:"");
  $("window").textContent=`第 ${idx+1} 区块　${fmt(D.start+idx*D.block,3)}–${fmt(D.start+(idx+1)*D.block,3)} ps，主模型减对照为 ${sign(rows[0][idx]-rows[1][idx],n)} ${u}。`+(ref==null?"":`虚线为参考值 ${fmt(ref,m==="pressure_atm"?3:n)}。`);
}
function drawRDF(){
  const r=$("radius"),min=near?100:0,max=near?299:D.radial.length-1;
  r.min=min;r.max=max;
  const i0=Number(r.value),x=d=>72+(d-(near?2:0))*436/(near?4:12),sel=selected(),curves=sel.map(m=>sample(m).rdf);
  const gmax=Math.max(D.refs.height,...curves.flat()),ticks=domain(0,gmax+.1);
  let [y,s]=axes(ticks,1,(near?[2,3,4,5,6]:[0,2,4,6,8,10,12]).map(j=>[j,j]),x,1,"O–O 距离 / Å");
  s+=line(x(3.3),17,x(3.3),219,'stroke="#9faaa8" stroke-dasharray="4 3"')+line(x(D.radial[i0]),17,x(D.radial[i0]),219,'stroke="#537890"');
  curves.forEach((v,j)=>{s+=poly(indexes(max-min+1).map(i=>[x(D.radial[min+i]),y(v[min+i])]),j);});
  s+=title("参考峰 2.80 Å，峰高 2.57",`<circle cx="${x(D.refs.peak_A)}" cy="${y(D.refs.height)}" fill="white" stroke="#333e56" stroke-width="2" r="5"/>`);
  curves.forEach((v,j)=>{s+=mark(j,x(D.radial[i0]),y(v[i0]),4.5);});
  $("rdf").innerHTML=s;
  $("counts").innerHTML=`${fmt(D.radial[i0])} Å　<b class="a">${fmt(curves[0][i0],3)}</b>　<b class="b">${fmt(curves[1][i0],3)}</b>`;
}
function drawCompare(){
  const [a,b]=selected(),keys=Object.keys(D.metrics).slice(0,6);
  $("groupTitle").textContent=key()==="all"?"三条轨迹合并":"初速度种子 "+key();
  const cards=keys.slice(0,4).map(k=>{
     const [name,u,n]=D.metrics[k],v=sample(a).stats[k][0],w=sample(b).stats[k][0];
     return `<div class="card"><span>${name} ${u?"/ "+u:""}</span><strong class="a">${fmt(v,n)}</strong><em>对照 <b class="b">${fmt(w,n)}</b></em><em>差值 ${sign(v-w,n)}</em></div>`;
  });
  $("cards").innerHTML=cards.join("");
  const rows=entries.map(([m,doc])=>[m===a?"a":m===b?"b":"",doc.name,...keys.map((k,j)=>{
    let n=D.metrics[k][2],v=fmt(sample(m).stats[k][0],n);
    if(j<=1&&key()==="all")v+=" ± "+fmt(sd(D.seeds.map(s=>doc.samples[s].stats[k][0])),n);
    return v;
  })]);
  rows.push(["ref","文献参考",...keys.map(k=>fmt(D.refs[k],k==="pressure_atm"?3:D.metrics[k][2]))]);
  makeTable("compare",rows);
}
function drawTerms(){
  if(!D.results[term]){$("terms").hidden=true;return;}
  const q=D.results[term],report=key()==="all"?q.combined:q.seeds[key()],v=report.contributions;
  const pressure=term==="pressure",u=pressure?"atm":"kcal/mol",n=pressure?1:4;
  const items=[["field","互诱导"],["table","短程表"],["structure","取样结构"]];
  if(pressure)items.push(["kinetic","质心动能"]);
  const max=Math.max(...items.map(([k])=>Math.abs(v[k])))||1;
  let html=line(293,18,293,210,'stroke="#94a5ae" stroke-width="1.4"');
  items.forEach(([k,name],i)=>{
    const y=42+i*(pressure?47:67),w=128*v[k]/max,clr=w>0?"#b35024":"#006d77";
    html+=text(8,y+5,name,"start",'class="point"');
    html+=`<rect x="${Math.min(293,293+w)}" y="${y-12}" width="${Math.abs(w)}" height="24" fill="${clr}" rx="3"/>`;
    html+=text(293+w+Math.sign(w||1)*6,y+5,sign(v[k],n),w<0?"end":"start",'class="point"');
  });
  html+=text(293,231,"0　/　"+u);
  $("parts").innerHTML=html;
  $("unit").textContent="P2 − S2 / "+u;
  const rows=[["replayed","单帧重算合计"],["observed","原轨迹同帧"],["window","整窗均值之差"],["sampling_error","原轨迹同帧减整窗"]];
  makeTable("sum",rows.map(([k,name])=>[k==="window"?"a":"",name,sign(v[k],n)]));
  $("effect").textContent=`整窗差值为 ${sign(v.window,n)} ${u}。分解与单帧重算的闭合残差为 ${Math.abs(v.closure_error).toExponential(1)} ${u}。该分解只解释已取样构型。`;
  makeTable("swaps",[["field","加互诱导 PS − SS"],["table","换短程表 SP − SS"],["permanent_dipole_static","静态场加偶极"],["quadrupole_static","静态场加四极"],["dipole_mutual","互诱导下加永久偶极"],["quadrupole_mutual","互诱导下加永久四极"]].map(([k,name])=>["",name,...["S","P"].map(m=>sign(report.by_ensemble[m][k],n))]));
}
function setToggle(a,b,value){
   $(a).setAttribute("aria-pressed",String(value));$(b).setAttribute("aria-pressed",String(!value));
}
function draw(){
  const legend=selected().map((k,j)=>`<span class="tag ${j?"b":"a"}"><i class="dot ${j?"diamond":""}"></i>${D.models[k].name}</span>`).join("");
  $("glegend").innerHTML=$("legend").innerHTML=legend;
  drawCompare();drawTrend();drawRDF();drawTerms();
}
for(const id of ["seed","metric","left","right"])$(id).addEventListener("change",()=>{
  if($("left").value===$("right").value)$(id==="left"?"right":"left").value=modelOpts.find(([m])=>m!==$(id).value)[0];
  draw();
});
$("segment").oninput=drawTrend;$("radius").oninput=drawRDF;
for(const id of ["near","wide"])$(id).onclick=()=>{near=id==="near";setToggle("near","wide",near);drawRDF();};
for(const id of ["pressure","energy"])$(id).onclick=()=>{term=id;setToggle("pressure","energy",term==="pressure");drawTerms();};
makeTable("timing",["S","P"].filter(m=>m in D.models).map(m=>["",D.models[m].name,...D.seeds.map(k=>fmt(D.speed[m+"-"+k],2))]));
if(D.worst.rescore){
 const [e,p,f]=D.worst.rescore;
 $("recheck").textContent=`384 次静态计算中，原模型对 48 帧的回算与原轨迹最大偏差为每分子势能 ${e.toExponential(2)} kcal/mol、构型压力 ${p.toExponential(2)} atm、原子力分量 ${f.toExponential(2)} kcal/(mol·Å)。P2 的 137 与 1137 号首次运行分别中断、退出异常。这里只统计从头重放、输出重叠区一致且正常退出的结果。2137 号在第 33,024 步后调整进程绑定，并独立复核了下一帧。`;
}
draw();
