"use strict";
(() => {
  const el=id=>document.getElementById(id);
  const data=JSON.parse(el("data").textContent);
  const {studies,names,parts}=data;
  const uniq=values=>[...new Set(values)];
  const fmt=(v,p=4)=>v.toLocaleString("en-US",{minimumFractionDigits:p,maximumFractionDigits:p});
  const sign=(v,p=4)=>(v>0?"+":v<0?"−":"")+fmt(Math.abs(v),p);
  const field=(tag,txt,cls="")=>{
    const child=document.createElement(tag);
    child.className=cls;
    child.textContent=txt;
    return child;
  };
  function options(id,values,current,title=x=>x){
    const select=el(id);
    select.replaceChildren(...values.map(v=>new Option(title(v),v)));
    if(values.includes(current))select.value=current;
  }
  const keyNames=["MAE","RMSE"];
  let group=studies[0].group, active=studies[0], metric=0;
  const colors=["var(--teal)","var(--blue)","#92a5a9"];
  function describe(){
    const tri=active.group==="三体";
    el("tag").textContent=active.role;
    el("count").textContent=fmt(active.n,0)+(tri?" 个三聚体":" 对分子")+" · "+fmt(active.frames,0)+" 个构型";
    el("metric").textContent=(tri?"三聚体等权":"分子对等权")+" · "+keyNames[metric]+" · "+active.unit;
    el("yname").textContent=keyNames[metric]+" 越小越好";
    el("interpret").textContent=active.note;
  }
  function graph(){
    const scores=Object.entries(active.models).map(([key,values])=>[key,values[metric]]).sort((a,b)=>a[1]-b[1]);
    const low=scores[0][1],high=scores.at(-1)[1];
    const useLog=el("log").checked&&low>0;
    const ends=useLog?[Math.floor(Math.log10(low)),Math.ceil(Math.log10(high))]:[0,high];
    const [start,end]=ends;
    const bars=el("bars");
    bars.replaceChildren();
    for(const [key,value] of scores){
      const chosen=key===el("a").value?0:key===el("b").value?1:2;
      const row=field("div","","row"+(chosen===2?"":" marked"));
      row.style.setProperty("--col",colors[chosen]);
      const rail=field("div","","rail"),stem=field("i","","stem");
      const pos=((useLog?Math.log10(value):value)-start)/(end-start);
      stem.style.width=(100*pos)+"%";
      rail.append(stem);
      row.append(field("span",names[key]),rail,field("b",fmt(value)));
      bars.append(row);
    }
    const axis=field("div","");
    const ticks=useLog?Array.from({length:end-start+1},(_,i)=>10**(start+i)):[0,high/2,high];
    ticks.forEach((n,i)=>axis.append(field("span",i>0&&i<ticks.length-1&&matchMedia("(max-width:500px)").matches?"":String(+n.toPrecision(3)))));
    el("axis").replaceChildren(axis);
  }
  function contrast(){
    const a=el("a").value,b=el("b").value;
    const x=active.models[a][metric],y=active.models[b][metric],delta=x-y;
    el("diff").textContent=sign(delta);
    el("unit").textContent=active.unit;
    el("summary").textContent="A − B"+(delta===0?" 为零。":(delta>0?" 为正，A 误差更高":" 为负，A 误差更低")+(y>0?" "+fmt(Math.abs(delta/y)*100,1)+"%":"")+"。");
    const pair=active.intervals.find(d=>d.a===a&&d.b===b||d.a===b&&d.b===a);
    const box=el("ci");
    box.replaceChildren();
    if(!pair){box.textContent="这组对比只列点估计。现有汇总中没有对应的配对区间。";return;}
    box.append(field("b","差值的 95% 配对区间"));
    let crosses=false;
    for(const [label,values] of Object.entries(pair.ci)){
      const [lo,hi]=pair.a===a?values[metric]:values[metric].map(x=>-x).reverse();
      crosses||=lo<=0&&hi>=0;
      const p=field("p","");
      p.append(field("span",label+"重采样"),field("span","["+sign(lo)+", "+sign(hi)+"]"));
      box.append(p);
    }
    box.append(field("small",crosses?"至少一个区间包含零，差异方向仍有不确定性。":"当前指标的区间均不含零。详见下方统计口径。"));
  }
  function redraw(){
    describe();graph();contrast();
    document.querySelectorAll("[data-m]").forEach(button=>button.setAttribute("aria-pressed",String(+button.dataset.m===metric)));
  }
  function choose(){
    active=studies.find(s=>s.group===group&&s.title===el("bench").value&&s.scope===el("scope").value);
    const keys=Object.keys(active.models);
    ["a","b"].forEach((id,i)=>options(id,keys,active.default[i],k=>names[k]));
    const values=Object.values(active.models).map(v=>v[metric]);
    const low=Math.min(...values),high=Math.max(...values);
    el("log").disabled=low===0;
    el("log").checked=low>0&&high/low>15;
    redraw();
  }
  function scopes(scope){
    options("scope",studies.filter(s=>s.group===group&&s.title===el("bench").value).map(s=>s.scope),scope);
    choose();
  }
  function tabs(label,bench,scope){
    group=label;
    el("tab").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.textContent===group)));
    options("bench",uniq(studies.filter(s=>s.group===group).map(s=>s.title)),bench);
    scopes(scope);
  }
  uniq(studies.map(s=>s.group)).forEach(label=>{
    const button=field("button",label);
    button.onclick=()=>tabs(label,el("bench").value,el("scope").value);
    el("tab").append(button);
  });
  el("bench").onchange=()=>scopes();
  el("scope").onchange=choose;
  for(const [id,other] of [["a","b"],["b","a"]]){
    el(id).onchange=()=>{
      if(el(other).value===el(id).value)el(other).value=Object.keys(active.models).find(k=>k!==el(id).value);
      redraw();
    };
  }
  el("log").onchange=graph;
  document.querySelectorAll("[data-m]").forEach(b=>b.onclick=()=>{metric=+b.dataset.m;redraw();});
  el("jump").onclick=()=>{
    metric=0;
    tabs("二体总能","公开验证组","10 < E ≤ 100");
    el("tab").scrollIntoView({block:"start"});
  };
  const max=Math.max(...parts.map(p=>Math.abs(p.value)));
  for(const p of parts){
    const row=field("div","","part"),scale=field("div","","scale");
    const bar=field("i","");
    bar.style.width=(Math.abs(p.value)/max*48)+"%";
    bar.style[p.value<0?"right":"left"]="50%";
    bar.style.background=p.value<0?"var(--teal)":"var(--red)";
    scale.append(bar);
    row.append(field("span",p.name),field("span",fmt(p.n,0)),scale,field("b",sign(p.value,5)));
    el("parts").append(row);
  }
  el("total").textContent=sign(parts.reduce((s,p)=>s+p.value,0),5);
  function save(filename,text,type){
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([text],{type:type+";charset=utf-8"}));
    a.download=filename;
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  el("download").onclick=()=>save("general-ff-comparison.json",JSON.stringify(data,null,2),"application/json");
  el("save").onclick=()=>{
    const head=["目标","面板","范围","用途","体系数","构型数","单位","模型","MAE","RMSE"];
    const rows=Object.entries(active.models).map(([k,vals])=>[active.group,active.title,active.scope,active.role,active.n,active.frames,active.unit,names[k],...vals]);
    const line=row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",");
    save("comparison-"+studies.indexOf(active)+".csv","\ufeff"+[head,...rows].map(line).join("\r\n")+"\r\n","text/csv");
  };
  matchMedia("(max-width:500px)").addEventListener("change",graph);
  tabs(group);
})();
