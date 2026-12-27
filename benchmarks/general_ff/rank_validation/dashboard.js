"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const data=JSON.parse($("dataset").textContent);
  const names=data.names, target="p60r2", reference="p30r0";
  const refs=[reference,"p30r2","s60r2","pol","ff"];
  const units=["kcal/mol","kcal/(mol·Å)"], title=["相互作用能","片段合力"];
  let component=1, log=true;
  const options=(id,obj)=>{
    for (const [value,label] of Object.entries(obj)) $(id).add(new Option(label,value));
    $(id).onchange=render;
  };
  options("group",data.groups);options("layer",data.layers);
  options("base",Object.fromEntries(refs.map(k=>[k,names[k]])));
  const num=x=>Math.abs(x)>=100?x.toFixed(2):x.toFixed(4);
  const sign=x=>(x>0?"+":"")+num(x).replace("-","−");
  const pct=x=>(100*x).toFixed(1)+"%";
  const cls=x=>x<0?"minus":(x>0?"plus":"");
  const interval=(band,i)=>"["+sign(band.lower[i])+", "+sign(band.upper[i])+"]";
  function el(tag,txt,css){
    const q=document.createElement(tag);
    if(txt!==null)q.textContent=String(txt);
    if(css)q.className=css;
    return q;
  }
  function table(id,head,rows){
    const h=el("thead",null),top=el("tr",null),b=el("tbody",null);
    for(const label of head)top.append(el("th",label));
    h.append(top);
    for (const items of rows){
      const row=el("tr",null);
      for (const value of items){
        let c=el("td",null);
        if(value instanceof Node)c.append(value);else c.textContent=String(value);
        row.append(c);
      }
      b.append(row);
    }
    $(id).replaceChildren(h,b);
  }
  function choose(id,active){$(id).setAttribute("aria-pressed",String(active));}
  function render(){
    const group=$("group").value,layer=$("layer").value,base=$("base").value;
    const cells=data.tables[group],t=cells[layer],key=target+"-"+base,c=t.contrasts[key];
    const m=component;
    $("total").textContent=t.pairs+" 对分子 · "+t.unique+" 个单体 · "+t.frames+" 帧　｜　差值小于零表示 60A P2 误差较小";
    $("cards").replaceChildren();
    for(let j=0;j<2;j++){
      const a=t.metrics[target].mean[j],b=t.metrics[base].mean[j],d=c.mean[j];
      const box=el("section",null,"card");
      box.append(el("div",title[j]+"平均误差变化　"+units[j],"hint"),
                 el("div",sign(d),"delta "+cls(d)),
                 el("p","60A P2　"+num(a)+"　/　"+names[base]+"　"+num(b),"pair"),
                 el("div","分子对 95%　"+interval(c.pairs,j),"interval"));
      if(c.endpoints)box.append(el("div","按单体 95%　"+interval(c.endpoints,j),"interval"));
      box.append(el("p","60A P2 误差较小的分子对占 "+pct(c.better[j]),"subtle"));
      $("cards").append(box);
    }
    choose("energy",m===0);choose("force",m===1);choose("lin",!log);choose("log",log);
    const order=Object.keys(names).map(k=>[k,t.metrics[k].mean[m]]).sort((a,b)=>a[1]-b[1]);
    const max=order.at(-1)[1],min=order[0][1],low=10**Math.floor(Math.log10(Math.max(1.e-12,min))-.1);
    $("units").textContent=title[m]+" · "+units[m]+"　｜　由小到大";
    $("scale").textContent=log?"对数轴从 "+low+" 开始":"线性轴从零开始";
    $("chart").replaceChildren();
    for(const [k,v] of order){
      const r=el("div",null,"row "+(k===target?"new":k===base?"old":""));
      const track=el("div",null,"track"), bar=el("div",null,"bar");
      const ratio=log?(Math.log(Math.max(low,v)/low)/Math.log(Math.max(low*1.01,max)/low)):v/Math.max(1.e-12,max);
      bar.style.width=pct(Math.min(1,Math.max(0,ratio)));
      track.append(bar);
      r.setAttribute("role","listitem");r.dataset.model=k;
      r.append(el("span",names[k],"name"),track,el("span",num(v),"num"));
      $("chart").append(r);
    }
    $("layersTitle").textContent="各距离层的"+title[m]+"误差";
    table("distance",["距离","60A P2",names[base],"差值"],
      Object.keys(data.layers).map(l=>{
        const z=cells[l],d=z.contrasts[key].mean[m];
        return [el("span",data.layers[l],l===layer?"bold":""),num(z.metrics[target].mean[m]),num(z.metrics[base].mean[m]),el("span",sign(d),cls(d))];
      }));
    const primary=data.tables.all.all.contrasts[target+"-"+reference];
    const ok=data.preferred;
    const usingMain=base===reference&&layer==="all"&&group==="all";
    $("note").className=ok?"":"neutral";
    $("note").textContent=data.fixture?"模拟数据，仅供界面测试。":
      ((ok?"主比较通过。两项误差在两种重采样下的区间都小于零。":"主比较未通过。能量与合力未同时满足两种区间上界均小于零的条件。")+
       (usingMain?"主比较限本组气相刚体。":"判据始终针对全组 60A P2 与 30A P0，当前选择只用于诊断。"));
    if(ok!==(primary.pairs.both&&primary.endpoints.both))throw Error("判定与区间不一致");
    const slot=["near","mid","far"].indexOf(layer);
    const ids=slot<0?[0,1,2]:[slot];
    const sample=data.frames.map((f,i)=>[f,i]).filter(([f])=>group==="all"||group==="seen_"+f.seen||group==="species_"+f.category);
    if(sample.length!==t.pairs)throw Error("分组数量有误");
    const points=sample.map(([r,i])=>{
      const loss=k=>ids.reduce((s,j)=>s+r.errors[k][j][m],0)/ids.length;
      const a=loss(target),b=loss(base);
      return {r,i,a,b,d:a-b};
    }).sort((a,b)=>Math.abs(b.d)-Math.abs(a.d));
    $("inspect").textContent="按两模型"+title[m]+"误差之差的绝对值排序，显示前 8 对。"+units[m]+"。距离为所选构型中最短跨分子原子距离，单位 Å。";
    table("pairs",["编号","分子 A · SMILES","分子 B · SMILES","已见端","最短距离","60A P2",names[base],"差值"],
      points.slice(0,8).map(({r,i,a,b,d})=>[el("span",String(i+1).padStart(3,"0")),el("code",r.a,"mol"),el("code",r.b,"mol"),r.seen,
       Math.min(...ids.map(k=>r.nearest[k])).toFixed(3),num(a),num(b),el("span",sign(d),cls(d))]));
  }
  $("energy").onclick=()=>{component=0;render();};$("force").onclick=()=>{component=1;render();};
  $("lin").onclick=()=>{log=false;render();};$("log").onclick=()=>{log=true;render();};
  $("reset").onclick=()=>{$("group").value="all";$("layer").value="all";$("base").value=reference;component=1;log=true;render();};
  if(data.fixture)$("badge").textContent="合成数据 · 测试";
  render();
})();
