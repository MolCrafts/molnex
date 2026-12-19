"use strict";
const id = key => document.getElementById(key);
const db = JSON.parse(id("data").textContent);
const {panels, names} = db;
const num = (v, sign = false) => (v < 0 ? "−" : sign && v > 0 ? "+" : "") + Math.abs(v).toFixed(4);
const value = v => Math.abs(v) >= 1000 ? v.toLocaleString("en-US", {maximumFractionDigits: 1}) : num(v);
const pretty = n => n.toLocaleString("en-US");
const pair = key => key.split("-").map(k=>names[k]).join(" − ");
const tone = x => x > 0 ? "up" : x < 0 ? "down" : "";
const node = (tag, text, css = "") => {
  const el = document.createElement(tag);
  if (text !== null) el.textContent = text;
  if (css) el.className = css;
  return el;
};
const options = (el, rows, key) => {
  el.replaceChildren(...rows.map(([k, t]) => new Option(t, k)));
  el.value = key;
  if (el.selectedIndex < 0) throw Error("Unknown selection");
};
const select = id("panel"), group = id("group"), comparison = id("comparison");
const highlight = [
  ["fig","common","p60r2-pol","FIG · 总能","对照 ByteFF-Pol-25"],
  ["energy","all_all","p60r2-pol","独立对 · 总能","对照 ByteFF-Pol-25"],
  ["atlas","common","p60r2-p30r2","NCIAtlas · 共同组","对照 30A P2"],
  ["heavy","excluded","p60r2-p30r2","Br / I · 缺失组","对照 30A P2"]
];
function quickLinks() {
  highlight.forEach(([p,g,c,title,sub])=>{
    const v = panels[p].groups[g].contrasts[c].d;
    const b = node("button",null,"quick");
    b.type = "button";
    b.append(node("span",title),node("span",num(v,true),tone(v)),node("span","60A P2　"+sub));
    b.onclick = () => setPanel(p,g,c);
    id("shortcuts").append(b);
  });
}
function setPanel(p, g=null, c=null) {
  const d = panels[p];
  select.value = p;
  const order = ["common","primary","excluded","all","original","all_all","all_near","all_mid","all_far"];
  const rank = k => order.indexOf(k)<0 ? 100 : order.indexOf(k);
  const list = Object.entries(d.groups).sort(([a],[b])=>rank(a)-rank(b));
  options(group,list.map(([k,x])=>[k,x.name]),g || d.first);
  setGroup(c);
}
function setGroup(c) {
  const r = panels[select.value].groups[group.value];
  options(comparison,Object.keys(r.contrasts).map(k=>[k,pair(k)]),
    Object.hasOwn(r.contrasts,c) ? c : r.default);
  render();
}
function uncertainty(q, trimer) {
  const groups = Object.entries(q.ci);
  const axis = Math.max(1e-10,Math.abs(q.d),...groups.flatMap(([,v])=>v.map(x=>Math.abs(x))))*1.1;
  const pos = v => (50+v/axis*50)+"%";
  id("ci").replaceChildren();
  groups.forEach(([label,[lo,hi]])=>{
    const el = node("div",null,"interval");
    const text = node("div",null,"split");
    text.append(node("span","按"+label+" · 95%"),node("span","["+num(lo,true)+", "+num(hi,true)+"]","number"));
    const line = node("div",null,"line"), range = node("i",null), mean = node("b",null);
    range.style.left = pos(lo);
    range.style.width = ((hi-lo)/axis*50)+"%";
    mean.style.left = pos(q.d);
    line.setAttribute("aria-hidden","true");
    line.append(range,mean);
    el.append(text,line);
    id("ci").append(el);
  });
  const cross = groups.filter(([,v])=>v[0]<=0 && v[1]>=0);
  const side = q.d < 0 ? "左侧" : "右侧";
  const verdict = !groups.length ? "本切片仅作描述" : cross.length ? "区间包含零" :
    groups.every(([,v])=>v[1]<0) || groups.every(([,v])=>v[0]>0) ? side+"方法的误差较低" : "重采样口径有分歧";
  id("verdict").textContent = verdict;
  id("detail").textContent = !groups.length ? "原记录未提供这个分组的配对区间。"
    : cross.length ? "按"+cross.map(([t])=>t).join("、")+"重采样时，尚不能稳定区分两种方法。"
    : "本组列出的区间均在零的同一侧。结论只适用于当前参考量和取样范围。";
  id("rate").textContent = q.better===null ? "" : "左侧误差更小的"+(trimer?"三聚体":"分子对")+"占 "+(100*q.better).toFixed(1)+"%。";
}
function notes(p,d,r) {
  const base={
    fig:"FIG 回顾包含 3,771 个唯一分子对，剔除 22 条含 Li⁺ 的原始记录。高排斥能构型给两种汇总带来的影响不同。",
    confirm:"同一构型在三个距离层上核对。端点是否已见相对于短程训练与开发组判定。两端均未见的子集有 128 对。近距离强排斥样本会放大误差。",
    total:"各方法使用同一分母。只有完整覆盖所选样本的方法才会显示。P2 和 S2 各有配套的短程读出。",
    electrostatic:"这里比较永久静电的分量参考。ByteFF-26 取永久点电荷，ByteFF-Pol-25 取原版 ELEC。两者定义有差异。31B 只作静电对照，不拼回总能。",
    nonadditive:"三体项为同一几何下三聚体相互作用减去三对二聚体相互作用之和。固定的永久静电和成对短程项抵消，仅互诱导产生这套模型的三体项。零三体项代表纯成对势。",
    trimer:"三体参考沿用 3B-69，重建总能为二体和加三体参考。23 个晶体的构型按晶体配对重采样。原坐标子集不含 12c、19a。",
    shell:"只用开发帧做静态诊断。保持原子参数和局部轴不变，检查球形电荷与点偶极、四极的耦合。连续外壳取消指数取整，全壳再恢复内壳。校正没有进入现有 MD 表。"
  };
  let extra="";
  if (p==="fig") {
    const a=db.paper.p60r2, b=db.paper.pol, [lo,hi]=a.vs_pol.interval;
    extra="另看 FIG 能量 ≤100 kcal/mol 的 "+pretty(db.limit)+" 帧。按帧等权，60A P2 为 "+num(a.pooled_mae)+"，ByteFF-Pol-25 为 "+num(b.pooled_mae)+"，差 "+num(a.vs_pol.delta,true)+" ["+num(lo,true)+", "+num(hi,true)+"] kcal/mol。";
  } else if (p==="atlas" || p==="heavy") {
    extra="主组 1,657 对中，1,250 对双方都能覆盖。另 407 对含 Br 或 I，ByteFF-Pol-25 缺参数。60A P2 减 30A P2 在共同组为 "+num(panels.atlas.groups.common.contrasts["p60r2-p30r2"].d,true)+"，缺失组为 "+num(panels.heavy.groups.excluded.contrasts["p60r2-p30r2"].d,true)+" kcal/mol。";
  } else if (p.endsWith("_es")) {
    extra=(p==="des_es"?"DES 使用有效 SAPT 静电帧。":"SPLINTER 使用未缩放的 aug SAPT0 静电。")+"能量分层按总能定义。";
  } else if (d.kind==="shell") {
    extra="这组数值不能用于选择 65A 或 72 的检查点，不能据此推断独立集表现。";
  } else if (p==="force") {
    extra="误差按片段三维合力残差的模计算。不能与单原子力或单个笛卡尔分量的误差直接比较。";
  }
  id("note").textContent=base[d.kind]+(r.n<20?" 此切片不足 20 个样本单位，解读应特别谨慎。":"");
  id("special").textContent=extra;
  id("special").hidden=!extra;
}
let complete=false;
function results(r, selected, force) {
  const data=Object.entries(r.metrics).sort((a,b)=>a[1].v-b[1].v);
  const full=Math.max(...data.map(([,v])=>v.v),1e-12);
  const [first,second]=selected.split("-");
  const focus=Math.max(r.metrics[first].v,r.metrics[second].v,1e-10)*1.15;
  const expandable=full>focus*1.8;
  const limit=expandable&&!complete?focus:full;
  id("axis").textContent="横条范围　0 – "+value(limit);
  id("scale").textContent=complete?"聚焦所选配对":"显示完整范围";
  id("scale").hidden=!expandable;
  id("scale").setAttribute("aria-pressed",String(complete));
  id("methods").replaceChildren();
  id("rows").replaceChildren();
  id("head").replaceChildren();
  const header=node("tr",null);
  const measure=force?"平均误差模":"MAE";
  id("measure").textContent=measure;
  for(const name of ["方法",measure,...(force?[]:["平均偏差"]),"最坏帧"]){
    const c=node("th",name);
    c.scope="col";
    header.append(c);
  }
  id("head").append(header);
  data.forEach(([k,x])=>{
    const row=node("button",null,"method"+(k===first?" left":k===second?" right":""));
    row.type="button";
    const next=[first+"-"+k,k+"-"+second,k+"-"+first,second+"-"+k].find(z=>Object.hasOwn(r.contrasts,z));
    row.disabled=!next;
    if(next){
      row.title="显示 "+pair(next);
      row.onclick=()=>{comparison.value=next;render();comparison.focus({preventScroll:true});};
    }
    const rail=node("span",null,"track"),bar=node("i",null);
    bar.style.width=(100*Math.min(1,x.v/limit))+"%";
    if(x.v>limit)rail.classList.add("clipped");
    rail.append(bar);
    row.append(node("span",names[k]),rail,node("span",value(x.v),"value"));
    id("methods").append(row);
    const tr=node("tr",null);
    [names[k],value(x.v),...(force?[]:[num(x.b,true)]),value(x.max)].forEach(t=>tr.append(node("td",t)));
    id("rows").append(tr);
  });
  id("tip").textContent=(limit<full?"斜纹箭头表示超过横条范围。右侧仍显示实际值。":"各方法使用同一线性刻度。")+"点击有配对记录的方法切换比较。";
}
function render(){
  const p=select.value,d=panels[p],g=group.value,r=d.groups[g],c=comparison.value,q=r.contrasts[c];
  const trimer=p.startsWith("tri_"), force=p==="force";
  id("stamp").textContent=d.status;
  id("scope").textContent=pretty(r.n)+(trimer?" 个三聚体　·　23 个晶体":" 对分子　·　"+pretty(r.rows)+" 帧")+"　·　"+d.weight;
  id("title").textContent=force?"平均合力误差模之差":"平均绝对误差之差";
  id("effect").textContent=num(q.d,true);
  id("effect").className="number "+tone(q.d);
  id("unit").textContent=d.unit;
  id("point").replaceChildren(...c.split("-").map(k=>{
    const point=node("div",null);
    point.append(node("span",names[k]),node("b",value(r.metrics[k].v)));
    return point;
  }));
  uncertainty(q,trimer);
  results(r,c,force);
  notes(p,d,r);
  id("tableNote").textContent="单位为 "+d.unit+"。通常显示四位小数，CSV 保留原始精度。";
  [...id("shortcuts").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(highlight[i][0]===p && highlight[i][1]===g && highlight[i][2]===c)));
}
function download() {
  const p=select.value,t=panels[p],g=group.value,r=t.groups[g];
  const rows=[["panel","group","name","method","weighting","count","frames","unit","error","bias","maximum"]];
  Object.entries(r.metrics).forEach(([k,m])=>rows.push([p,g,r.name,names[k],t.weight,r.n,r.rows,t.unit,m.v,m.b,m.max]));
  const csv=rows.map(row=>row.map(v=>'"'+String(v??"").replaceAll('"','""')+'"').join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob(["\ufeff"+csv+"\r\n"],{type:"text/csv;charset=utf-8"}));
  const link=node("a",null);link.href=url;link.download="R1-"+p+"-"+g+".csv";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}
select.addEventListener("change",()=>setPanel(select.value));
group.addEventListener("change",()=>setGroup(comparison.value));
comparison.addEventListener("change",render);
id("scale").addEventListener("click",()=>{complete=!complete;render();});
id("download").addEventListener("click",download);
quickLinks();
options(select,Object.entries(panels).map(([p,v])=>[p,v.title]),"fig");
setPanel("fig");
id("credit").textContent="B8-M R1　·　"+Object.keys(panels).length+" 个视图　·　"+db.counts.slices+" 个分组　·　"+pretty(db.counts.estimates)+" 项估计　·　全程离线";
