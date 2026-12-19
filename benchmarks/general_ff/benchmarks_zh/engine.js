"use strict";
(() => {
const $ = id => document.getElementById(id);
const D = JSON.parse($("data").textContent);
const put = (id,s) => $(id).textContent=s;
const fill = (id,items) => $(id).replaceChildren(...items.map(([x,y]) => new Option(y,x)));
const fmt = n => n.toLocaleString("en-US");
const sign = x => (x>0 ? "+" : "")+x.toFixed(3);
const exp = x => x.toExponential(2);
const symbols = {1:"H",6:"C",7:"N",8:"O"};
const palette = {1:["#f4ffff","#96b2ba"],6:["#9ab3c0","#324c62"],7:["#66b9f0","#2e589e"],8:["#f38065","#ab352c"]};
const menus = {
 water3:[["water3-mutual","P · 互诱导"],["water3-static","S · 静态穿透"]],
 ionic:[["ionic-mutual","P · 互诱导"],["ionic-static","S · 静态穿透"]],
 mix:[["mix","S · Ewald"],["mesh","S · PPPM"],["mix-pme","P · 周期互诱导"]],
 water:[["water-pme","P · 周期互诱导"]]
};
const cv=$("mol"), g=cv.getContext("2d");
let key,c,step=0,atom=0,yaw,pitch,center,points=[],hold=null;
const project=(v)=>{
 const [x,y,z]=v, a=x*Math.cos(yaw)+z*Math.sin(yaw), b=z*Math.cos(yaw)-x*Math.sin(yaw);
 return [a,y*Math.cos(pitch)-b*Math.sin(pitch),b*Math.cos(pitch)+y*Math.sin(pitch)];
};
function line(x,y,a,b,width,color){
 g.strokeStyle=color;g.lineWidth=width;g.lineCap="round";
 g.beginPath();g.moveTo(x,y);g.lineTo(a,b);g.stroke();
}
function ball(p){
 const [x,y,r]=[p.x,p.y,p.r], [light,dark]=palette[c.z[p.i]];
 const grad=g.createRadialGradient(x-r*.33,y-r*.46,.02*r,x,y,1.03*r);
 grad.addColorStop(0,"#ffffff");grad.addColorStop(.32,light);grad.addColorStop(1,dark);
 g.fillStyle=grad;
 g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();
 if(p.i===atom){
  g.beginPath();g.arc(x,y,r+3.8,0,Math.PI*2);
  g.strokeStyle="#9df7ec";g.lineWidth=1.8;g.stroke();
 }
}
function draw(){
 if(!c) return;
 const w=cv.clientWidth,h=cv.clientHeight,d=Math.min(3,window.devicePixelRatio||1);
 if(!w||!h) return;
 cv.width=Math.round(w*d);cv.height=Math.round(h*d);g.scale(d,d);
 const base=c.x.flat();
 const span=base.map(v=>project(v.map((x,j)=>x-center[j])));
 const radius=i=>c.z[i%c.z.length]===1?.20:.338;
 const maxXY=[0,1].map(j=>Math.max(...span.map((v,i)=>Math.abs(v[j])+radius(i))));
 const scale=Math.min((w*.45-8)/maxXY[0],(h*.47-35)/maxXY[1],110);
 points=c.x[step].map((v,i)=>{
  const [x,y,z]=project(v.map((xx,j)=>xx-center[j]));
  const r=Math.max(c.z[i]===1?3.6:6.6,Math.min(34,radius(i)*scale));
  return {x:w/2+x*scale,y:h/2-y*scale,z,i,r};
 });
 for(const [i,j] of c.bonds){
  const a=points[i],b=points[j],wid=Math.max(3,Math.min(a.r,b.r)*.75);
  line(a.x,a.y,b.x,b.y,wid,"#9ab3b7");line(a.x,a.y,b.x,b.y,wid*.43,"#edf7faab");
 }
 points.sort((a,b)=>a.z-b.z);
 points.forEach(ball);
 if($("force").checked){
  for(const p of points){
   let [dx,dy]=project(c.f[step][p.i]);
   const len=Math.hypot(dx,dy);
   const l=len/c.forcePeak*Math.min(w*.115,47);
   if(l<1.6) continue;
   dx/=len; dy/=-len;
   const x=p.x+p.r*dx,y=p.y+p.r*dy,xx=x+dx*l,yy=y+dy*l;
   const color="#ffd286",r=Math.min(l*.62,7);
   line(x,y,xx,yy,p.i===atom?2.6:1.7,color);
   for(const k of [-1,1]) line(xx,yy,xx-r*(dx+.54*k*dy),yy-r*(dy-.54*k*dx),1.8,color);
  }
 }
 const p=points.find(v=>v.i===atom),label=symbols[c.z[atom]]+" "+(atom+1);
 g.font="600 12px system-ui,sans-serif";g.textAlign="center";g.fillStyle="#d4fffb";
 const y0=p.r>=13 ? p.y+4 : p.y-p.r-9;
 g.lineWidth=3;g.strokeStyle="#112f34c9";g.strokeText(label,p.x,y0);g.fillText(label,p.x,y0);
 const u=scale<26?5:1;
 const left=[20,(w-scale*u)/2,w-scale*u-20].find(x=>!points.some(p=>p.x-p.r<=x+scale*u+12&&p.x+p.r>=x-12&&p.y+p.r>h-78));
 if(left===undefined)return;
 g.translate(left-20,0);
 line(20,h-53,20+scale*u,h-53,1.5,"#c0ddd9");
 for(const x of [20,20+scale*u]) line(x,h-56,x,h-50,1.5,"#c0ddd9");
 g.font="11px system-ui";g.fillText(u+" Å",20+scale*u/2,h-60);
}
function reset(){
 yaw=c.z.length>20?.20:-.24;
 pitch=c.z.length>20?.44:.25;
 center=[0,1,2].map(j=>{
  const p=c.x[0].map(v=>v[j]);
  return (Math.min(...p)+Math.max(...p))/2;
 });
 draw();
}
function pick(){
 atom=Number($("atom").value);
 put("charge","q "+(c.q[atom]>=0?"+":"")+c.q[atom].toFixed(4)+" e");
 const vec=a=>a.map(v=>v.toFixed(4)).join("  ");
 put("polsite",c.polar?c.alpha[atom].toFixed(5)+" Å³":"已关闭");
 put("coord",vec(c.x[step][atom]));put("vector",vec(c.f[step][atom]));draw();
}
cv.onpointerdown=e=>{
 cv.setPointerCapture(e.pointerId);
 hold={x:e.clientX,y:e.clientY,yaw,pitch,moved:false};
};
cv.onpointermove=e=>{
 if(!hold)return;
 const dx=e.clientX-hold.x,dy=e.clientY-hold.y;
 if(Math.hypot(dx,dy)<3&&!hold.moved)return;
 hold.moved=true;yaw=hold.yaw+dx*.012;pitch=hold.pitch+dy*.012;draw();
};
cv.onpointerup=e=>{
 if(hold&&!hold.moved){
  const b=cv.getBoundingClientRect(), x=e.clientX-b.left,y=e.clientY-b.top;
  const p=[...points].reverse().find(a=>Math.hypot(a.x-x,a.y-y)<a.r+4);
  if(p){$("atom").value=p.i;pick();}
 }
 hold=null;
};
cv.onpointercancel=cv.onlostpointercapture=()=>{hold=null;};
cv.onkeydown=e=>{
 if(!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key))return;
 e.preventDefault();
 yaw+=e.key==="ArrowLeft"?-.15:e.key==="ArrowRight"?.15:0;
 pitch+=e.key==="ArrowDown"?.15:e.key==="ArrowUp"?-.15:0;draw();
};
function spark(){
 const low=Math.min(...c.e),high=Math.max(...c.e);
 const x=i=>78+294*c.t[i]/c.t.at(-1),y=v=>12+53*(high-v)/(high-low||1);
 const path=c.e.map((v,i)=>[x(i),y(v)].join(",")).join(" ");
 const labels=[high,low].map(v=>`<path d="M76 ${y(v)}H373" stroke="#d8e6e3"/><text x="68" y="${y(v)+4}" text-anchor="end">${v.toFixed(4)}</text>`).join("");
 $("chart").innerHTML=`<g font-family="monospace" font-size="11" fill="#4b6668">${labels}<polyline points="${path}" fill="none" stroke="#07837b" stroke-width="2.2" stroke-linejoin="round"/><path stroke="#679694" stroke-dasharray="3 3" d="M${x(step)} 9V69"/><circle cx="${x(step)}" cy="${y(c.e[step])}" r="4.2" stroke="white" stroke-width="1.4" fill="#a8522e"/><text x="77" y="84">0</text><text x="374" y="84" text-anchor="end">${(c.t.at(-1)*.1).toFixed(1)}</text></g>`;
}
function setStep(i){
 step=Math.max(0,Math.min(c.t.length-1,i));
 $("step").value=step;$("prev").disabled=!step;$("next").disabled=step===c.t.length-1;
 put("time",(c.t[step]*.1).toFixed(1)+" fs · 第 "+c.t[step]+" 步");
 put("frame",(step+1)+" / "+c.t.length+" 帧");
 put("pe",c.e[step].toFixed(6));put("ep",c.polar?c.polar[step].toFixed(6):"已关闭");
 put("et",c.total[step].toFixed(6));spark();pick();
}
function update(){
 key=$("mode").value;c=D.cases[key];step=0;atom=0;hold=null;
 const pme=key.endsWith("-pme"),z=[...new Set(c.z)].sort((i,j)=>i-j);
 $("legend").innerHTML=z.map(n=>`<span><i style="background:${palette[n][0]}"></i>${symbols[n]}</span>`).join("");
 put("topology",c.copies+" 个刚体 · "+c.z.length+" 个原子 · "+(c.box?c.box+" Å 周期盒":"非周期"));
 fill("atom",c.z.map((n,i)=>[i,symbols[n]+" "+(i+1)+" · 分子 "+c.molecule[i]]));
 $("step").max=c.t.length-1;
 put("active",(c.active/1e6).toFixed(2)+" M / "+(c.full/1e6).toFixed(2)+" M");
 put("cut","按 "+z.map(n=>symbols[n]).join("、")+" 和输出需求选取 R1 权重，保留 "+(100*c.active/c.full).toFixed(1)+"%。裁剪版对照共 "+D.tests+" 张分子图。");
 put("reuse",c.graphs+" 种分子 → "+c.copies+" 个实例");
 put("calls","按不同分子图制表。"+(c.polar?"含极化率和阻尼参数，诱导偶极由引擎迭代求解。":"静态表关闭极化求解。"));
 put("how",c.polar?"LAMMPS 读取 AMOEBA 参数和短程表，使用 rigid/nve 积分。":"LAMMPS 读取静态表，使用 rigid/nve 积分。");
 put("explain","每 "+c.t[1]+" 步保存一帧，共 "+c.t.at(-1)+" 步。橙色箭头显示投影力，按本条轨迹的最大力 "+c.forcePeak.toFixed(2)+" kcal/(mol·Å) 缩放。"+(c.box?"按原始坐标展示，周期边界外的相邻像未画出。":"坐标和力来自 LAMMPS 原始输出，离线页面不执行积分。"));
 put("de",exp(c.energyError));put("df",exp(c.forceError));put("drift",exp(c.drift));
 put("files","解压 general-ff-"+(pme?"37":"36")+"-26A-lammps.zip。输入包含 "+c.code.join("、")+"。");
 put("command","cd 26A/"+(pme?key.split("-")[0]:key)+"\nOMP_NUM_THREADS=1 lmp -in system.in");
 put("digest","输入清单　"+c.deck+"\n引擎日志　"+c.log);
 reset();setStep(0);
}
function select(){fill("mode",menus[$("system").value]);update();}
function save(){
 const rows=["step,time_fs,molecule,atom,element,q_e,alpha_A3,x_A,y_A,z_A,fx_kcal_mol_A,fy_kcal_mol_A,fz_kcal_mol_A,system_pe_kcal_mol,system_polar_kcal_mol,system_total_kcal_mol"];
 c.t.forEach((t,i)=>c.z.forEach((z,j)=>rows.push([t,(t*.1).toFixed(1),c.molecule[j],j+1,symbols[z],c.q[j],c.polar?c.alpha[j]:"",...c.x[i][j],...c.f[i][j],c.e[i],c.polar?c.polar[i]:"",c.total[i]].join(","))));
 const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([rows.join("\r\n")+"\r\n"],{type:"text/csv"}));
 a.download="26A-"+key+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$("step").oninput=e=>setStep(Number(e.target.value));
$("prev").onclick=()=>setStep(step-1);$("next").onclick=()=>setStep(step+1);
$("reset").onclick=reset;$("atom").onchange=pick;$("force").onchange=draw;
$("system").onchange=select;$("mode").onchange=update;$("csv").onclick=save;
new ResizeObserver(draw).observe(cv);
const prior=D.failures.mix.rows;
put("pitfalls","混合盒若共用短程邻居表，分子内相互作用被误计，势能偏差 "+Math.abs(prior.pilot1.total).toFixed(2)+" kcal/mol。修正后若两套 Ewald 参数相同，势能偏差只剩 "+exp(Math.abs(prior.pilot2.total))+" kcal/mol，但力分量偏差仍有 "+prior.pilot2.force.toFixed(2)+" kcal/(mol·Å)。");
put("sources",Object.entries(D.pins).map(([k,v])=>k+"  "+v).join("\n"));
select();
const panels={
 public:["公开验证组","ByteFF-Pol 公开验证组","与 25 P 相比，26A P 缩小了与 ByteFF-Pol-25 差距的 70.9%。这里包括强压缩构型，LJ 势在该区域误差很大。"],
 repulsive:["公开组 · 压缩区","10 < 参考能量 ≤ 100 kcal/mol","在压缩区，误差仍明显高于 ByteFF-Pol-25。这个子集与公开组重叠。"],
 split:["SPLINTER · 共同域","SPLINTER v1","在这个共同子集上误差较小。不能将子集结论外推到全部化学空间。"],
 atlas:["NCIAtlas · 主检","NCIAtlas 独立主检","相对前一版 25 P，26A P 的误差上升，独立主检未通过。ByteFF-Pol-25 无法覆盖全部样本。"],
 overlap:["NCIAtlas · 共同域","NCIAtlas 三方共同域","该子集上优于 ByteFF-Pol-25，但仍落后于 25 P。共同域不替代全部样本的独立主检。"],
 all:["3B-69 · 全部","3B-69 非加性三体能","纯二体静态势对非加性三体能的预测恒为零。两套极化模型的差值区间跨零，未分出优劣。含 2 例修复构型。"],
 original:["3B-69 · 原始完整","3B-69 非加性三体能 · 原始完整样本","剔除 2 个坐标缺失后补齐的样本，差值区间仍跨零。两套极化模型的差异未确定。"]
};
const names={mutual:"26A P",old_mutual:"25 P",static:"26A S",pol_total:"ByteFF-Pol-25",ff_total:"ByteFF-26",zero:"纯二体静态势",direct:"26A 直接诱导",pol:"ByteFF-Pol-25",p:"26A P"};
function bars(el,series,digits){
 const max=Math.max(...series.map(r=>r[1]));
 $(el).innerHTML=series.map(([label,n,t])=>`<div class="bar"><span>${label}</span><i><u class="${t}" style="width:${(n/max*100).toFixed(3)}%"></u></i><b>${n.toFixed(digits)}</b></div>`).join("");
}
function compare(){
 const k=$("panel").value, ds=D.sets[k],tri=ds.first==="p";
 const [first,second]=[ds.first,ds.second];
 put("sets",panels[k][1]+" · MAE");
 put("size",fmt(ds.n)+(tri?" 个晶体 · ":" 个分子对 · ")+fmt(ds.points)+(tri?" 个三聚体":" 个构型"));
 put("contrast",names[first]+" − "+names[second]);put("delta",sign(ds.delta));
 put("ci","95% 配对区间  ["+sign(ds.lo)+", "+sign(ds.hi)+"]");
 put("reading",panels[k][2]);
 $("delta").parentElement.classList.toggle("worse",ds.lo>0);
 const order=[first,second,...Object.keys(ds.values).filter(v=>v!==first&&v!==second&&v!=="ff_total")];
 bars("scores",order.map(v=>[names[v],ds.values[v],v===first?"first":v===second?"other":""]),3);
 if("ff_total" in ds.values){
  const el=document.createElement("p");el.className="foot";
  el.textContent="ByteFF-26 另列，MAE "+ds.values.ff_total.toFixed(3)+" kcal/mol。";$("scores").append(el);
 }
}
function speed(){
 const k=$("bench").value, d=D.speed;
 if(k in d.native){
  put("costTitle","729 个刚体水，2,187 个原子 · 毫秒 / "+(k==="fixed"?"次":"步"));
  const v=d.native[k],keys={spline:"26A S · 原生样条表",lj:"ByteFF-26 · LJ 无库仑查表",lj_lookup:"ByteFF-26 · 默认查表 ⚠",effective:"R1 · 仅点电荷",effective_lookup:"R1 · 仅点电荷，默认查表 ⚠"};
  bars("cost",Object.keys(keys).filter(n=>n in v).map(n=>[keys[n],v[n].ms.median,n==="spline"?"first":n==="lj"?"other":""]),2);
  put("costNote","固定同一 CPU 和网格，LAMMPS 循环时间中位数。默认库仑表触发精度提示，仅作计时参考。仅点电荷没有短程排斥，不做动力学。这里的 ByteFF-26 是使用其导出电荷和 LJ 参数的刚体对照。");
 }else{
  put("costTitle",d.graphs+" 个 H/C/N/O 分子，"+fmt(d.atoms)+" 个原子 · 毫秒 / 图");
  const names={joint:"R1 · 联合物理输出 FP64",all:"R1 · 全元素有效电荷 FP64",sliced:"R1 · 裁剪有效电荷 FP64",single:"R1 · 裁剪有效电荷 FP32",ff:"ByteFF-26 · 5 个成员",pol:"ByteFF-Pol-25"};
  bars("cost",Object.keys(names).map(n=>[names[n],d.offline[n][k],["joint","single"].includes(n)?"first":["pol","ff"].includes(n)?"other":""]),2);
  put("costNote","只计前向和读取输出，不含化学预处理、加载模型或写盘。"+(k==="packed"?"每批上限 512 个原子。":"每个分子单独调用。")+"各模型导出参数列及精度不同。裁剪节省权重空间，在相同精度下未表现出明显的推理加速。");
 }
}
fill("panel",Object.keys(panels).map(k=>[k,panels[k][0]]));
$("panel").onchange=compare;$("bench").onchange=speed;compare();speed();
})();
