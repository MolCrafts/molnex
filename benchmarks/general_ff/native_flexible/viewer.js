"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("records").textContent);
const palette={1:["H","#f1f8ff","#819bac"],6:["C","#81bbb9","#37747b"],8:["O","#ff9585","#c84647"],17:["Cl","#c8ea71","#638e35"]};
const col=["#047669","#bd5212"];
const f=(v,n=5)=>Math.abs(v)<.5*10**(-n)?(0).toFixed(n):v.toFixed(n).replace("-","−");
const tag=()=>$("system").value+"-"+$("profile").value+"-"+$("steps").value;
const frame=()=>+$("slider").value;
const step=(i)=>{ $("slider").value=String(i);update();};
const dot=(color,name)=>'<span><i style="background:'+color+'"></i>'+name+'</span>';
const extent=r=>r.frames.map(a=>(a.t[6]-r.frames[0].t[6])*25000);
const maxDrift=r=>Math.max(...extent(r).map(Math.abs));
const svgNS="http://www.w3.org/2000/svg";
function add(parent,name,attrs,txt){
 const node=document.createElementNS(svgNS,name);
 for(const [k,v] of Object.entries(attrs))node.setAttribute(k,String(v));
 if(txt!==undefined)node.textContent=txt;
 parent.append(node);return node;
}
function text(parent,x,y,t,attrs={}){return add(parent,"text",{x,y,"text-anchor":"middle",...attrs},t)}
const defaults=[.052,-.414];
let [yaw,pitch]=defaults;
function scene(r,a){
 const root=$("scene"), rot=r.frames[0].x;
 root.replaceChildren();
 const center=[0,1,2].map(i=>.5*(Math.max(...rot.map(d=>d[i]))+Math.min(...rot.map(d=>d[i]))));
 let radius=0;
 for(const snap of r.frames)for(const row of snap.x){radius=Math.max(radius,Math.hypot(...center.map((k,i)=>row[i]-k)));}
 const scale=137/radius, sel=+$("atom").value;
 const pos=a.x.map(row=>{
  const [x,y,z]=center.map((c,i)=>(row[i]-c)*scale);
  const u=x*Math.cos(yaw)+z*Math.sin(yaw),w=z*Math.cos(yaw)-x*Math.sin(yaw);
  return [240+u,155-y*Math.cos(pitch)+w*Math.sin(pitch),w*Math.cos(pitch)+y*Math.sin(pitch)];
 });
 const defs=add(root,"defs",{});
 for(const [number,[_,light,dark]] of Object.entries(palette)){
   const fill=add(defs,"radialGradient",{id:"sphere"+number,cx:".34",cy:".31",r:".70"});
   add(fill,"stop",{offset:"0%","stop-color":"#fff","stop-opacity":.97});
   add(fill,"stop",{offset:"31%","stop-color":light});
   add(fill,"stop",{offset:"100%","stop-color":dark});
 }
 for(const [i,j] of r.bonds){
    add(root,"line",{x1:pos[i][0],y1:pos[i][1],x2:pos[j][0],y2:pos[j][1],stroke:"#73979f","stroke-width":6,"stroke-linecap":"round"});
 }
 const sorted=pos.map((p,i)=>[i,...p]).sort((a,b)=>a[3]-b[3]);
 for(const [i,x,y] of sorted){
    const n=r.atoms[i][1], size=n===1?8:n===17?14:12;
    const ball=add(root,"circle",{cx:x,cy:y,r:size,"data-atom":i,fill:"url(#sphere"+n+")",style:"cursor:pointer",stroke:"#092931","stroke-width":1});
    add(ball,"title",{},palette[n][0]+" #"+(i+1)+"　"+f(r.atoms[i][2],4)+" e");
 }
 const [x,y]=pos[sel],sym=palette[r.atoms[sel][1]][0];
 add(root,"circle",{cx:x,cy:y,r:r.atoms[sel][1]===1?12:18,fill:"none",stroke:"#83eaff","stroke-width":1.8,"pointer-events":"none"});
 let dx=x>245?53:-53,dy=y>155?-20:20;
 add(root,"path",{d:"M"+(x+Math.sign(dx)*21)+" "+y+"L"+(x+dx*.75)+" "+(y+dy)+"h"+Math.sign(dx)*12,stroke:"#83eaff",fill:"none","pointer-events":"none"});
 text(root,x+dx+Math.sign(dx)*4,y+dy+4,sym+" #"+(sel+1),{"text-anchor":dx>0?"start":"end",fill:"#91eeff","font-size":14,"font-weight":600,"pointer-events":"none"});
 add(root,"line",{x1:18,y1:284,x2:18+scale,y2:284,stroke:"#b7d2d6","stroke-width":2.2});
 text(root,18+scale*.5,301,"1 Å",{fill:"#b7d2d6","font-size":13});
}
function plot(r){
 const root=$("chart"),idx=frame(),keys=$("system").value+"-"+$("profile").value+"-";
 const traces=[data[keys+"256"],data[keys+"512"]].filter(Boolean);
 const values=traces.map(extent),both=traces.length===2;
 const all=values.flat();
 const low=Math.floor(Math.min(...all)),high=Math.ceil(Math.max(...all));
 const yr=[low===high?low-1:low,high],X=i=>42+46*i,Y=v=>12+146*(yr[1]-v)/(yr[1]-yr[0]);
 root.replaceChildren();
 $("traceKeys").innerHTML=traces.map((a,j)=>dot(col[j],a.dt+" fs"+(a===r?"　所选":""))).join("");
 for(let i=0;i<=4;i++){
  const t=yr[0]+i*(yr[1]-yr[0])/4;
  add(root,"line",{x1:42,x2:410,y1:Y(t),y2:Y(t),stroke:"#dce4df"});
  text(root,34,Y(t)+4,f(t,1),{"text-anchor":"end"});
 }
 for(let i=0;i<=8;i+=2)text(root,X(i),180,i===8?"12.8 fs":(1.6*i).toFixed(1));
 add(root,"line",{x1:X(idx),y1:8,x2:X(idx),y2:165,stroke:"#869c9a","stroke-dasharray":"3 3"});
 for(const [j,ys] of values.entries()){
   const selected=traces[j]===r;
   const path=ys.map((v,i)=>(i===0?"M":"L")+X(i)+" "+Y(v)).join(" ");
   add(root,"path",{d:path,fill:"none",stroke:col[j],"stroke-width":selected?2.6:1.75,"stroke-dasharray":selected?"none":"4 3"});
   for(const [i,value] of ys.entries()){
    const c=add(root,"circle",{cx:X(i),cy:Y(value),r:i===idx?5.1:selected?3.4:2.6,fill:i===idx&&selected?col[j]:"#fff",stroke:col[j],"stroke-width":1.9});
    add(c,"title",{},f(i*1.6,1)+" fs　"+f(value,5)+" × 10⁻⁵ kcal/mol");
   }
 }
 $("message").textContent="当前帧 "+f(extent(r)[idx],3)+"，全程最大绝对变化 "+f(maxDrift(r),3)+"。"+(both?
 "同一时长内，步长减半后最大漂移为原来的 "+f(maxDrift(traces[1])/maxDrift(traces[0])*100,2)+"%。":
 "该设置仅核验 0.05 fs，步长对照见 S2 或 P2。");
}
function update(){
 const r=data[tag()], i=frame(), a=r.frames[i], sel=+$("atom").value;
 const time=a.t[0]*r.dt;
 $("clock").textContent=f(time,1)+" fs";
 $("prev").disabled=i===0;$("next").disabled=i===8;
 $("counter").textContent="存帧 "+(i+1)+" / 9　·　第 "+a.t[0]+" 步";
 $("slider").setAttribute("aria-valuetext",f(time,1)+" fs");
 scene(r,a);plot(r);
 $("angle").textContent=f(r.angle,3)+"°";$("bond").textContent=f(r.stretch,4)+" Å";
 $("check").textContent="与独立计算相比，九帧原子力分量的最大绝对差为 "+r.errors.site.toExponential(3)+" kcal/(mol·Å)。";
 $("energy").replaceChildren();
 for(const [name,col] of [["永久静电",7],["互诱导",8],["径向表",3],["谐振键",9],["谐振角",10],["势能",1],["动能",5],["总能",6]]){
  const tr=document.createElement("tr");
  if(col===1||col===6)tr.className="sum";
  const h=document.createElement("th"),v=document.createElement("td");
  h.scope="row";h.textContent=name;v.textContent=f(a.t[col],7);
  tr.append(h,v);$("energy").append(tr);
 }
 $("charge").textContent=f(r.atoms[sel][2],5);
 $("norm").textContent=f(Math.hypot(...a.x[sel].slice(3)),4);
 $("forces").innerHTML=["x","y","z"].map((axis,j)=>"<div><small>"+axis+"</small><b>"+f(a.x[sel][j],4)+"</b><small>"+f(a.x[sel][j+3],4)+"</small></div>").join("");
 $("selected").textContent="元素与物理分支裁剪后保留 "+r.kept.toLocaleString("en-US")+" 个 R1 参数，占 "+f(100*r.kept/r.total,2)+"%。配套短程和响应表另计。";
}
function choose(){
 const half=$("profile").value.endsWith("2");
 $("steps").disabled=!half;
 if(!half)$("steps").value="256";
 const r=data[tag()], atom=$("atom"), ix=atom.value||"1";
 atom.replaceChildren();
 r.atoms.forEach(([mol,z],i)=>atom.add(new Option(palette[z][0]+" #"+(i+1)+" · 分子 "+mol,i)));
 atom.value=ix;
 $("elements").innerHTML=[...new Set(r.atoms.map(a=>a[1]))].sort((a,b)=>a-b).map(z=>dot(palette[z][1],palette[z][0])).join("");
 update();
}
let drag=null;
$("scene").onpointerdown=e=>{
 drag={x:e.clientX,y:e.clientY,ax:yaw,ay:pitch,atom:e.target.dataset.atom};
 $("scene").setPointerCapture(e.pointerId);
};
$("scene").onpointermove=e=>{
 if(!drag)return;
 yaw=drag.ax+.012*(e.clientX-drag.x);
 pitch=drag.ay+.012*(e.clientY-drag.y);
 const r=data[tag()];scene(r,r.frames[frame()]);
};
$("scene").onpointercancel=()=>{drag=null};
$("scene").onpointerup=e=>{
 if(drag&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5&&drag.atom!==undefined){
  $("atom").value=drag.atom;update();
 }
 drag=null;
};
$("chart").onclick=e=>{
 const rect=$("chart").getBoundingClientRect();
 step(Math.round(((e.clientX-rect.left)/rect.width*440-42)/46));
};
for(const name of ["system","profile","steps"])$(name).onchange=choose;
$("slider").oninput=update;
$("atom").onchange=update;
$("prev").onclick=()=>step(frame()-1);
$("next").onclick=()=>step(frame()+1);
$("reset").onclick=()=>{[yaw,pitch]=defaults;update()};
$("download").onclick=()=>{
 const r=data[tag()];
 const rows=["step,time_fs,atom_id,molecule_id,Z,charge_e,xu_A,yu_A,zu_A,fx_kcal_mol_A,fy_kcal_mol_A,fz_kcal_mol_A,box_pe_kcal_mol,box_ke_kcal_mol,box_total_kcal_mol,box_permanent_kcal_mol,box_induced_kcal_mol,box_radial_kcal_mol,box_bond_kcal_mol,box_angle_kcal_mol"];
 for(const a of r.frames)for(const [i,x] of a.x.entries())rows.push([a.t[0],(a.t[0]*r.dt).toFixed(1),i+1,...r.atoms[i],...x,...[1,5,6,7,8,3,9,10].map(j=>a.t[j])].join(","));
 const url=URL.createObjectURL(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}));
 const a=document.createElement("a");a.href=url;a.download=tag()+".csv";a.click();
 setTimeout(()=>URL.revokeObjectURL(url),5000);
};
choose();
