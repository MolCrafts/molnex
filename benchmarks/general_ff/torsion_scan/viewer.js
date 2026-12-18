"use strict";
const $=k=>document.getElementById(k),D=JSON.parse($("data").textContent);
const path=()=>$("scan").value,active=()=>[$("primary").value,$("secondary").value];
const sel=(id,items,value)=>{for(const [k,v] of items)$(id).add(new Option(v,k));$(id).value=value;};
sel("scan",Object.entries(D.systems).map(([k,v])=>[k,v.name]),"ethanol-CO");
const list=Object.entries(D.names).filter(([k])=>k!=="qm");
sel("primary",list,"P2");sel("secondary",list,"ff");
const idx=()=>Number($("pose").value),r=()=>D.profiles[path()],sys=()=>D.systems[path()];
const num=(v,n=3)=>(Math.abs(v)<.5*10**(-n)?0:v).toFixed(n),signed=v=>(v>=.0005?"+":"")+num(v);
const colors=["#26344a","#006c70","#b75026"],symbols=["■","●","◆"],N=D.names;
let mode="energy",total=false;
const nodes=n=>Array.from({length:n},(_,i)=>i);
function molecule(){
  const s=sys(),x=s.xyz[idx()],pts=s.path.map(i=>i-1),yaw=Number($("yaw").value)*Math.PI/180;
  const pts0=x.map(([a,b,c])=>{
     const v=a*Math.cos(yaw)+c*Math.sin(yaw),z=c*Math.cos(yaw)-a*Math.sin(yaw);
     return [v,b*.86-z*.510294,z*.86+b*.510294];
  });
  const ys=pts0.map(p=>p[1]),xs=pts0.map(p=>p[0]);
  const bounds=v=>[Math.min(...v),Math.max(...v)], [xl,xh]=bounds(xs),[yl,yh]=bounds(ys);
  const scale=Math.min(284/(xh-xl||1),194/(yh-yl||1));
  const q=pts0.map(([a,b,z])=>[180+(a-.5*(xl+xh))*scale,135-(b-.5*(yl+yh))*scale,z]);
  const conn=(i,j)=>pts.some((k,l)=>l>0&&((k===i&&pts[l-1]===j)||(k===j&&pts[l-1]===i)));
  const edges=s.bonds.map(([i,j])=>{
    const u=q[i],v=q[j],on=conn(i,j),axis=(pts[1]===i&&pts[2]===j)||(pts[2]===i&&pts[1]===j);
    return `<line x1="${u[0]}" y1="${u[1]}" x2="${v[0]}" y2="${v[1]}" stroke="${on?"#ffd274":"#7797ab"}" stroke-width="${axis?8:on?5:3.5}" stroke-linecap="round"/>`;
  });
  const atoms=q.map(([a,b,z],i)=>[z,i,a,b]).sort((a,b)=>a[0]-b[0]).map(([z,i,a,b])=>{
    const atom={1:"H",6:"C",8:"O"}[s.z[i]],color={H:"#dce8ea",O:"#ed825c",C:"#4eabc0"}[atom],size=atom==="H"?11:16;
    return `<g data-atom="${i+1}"><title>${atom}${i+1}</title><circle cx="${a}" cy="${b}" r="${size}" fill="${color}" stroke="${pts.includes(i)?"#ffd274":"#112d3f"}" stroke-width="2"/><text x="${a}" y="${b+4}" fill="#092332" font-size="12" font-weight="bold" text-anchor="middle">${atom}</text>${pts.includes(i)?`<text font-weight="bold" y="${b-size-4}" x="${a}" fill="#ffda88" font-size="14" stroke="#112d3f" stroke-width="3" paint-order="stroke" text-anchor="middle">${i+1}</text>`:""}</g>`;
  });
  $("model").innerHTML=edges.join("")+atoms.join("");
  $("atoms").textContent="黄色为扫描路径 "+s.path.join("–")+"，绕中间键转动。坐标来自本次单点计算。";
  $("deg").textContent=15*idx()+"°";$("axis").textContent=s.name;
}
function drawPlot(){
 const [a,b]=active(),keys=["qm",a,b],data=r(),i=idx(),energy=mode==="energy",unit=energy?"kcal/mol":"kcal/(mol·rad)";
 const xs=keys.map(m=>data[m][mode]);
 const max=Math.max(.01,...xs.flat().map(Math.abs)),hi=Math.ceil(max*1.08*10)/10;
 const X=j=>58+553*j/24,Y=v=>135-114*v/hi;
 const line=(x,y,u,v,col,att="")=>`<line x1="${x}" x2="${u}" y1="${y}" y2="${v}" stroke="${col}" ${att}/>`;
 const text=(x,y,v,anch="middle")=>`<text x="${x}" y="${y}" text-anchor="${anch}">${v}</text>`;
 let svg="";
 for(const k of [-1,-.5,0,.5,1]){
    const v=k*hi;svg+=line(58,Y(v),611,Y(v),k===0?"#768d9b":"#dee6e7")+text(51,Y(v)+4,num(v,2),"end");
 }
 for(let j=0;j<=24;j+=4)svg+=text(X(j),271,15*j+"°");
 svg+=text(333,296,"指定二面角")+line(X(i),20,X(i),250,"#7d9297",'stroke-width="1.5" stroke-dasharray="4 4"');
 xs.forEach((curve,k)=>{
    const seq=curve.concat(curve[0]),col=colors[k];
    svg+=`<polyline points="${seq.map((v,j)=>X(j)+","+Y(v)).join(" ")}" stroke="${col}" fill="none" stroke-width="${k===0?2.2:2.6}" stroke-linejoin="round" ${k===0?'stroke-dasharray="6 4"':""}/>`;
    curve.forEach((v,j)=>{
       const s=j===i?5.4:2.6,xy=[X(j),Y(v)];
       svg+=`<g transform="translate(${xy.join(" ")})" fill="${col}" stroke="white" stroke-width=".9"><title>${N[keys[k]]} ${j*15}°　${num(v)}</title>`;
       svg+=k===1?`<circle r="${s}"/>`:`<rect x="${-s}" y="${-s}" width="${2*s}" height="${2*s}" transform="rotate(${k===2?45:0})"/>`;
       svg+="</g>";
    });
 });
 $("plot").innerHTML=svg;
 $("labels").innerHTML=keys.map((m,j)=>`<span style="color:${colors[j]}">${symbols[j]} ${N[m]}</span>`).join("");
 $("plotTitle").textContent=(energy?"中心化能量":"轴向扭矩")+" / "+unit;
 $("explain").textContent=energy?"每个方法单独减去本条扫描的 24 点均值。360° 复用 0°，连线只为读图。":"使用转轴一侧所有原子的力矩投影。正值推动扭角增大。360° 复用 0°。";
 $("point").innerHTML=`${i*15}°　${keys.map((m,j)=>`<b style="color:${colors[j]}">${symbols[j]} ${num(xs[j][i])}</b>`).join("　")}　${unit}<br>主模型减 QM　${signed(xs[1][i]-xs[0][i])} ${unit}`;
}
function tab(el,h,rows){
  $(el).tHead.innerHTML="<tr>"+h.map(k=>`<th>${k}</th>`).join("")+"</tr>";
  $(el).tBodies[0].innerHTML=rows.map(([c,...v])=>`<tr class="${c}">${v.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("");
}
function scores(){
  const [a,b]=active(),z=r();
  $("subhead").textContent=total?"五条扫描的平均误差":sys().name+" 的逐模型误差";
  $("tiles").innerHTML=[["energy_mae","能量 MAE"],["energy_rmse","能量 RMSE"],["torque_mae","扭矩 MAE"],["barrier","势垒"]].map(([k,name])=>
    `<div class="tile"><small>${name} · 本条扫描</small><strong class="a">${num(z[a][k])}</strong><small class="b">对照 ${num(z[b][k])}</small><small>${k==="barrier"?"QM "+num(z.qm[k]):"差值 "+signed(z[a][k]-z[b][k])}</small></div>`).join("");
  const header=["模型","能量 MAE","能量 RMSE","扭矩 MAE",...(total?["势垒绝对误差"]:["势垒","势垒偏差"])];
  const values=total?D.macro:z;
  const rows=[...list.map(v=>v[0]),...(total?[]:["qm"])].map(m=>{
    const v=values[m],label=m==="qm"?N[m]:`<button class="table-btn" data-model="${m}">${N[m]}</button>`;
    return [m===a?"a":m===b?"b":m==="qm"?"qm":"",label,num(v.energy_mae),num(v.energy_rmse),num(v.torque_mae),...(total?[num(v.barrier_mae)]:[num(v.barrier),signed(v.barrier_delta)])];
  });
  tab("stats",header,rows);
  const x=values[a],y=values[b];
  $("contrast").textContent=(total?"五条等权":"本条扫描")+"，主模型减对照的能量 MAE 差为 "+signed(x.energy_mae-y.energy_mae)+" kcal/mol，扭矩 MAE 差为 "+signed(x.torque_mae-y.torque_mae)+" kcal/(mol·rad)。负数表示主模型误差较小。";
  tab("paths",["路径","QM 势垒","主模型能量 MAE","对照能量 MAE","主模型扭矩 MAE","对照扭矩 MAE"],
   Object.entries(D.systems).map(([s,info])=>{
     const d=D.profiles[s];
     return [s===path()?"a":"",`<button class="table-btn" data-key="${s}">${info.name}</button>`,num(d.qm.barrier),num(d[a].energy_mae),num(d[b].energy_mae),num(d[a].torque_mae),num(d[b].torque_mae)];
   }));
  $("scope").textContent=N[a]+" 与 "+N[b]+" 在相同角度的比较。乙醇占两条路径。部分甲基位置近似重复，不宜将 120 个点视作独立分子，也不能据此判断松弛构象或液相表现。";
}
function show(){molecule();drawPlot();scores();}
function choose(id){
  if($("primary").value===$("secondary").value)$(id==="secondary"?"primary":"secondary").value=list.find(([k])=>k!==$(id).value)[0];
  show();
}
for(const id of ["primary","secondary","scan"])$(id).onchange=()=>choose(id);
$("pose").oninput=()=>{molecule();drawPlot();};$("yaw").oninput=molecule;
for(const [k,h] of [["prev",-1],["next",1]])$(k).onclick=()=>{$("pose").value=(idx()+24+h)%24;$("pose").oninput();};
$("plot").onclick=e=>{const x=new DOMPoint(e.clientX,e.clientY).matrixTransform($("plot").getScreenCTM().inverse()).x;
 $("pose").value=Math.min(24,Math.max(0,Math.round((x-58)*24/553)))%24;$("pose").oninput();};
function toggle(ids,id){for(const el of ids)$(el).setAttribute("aria-pressed",String(el===id));}
for(const id of ["energy","torque"])$(id).onclick=()=>{mode=id;toggle(["energy","torque"],id);drawPlot();};
for(const id of ["single","total"])$(id).onclick=()=>{total=id==="total";toggle(["single","total"],id);scores();};
$("paths").onclick=e=>{const k=e.target.dataset.key;if(k){$("scan").value=k;show();}};
$("stats").onclick=e=>{const k=e.target.dataset.model;if(k){$("primary").value=k;choose("primary");}};
$("numeric").textContent="24 份参数表，780 次原生读帧。包含 720 个常规点和 60 个差分检查点。LAMMPS 与独立双精度参考的最大能量差 "+D.native.energy.toExponential(2)+" kcal/mol，最大力分量差 "+D.native.force.toExponential(2)+" kcal/(mol·Å)。量化梯度在 45° 的最大扭矩差分偏差为 "+D.qc.projection.toExponential(2)+" kcal/(mol·rad)。";
show();
